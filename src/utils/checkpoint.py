"""
Model Checkpointing and Management

This module provides enhanced model saving, loading, and versioning capabilities.
Critical for production systems and experiment tracking.

UPGRADE BENEFITS:
- Never lose trained models
- Resume training from checkpoints
- Track experiments and compare versions
- Deploy best models to production
"""

import torch  # PyTorch for model handling
import json  # For metadata storage
import os  # File system operations
from pathlib import Path  # Better path handling
from typing import Dict, Optional, Any  # Type hints
from datetime import datetime  # Timestamps
import shutil  # File copying


class ModelCheckpoint:
    """
    Save and load model checkpoints with metadata.
    
    FEATURES:
    - Automatic versioning
    - Metadata tracking (metrics, hyperparameters, timestamps)
    - Best model tracking
    - Resume training capability
    """
    
    def __init__(self, checkpoint_dir: str = './checkpoints', model_name: str = 'model'):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            model_name: Base name for model files
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.model_name = model_name
        
        # Create checkpoint directory if it doesn't exist
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Track best model
        self.best_metric = None
        self.best_checkpoint_path = None
    
    def save_checkpoint(self, model: torch.nn.Module, 
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       epoch: int = 0,
                       metrics: Optional[Dict[str, float]] = None,
                       metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Save a model checkpoint with full state and metadata.
        
        Args:
            model: PyTorch model to save
            optimizer: Optional optimizer state
            epoch: Current epoch number
            metrics: Performance metrics (accuracy, loss, etc.)
            metadata: Additional metadata (hyperparameters, notes, etc.)
        
        Returns:
            Path to saved checkpoint
        
        Line-by-line explanation:
        """
        # Create checkpoint filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_name = f'{self.model_name}_epoch{epoch}_{timestamp}.pt'
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        
        # Prepare checkpoint dictionary
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'timestamp': timestamp,
        }
        
        # Add optimizer state if provided
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        # Add metrics if provided
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        # Add metadata if provided
        if metadata is not None:
            checkpoint['metadata'] = metadata
        
        # Save checkpoint
        torch.save(checkpoint, checkpoint_path)
        
        # Save human-readable metadata separately
        metadata_path = checkpoint_path.with_suffix('.json')
        metadata_dict = {
            'model_name': self.model_name,
            'epoch': epoch,
            'timestamp': timestamp,
            'metrics': metrics or {},
            'metadata': metadata or {},
            'checkpoint_file': checkpoint_name
        }
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata_dict, f, indent=2)
        
        print(f"Checkpoint saved: {checkpoint_path}")
        
        return str(checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path: str, 
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       device: str = 'cpu') -> Dict[str, Any]:
        """
        Load a model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            model: Model to load weights into
            optimizer: Optional optimizer to load state into
            device: Device to load model to ('cpu' or 'cuda')
        
        Returns:
            Checkpoint dictionary with all saved information
        """
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Load model weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if both provided
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Print info
        epoch = checkpoint.get('epoch', 'unknown')
        print(f"Loaded checkpoint from epoch {epoch}")
        
        if 'metrics' in checkpoint:
            print("Metrics:", checkpoint['metrics'])
        
        return checkpoint
    
    def save_best_model(self, model: torch.nn.Module,
                       metric_value: float,
                       metric_name: str = 'accuracy',
                       higher_is_better: bool = True,
                       **kwargs) -> bool:
        """
        Save model only if it's the best so far.
        
        Useful for keeping only the best model during training.
        
        Args:
            model: Model to potentially save
            metric_value: Current metric value
            metric_name: Name of metric being tracked
            higher_is_better: True if higher metric is better
            **kwargs: Additional arguments for save_checkpoint
        
        Returns:
            True if model was saved (is new best)
        """
        # Check if this is the best model so far
        is_best = False
        
        if self.best_metric is None:
            # First model, automatically best
            is_best = True
        elif higher_is_better and metric_value > self.best_metric:
            # Better model (higher is better)
            is_best = True
        elif not higher_is_better and metric_value < self.best_metric:
            # Better model (lower is better)
            is_best = True
        
        # Save if best
        if is_best:
            # Add metric to metadata
            if 'metrics' not in kwargs:
                kwargs['metrics'] = {}
            kwargs['metrics'][metric_name] = metric_value
            
            # Save checkpoint
            checkpoint_path = self.save_checkpoint(model, **kwargs)
            
            # Update best tracking
            self.best_metric = metric_value
            self.best_checkpoint_path = checkpoint_path
            
            # Also save as 'best_model.pt' for easy access
            best_path = self.checkpoint_dir / f'{self.model_name}_best.pt'
            shutil.copy(checkpoint_path, best_path)
            
            print(f"New best model! {metric_name}: {metric_value:.4f}")
            
            return True
        else:
            print(f"Not best model. Current: {metric_value:.4f}, Best: {self.best_metric:.4f}")
            return False
    
    def list_checkpoints(self) -> list:
        """
        List all available checkpoints.
        
        Returns:
            List of checkpoint file paths
        """
        checkpoints = sorted(self.checkpoint_dir.glob(f'{self.model_name}*.pt'))
        return [str(cp) for cp in checkpoints]
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """
        Get the most recent checkpoint.
        
        Returns:
            Path to latest checkpoint, or None if no checkpoints exist
        """
        checkpoints = self.list_checkpoints()
        
        if not checkpoints:
            return None
        
        # Return most recent (sorted by filename includes timestamp)
        return checkpoints[-1]
    
    def get_best_checkpoint(self) -> Optional[str]:
        """
        Get the best checkpoint based on tracked metric.
        
        Returns:
            Path to best checkpoint
        """
        return self.best_checkpoint_path


def save_model_for_deployment(model: torch.nn.Module,
                              save_path: str,
                              example_input: Optional[torch.Tensor] = None,
                              metadata: Optional[Dict] = None):
    """
    Save model in deployment-ready format.
    
    Uses TorchScript for production deployment.
    
    Args:
        model: Model to save
        save_path: Where to save
        example_input: Example input for tracing (recommended)
        metadata: Additional info to save
    """
    # Put model in eval mode
    model.eval()
    
    if example_input is not None:
        # Use tracing for better performance
        print("Tracing model with example input...")
        traced_model = torch.jit.trace(model, example_input)
    else:
        # Use scripting (slower but more flexible)
        print("Scripting model...")
        traced_model = torch.jit.script(model)
    
    # Save traced model
    traced_model.save(save_path)
    print(f"Deployment model saved: {save_path}")
    
    # Save metadata
    if metadata:
        metadata_path = Path(save_path).with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Model Checkpointing Demo")
    print("=" * 60)
    
    # Create a simple model
    import torch.nn as nn
    
    model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 5)
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print("\n1. Creating checkpoint manager...")
    checkpoint_manager = ModelCheckpoint(
        checkpoint_dir='./test_checkpoints',
        model_name='demo_model'
    )
    
    print("\n2. Simulating training and checkpointing...")
    # Simulate training epochs
    for epoch in range(5):
        # Fake training...
        fake_loss = 1.0 / (epoch + 1)  # Decreasing loss
        fake_accuracy = 0.5 + 0.1 * epoch  # Increasing accuracy
        
        print(f"\nEpoch {epoch + 1}:")
        print(f"  Loss: {fake_loss:.4f}, Accuracy: {fake_accuracy:.2f}")
        
        # Save checkpoint
        checkpoint_manager.save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch + 1,
            metrics={'loss': fake_loss, 'accuracy': fake_accuracy},
            metadata={'learning_rate': 0.001, 'batch_size': 32}
        )
        
        # Try to save as best model
        checkpoint_manager.save_best_model(
            model=model,
            metric_value=fake_accuracy,
            metric_name='accuracy',
            higher_is_better=True,
            optimizer=optimizer,
            epoch=epoch + 1
        )
    
    print("\n3. Listing all checkpoints...")
    all_checkpoints = checkpoint_manager.list_checkpoints()
    print(f"Found {len(all_checkpoints)} checkpoints")
    
    print("\n4. Loading latest checkpoint...")
    latest = checkpoint_manager.get_latest_checkpoint()
    if latest:
        print(f"Latest checkpoint: {latest}")
        loaded = checkpoint_manager.load_checkpoint(latest, model, optimizer)
        print(f"Loaded epoch: {loaded['epoch']}")
    
    print("\n5. Loading best checkpoint...")
    best = checkpoint_manager.get_best_checkpoint()
    if best:
        print(f"Best checkpoint: {best}")
    
    print("\n6. Saving for deployment...")
    example_input = torch.randn(1, 10)
    save_model_for_deployment(
        model=model,
        save_path='./test_checkpoints/deployed_model.pt',
        example_input=example_input,
        metadata={'version': '1.0', 'purpose': 'demo'}
    )
    
    print("\n" + "=" * 60)
    print("Checkpointing demo complete!")
    print("=" * 60)
