"""
Uncertainty Quantification Module

This module provides uncertainty estimation for neural network predictions.
Implements Monte Carlo Dropout and ensemble methods for reliable uncertainty estimates.

UPGRADE: Adds safety and reliability to the system by knowing when the model is unsure.
"""

import torch  # PyTorch for neural networks
import torch.nn as nn  # Neural network modules
import torch.nn.functional as F  # Neural network functions
import numpy as np  # Numerical operations
from typing import Tuple, Optional, List  # Type hints


class MCDropoutModel(nn.Module):
    """
    Neural network with Monte Carlo Dropout for uncertainty estimation.
    
    HOW IT WORKS:
    - Dropout is usually only active during training
    - MC Dropout keeps dropout active during inference too
    - Run multiple forward passes with different dropout masks
    - Variance in predictions = uncertainty
    
    BENEFITS:
    - Know when model is confident vs. unsure
    - Reject uncertain predictions for safety
    - Request human input when needed
    """
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int, 
                 dropout_rate: float = 0.2):
        """
        Initialize the MC Dropout model.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of neurons in hidden layers
            output_size: Number of output classes or values
            dropout_rate: Dropout probability (0.1-0.3 typical)
        
        Line-by-line explanation:
        """
        super(MCDropoutModel, self).__init__()
        
        # Define network layers
        # Layer 1: Input to first hidden layer
        self.fc1 = nn.Linear(input_size, hidden_size)
        # Batch normalization for stable training
        self.bn1 = nn.BatchNorm1d(hidden_size)
        # Dropout layer - THIS STAYS ACTIVE DURING INFERENCE
        self.dropout1 = nn.Dropout(p=dropout_rate)
        
        # Layer 2: First hidden to second hidden
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        
        # Layer 3: Second hidden to output
        self.fc3 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        """
        Forward pass through the network.
        
        Dropout is applied even in eval() mode for uncertainty estimation.
        """
        # First layer: linear -> batch norm -> relu -> dropout
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)  # Active in both train and eval mode
        
        # Second layer: linear -> batch norm -> relu -> dropout
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)  # Active in both train and eval mode
        
        # Output layer: linear only (no activation for flexibility)
        x = self.fc3(x)
        
        return x
    
    def predict_with_uncertainty(self, x: torch.Tensor, 
                                 n_samples: int = 50) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict with uncertainty estimation using Monte Carlo Dropout.
        
        Args:
            x: Input tensor
            n_samples: Number of forward passes (more = better estimate, but slower)
        
        Returns:
            mean: Mean prediction across samples
            std: Standard deviation (uncertainty measure)
        
        Line-by-line explanation:
        """
        # Put model in eval mode (but dropout stays active)
        self.eval()
        
        # Store predictions from multiple forward passes
        predictions = []
        
        # Run multiple forward passes
        with torch.no_grad():  # Don't compute gradients (faster)
            for _ in range(n_samples):
                # Each forward pass has different dropout mask
                pred = self.forward(x)
                predictions.append(pred)
        
        # Stack all predictions into a single tensor
        # Shape: (n_samples, batch_size, output_size)
        predictions = torch.stack(predictions)
        
        # Calculate mean prediction (average across samples)
        mean = predictions.mean(dim=0)
        
        # Calculate standard deviation (measure of uncertainty)
        std = predictions.std(dim=0)
        
        return mean, std


class EnsembleModel:
    """
    Ensemble of multiple models for uncertainty estimation.
    
    HOW IT WORKS:
    - Train multiple models with different initializations
    - Each model sees slightly different data (bootstrap)
    - Disagreement between models = uncertainty
    
    BENEFITS:
    - More accurate than single model
    - More reliable uncertainty estimates
    - Can identify different patterns
    """
    
    def __init__(self, model_class, n_models: int = 5, **model_kwargs):
        """
        Initialize an ensemble of models.
        
        Args:
            model_class: Class of model to create (e.g., MCDropoutModel)
            n_models: Number of models in ensemble (5-10 typical)
            **model_kwargs: Arguments to pass to each model
        
        Line-by-line explanation:
        """
        # Store number of models
        self.n_models = n_models
        
        # Create list of models with different random initializations
        self.models = []
        for _ in range(n_models):
            # Each model is independently initialized
            model = model_class(**model_kwargs)
            self.models.append(model)
    
    def train_ensemble(self, train_data: torch.Tensor, train_labels: torch.Tensor,
                      epochs: int = 10, batch_size: int = 32, learning_rate: float = 0.001):
        """
        Train all models in the ensemble.
        
        Each model is trained on a bootstrap sample (random subset with replacement).
        
        Args:
            train_data: Training features
            train_labels: Training labels
            epochs: Number of training epochs per model
            batch_size: Batch size for training
            learning_rate: Learning rate
        """
        # Total number of training samples
        n_samples = len(train_data)
        
        # Train each model
        for idx, model in enumerate(self.models):
            print(f"Training model {idx + 1}/{self.n_models}...")
            
            # Create bootstrap sample (sample WITH replacement)
            # This means each model sees slightly different data
            bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)
            bootstrap_data = train_data[bootstrap_indices]
            bootstrap_labels = train_labels[bootstrap_indices]
            
            # Set up optimizer and loss
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            criterion = nn.CrossEntropyLoss()  # For classification
            
            # Training loop
            model.train()
            for epoch in range(epochs):
                # Shuffle data
                perm = torch.randperm(len(bootstrap_data))
                
                # Mini-batch training
                for i in range(0, len(bootstrap_data), batch_size):
                    # Get batch
                    batch_idx = perm[i:i+batch_size]
                    batch_data = bootstrap_data[batch_idx]
                    batch_labels = bootstrap_labels[batch_idx]
                    
                    # Forward pass
                    optimizer.zero_grad()
                    outputs = model(batch_data)
                    loss = criterion(outputs, batch_labels)
                    
                    # Backward pass
                    loss.backward()
                    optimizer.step()
    
    def predict_with_uncertainty(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict with uncertainty using ensemble disagreement.
        
        Args:
            x: Input tensor
        
        Returns:
            mean: Mean prediction across ensemble
            std: Standard deviation (uncertainty from disagreement)
        """
        # Get predictions from all models
        predictions = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(x)
                predictions.append(pred)
        
        # Stack predictions: (n_models, batch_size, output_size)
        predictions = torch.stack(predictions)
        
        # Mean and std across models
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)
        
        return mean, std


def calibrate_uncertainty(predictions: np.ndarray, 
                         uncertainties: np.ndarray,
                         true_labels: np.ndarray,
                         n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calibrate uncertainty estimates to match actual error rates.
    
    WHAT THIS DOES:
    - Bin predictions by uncertainty level
    - Calculate actual error rate in each bin
    - Compare predicted uncertainty vs actual error
    
    RESULT: Know if uncertainty estimates are reliable
    
    Args:
        predictions: Model predictions
        uncertainties: Uncertainty estimates
        true_labels: True labels
        n_bins: Number of bins for calibration
    
    Returns:
        bin_uncertainties: Average uncertainty per bin
        bin_errors: Actual error rate per bin
    """
    # Sort by uncertainty
    sorted_indices = np.argsort(uncertainties)
    sorted_uncertainties = uncertainties[sorted_indices]
    sorted_predictions = predictions[sorted_indices]
    sorted_labels = true_labels[sorted_indices]
    
    # Create bins
    bin_size = len(uncertainties) // n_bins
    bin_uncertainties = []
    bin_errors = []
    
    # Calculate stats for each bin
    for i in range(n_bins):
        # Get samples in this bin
        start_idx = i * bin_size
        end_idx = start_idx + bin_size if i < n_bins - 1 else len(uncertainties)
        
        bin_unc = sorted_uncertainties[start_idx:end_idx]
        bin_pred = sorted_predictions[start_idx:end_idx]
        bin_true = sorted_labels[start_idx:end_idx]
        
        # Average uncertainty in bin
        avg_uncertainty = np.mean(bin_unc)
        
        # Actual error rate in bin
        error_rate = np.mean(bin_pred != bin_true)
        
        bin_uncertainties.append(avg_uncertainty)
        bin_errors.append(error_rate)
    
    return np.array(bin_uncertainties), np.array(bin_errors)


def reject_uncertain_predictions(predictions: np.ndarray,
                                 uncertainties: np.ndarray,
                                 threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reject predictions with high uncertainty.
    
    SAFETY FEATURE:
    - Don't act on uncertain predictions
    - Request human input instead
    - Critical for safety-critical applications
    
    Args:
        predictions: Model predictions
        uncertainties: Uncertainty estimates
        threshold: Reject predictions with uncertainty > this
    
    Returns:
        accepted_predictions: Only confident predictions
        accepted_indices: Indices of accepted predictions
    """
    # Find predictions with low uncertainty (confident)
    confident_mask = uncertainties <= threshold
    
    # Filter to confident predictions only
    accepted_predictions = predictions[confident_mask]
    accepted_indices = np.where(confident_mask)[0]
    
    # Report rejection rate
    rejection_rate = 1 - (len(accepted_predictions) / len(predictions))
    print(f"Rejection rate: {rejection_rate:.1%}")
    print(f"Accepted {len(accepted_predictions)}/{len(predictions)} predictions")
    
    return accepted_predictions, accepted_indices


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Uncertainty Quantification Demo")
    print("=" * 60)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    print("\n1. Creating MC Dropout model...")
    # Create model with uncertainty estimation
    model = MCDropoutModel(input_size=10, hidden_size=32, output_size=3, dropout_rate=0.2)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    print("\n2. Generating synthetic data...")
    # Create synthetic data
    n_samples = 1000
    X = torch.randn(n_samples, 10)
    y = torch.randint(0, 3, (n_samples,))
    
    print("\n3. Training model...")
    # Simple training loop
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(20):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/20, Loss: {loss.item():.4f}")
    
    print("\n4. Testing uncertainty estimation...")
    # Test on new data
    X_test = torch.randn(100, 10)
    
    # Get predictions with uncertainty
    mean_pred, uncertainty = model.predict_with_uncertainty(X_test, n_samples=50)
    
    # Convert to class predictions
    class_pred = torch.argmax(mean_pred, dim=1)
    
    # Average uncertainty per prediction
    avg_uncertainty = uncertainty.mean(dim=1).numpy()
    
    print(f"Average uncertainty: {avg_uncertainty.mean():.4f}")
    print(f"Min uncertainty: {avg_uncertainty.min():.4f}")
    print(f"Max uncertainty: {avg_uncertainty.max():.4f}")
    
    print("\n5. Demonstrating rejection of uncertain predictions...")
    # Reject high-uncertainty predictions
    threshold = np.median(avg_uncertainty)
    accepted_pred, accepted_idx = reject_uncertain_predictions(
        class_pred.numpy(), avg_uncertainty, threshold=threshold
    )
    
    print("\n6. Creating ensemble model...")
    # Create ensemble for comparison
    ensemble = EnsembleModel(MCDropoutModel, n_models=3,
                            input_size=10, hidden_size=32, output_size=3)
    
    print("Training ensemble...")
    ensemble.train_ensemble(X, y, epochs=10, batch_size=32)
    
    # Get ensemble predictions
    ensemble_mean, ensemble_std = ensemble.predict_with_uncertainty(X_test)
    ensemble_uncertainty = ensemble_std.mean(dim=1).numpy()
    
    print(f"\nEnsemble average uncertainty: {ensemble_uncertainty.mean():.4f}")
    
    print("\n" + "=" * 60)
    print("Key Takeaways:")
    print("- MC Dropout provides fast uncertainty estimates")
    print("- Ensembles are more accurate but slower")
    print("- Reject uncertain predictions for safety")
    print("- Use calibration to validate uncertainty")
    print("=" * 60)
