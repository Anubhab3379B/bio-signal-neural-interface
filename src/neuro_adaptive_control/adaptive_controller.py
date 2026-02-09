"""
Neuro-Adaptive AI Control System

This module implements an AI layer that learns the user's neural patterns over time
and adapts to them. The key idea is: "The limb adapts to the human, not the other way around."

Components:
- Online learning: Learns continuously from new data
- Continual learning: Maintains knowledge while learning new patterns
- Domain adaptation: Adapts to individual user's unique patterns

This is a simulation-based implementation using PyTorch.
"""

# Import necessary libraries
import torch  # PyTorch for deep learning
import torch.nn as nn  # Neural network modules
import torch.optim as optim  # Optimization algorithms
import numpy as np  # Numerical operations
from typing import Tuple, List, Dict, Optional  # Type hints for clarity
from collections import deque  # For efficient replay buffer


class AdaptiveNeuralNetwork(nn.Module):
    """
    A neural network that can adapt to user's patterns over time.
    
    This network takes preprocessed bio-signals as input and outputs
    control commands or predictions.
    
    Architecture:
        Input -> Hidden Layer 1 -> Hidden Layer 2 -> Output
        
    All layers use ReLU activation except the output.
    """
    
    def __init__(self, input_size: int, hidden_size: int = 64, output_size: int = 10):
        """
        Initialize the adaptive neural network.
        
        Args:
            input_size: Number of input features (from feature extraction)
            hidden_size: Number of neurons in hidden layers
            output_size: Number of output classes or control dimensions
        """
        # Call the parent class (nn.Module) initializer
        # This is required for all PyTorch neural network modules
        super(AdaptiveNeuralNetwork, self).__init__()
        
        # Define the first fully-connected (linear) layer
        # This transforms input_size features to hidden_size neurons
        self.fc1 = nn.Linear(input_size, hidden_size)
        
        # Define the second hidden layer
        # This transforms hidden_size neurons to another hidden_size neurons
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        
        # Define the output layer
        # This transforms hidden_size neurons to output_size predictions
        self.fc3 = nn.Linear(hidden_size, output_size)
        
        # Define batch normalization layer for first hidden layer
        # Batch normalization helps training stability and speed
        self.bn1 = nn.BatchNorm1d(hidden_size)
        
        # Define batch normalization for second hidden layer
        self.bn2 = nn.BatchNorm1d(hidden_size)
        
        # Define dropout layer to prevent overfitting
        # Dropout randomly sets 30% of neurons to zero during training
        self.dropout = nn.Dropout(p=0.3)
        
        # Define ReLU activation function
        # ReLU(x) = max(0, x) - this adds non-linearity to the network
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        This defines how data flows through the network from input to output.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
        
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Pass input through first linear layer
        x = self.fc1(x)
        
        # Apply batch normalization (only if batch size > 1)
        if x.size(0) > 1:
            x = self.bn1(x)
        
        # Apply ReLU activation function
        x = self.relu(x)
        
        # Apply dropout (only during training)
        x = self.dropout(x)
        
        # Pass through second hidden layer
        x = self.fc2(x)
        
        # Apply batch normalization
        if x.size(0) > 1:
            x = self.bn2(x)
        
        # Apply ReLU activation
        x = self.relu(x)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Pass through output layer (no activation here)
        x = self.fc3(x)
        
        # Return the output
        return x


class ReplayBuffer:
    """
    Experience replay buffer for online learning.
    
    Stores past experiences and allows the model to learn from them.
    This prevents catastrophic forgetting in continual learning.
    """
    
    def __init__(self, capacity: int = 1000):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        # Use deque for efficient FIFO (first-in-first-out) operations
        # When capacity is reached, oldest items are automatically removed
        self.buffer = deque(maxlen=capacity)
    
    def add(self, experience: Tuple[np.ndarray, np.ndarray]):
        """
        Add an experience to the buffer.
        
        Args:
            experience: Tuple of (features, label)
                features: Input features as numpy array
                label: Target label/output as numpy array
        """
        # Append the experience to the buffer
        # If buffer is full, the oldest experience is automatically removed
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample a random batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
        
        Returns:
            Tuple of (features_batch, labels_batch)
        """
        # Determine actual batch size (might be smaller if buffer is not full)
        actual_batch_size = min(batch_size, len(self.buffer))
        
        # Randomly select indices from the buffer
        indices = np.random.choice(len(self.buffer), actual_batch_size, replace=False)
        
        # Extract the selected experiences
        batch = [self.buffer[i] for i in indices]
        
        # Separate features and labels
        features = np.array([exp[0] for exp in batch])  # All features
        labels = np.array([exp[1] for exp in batch])    # All labels
        
        # Return the batch
        return features, labels
    
    def size(self) -> int:
        """Get the current number of experiences in the buffer."""
        return len(self.buffer)


class NeuroAdaptiveController:
    """
    Main controller that implements neuro-adaptive learning.
    
    This class combines:
    - A neural network for pattern recognition
    - Online learning to adapt to new data
    - Replay buffer to prevent forgetting
    - Domain adaptation techniques
    """
    
    def __init__(self, input_size: int, output_size: int, learning_rate: float = 0.001,
                 buffer_capacity: int = 1000):
        """
        Initialize the neuro-adaptive controller.
        
        Args:
            input_size: Number of input features
            output_size: Number of output classes/dimensions
            learning_rate: How fast the model learns (smaller = more stable)
            buffer_capacity: Size of the replay buffer
        """
        # Create the neural network model
        self.model = AdaptiveNeuralNetwork(input_size, hidden_size=64, output_size=output_size)
        
        # Set the model to training mode (enables dropout and batch norm training)
        self.model.train()
        
        # Create the optimizer (Adam is good for adaptive learning)
        # Adam adapts the learning rate for each parameter automatically
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Create the loss function (Mean Squared Error for regression)
        # MSE = average of (prediction - target)^2
        self.criterion = nn.MSELoss()
        
        # Create the replay buffer for continual learning
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        # Track training statistics
        self.training_losses = []  # List to store loss values over time
        self.adaptation_count = 0  # Count how many times we've adapted
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Make a prediction based on input features.
        
        Args:
            features: Input features as numpy array of shape (n_samples, input_size)
        
        Returns:
            Predictions as numpy array of shape (n_samples, output_size)
        """
        # Set model to evaluation mode (disables dropout and uses running stats for batch norm)
        self.model.eval()
        
        # Disable gradient computation for efficiency (we're not training here)
        with torch.no_grad():
            # Convert numpy array to PyTorch tensor
            features_tensor = torch.FloatTensor(features)
            
            # If features is 1D, add batch dimension
            if features_tensor.dim() == 1:
                features_tensor = features_tensor.unsqueeze(0)  # Add batch dimension
            
            # Pass through the model to get predictions
            predictions = self.model(features_tensor)
            
            # Convert predictions back to numpy array
            predictions_np = predictions.numpy()
        
        # Set model back to training mode
        self.model.train()
        
        # Return predictions
        return predictions_np
    
    def adapt(self, features: np.ndarray, labels: np.ndarray, 
              use_replay: bool = True, replay_ratio: float = 0.5) -> float:
        """
        Adapt the model based on new data (online learning).
        
        This is the core of the adaptive learning process. The model learns
        from new data while optionally reviewing past experiences to avoid forgetting.
        
        Args:
            features: New input features, shape (n_samples, input_size)
            labels: Corresponding target labels, shape (n_samples, output_size)
            use_replay: Whether to use experience replay
            replay_ratio: Ratio of replay samples to new samples (0.5 = 50% replay, 50% new)
        
        Returns:
            Training loss for this adaptation step
        """
        # Convert inputs to PyTorch tensors
        features_tensor = torch.FloatTensor(features)
        labels_tensor = torch.FloatTensor(labels)
        
        # Ensure tensors have batch dimension
        if features_tensor.dim() == 1:
            features_tensor = features_tensor.unsqueeze(0)
        if labels_tensor.dim() == 1:
            labels_tensor = labels_tensor.unsqueeze(0)
        
        # Add new experiences to replay buffer
        for i in range(len(features)):
            self.replay_buffer.add((features[i], labels[i]))
        
        # Prepare training batch
        if use_replay and self.replay_buffer.size() > 10:
            # Calculate how many replay samples to use
            batch_size = len(features)
            replay_size = int(batch_size * replay_ratio)
            
            # Sample from replay buffer
            replay_features, replay_labels = self.replay_buffer.sample(replay_size)
            
            # Combine new data with replay data
            combined_features = np.vstack([features, replay_features])
            combined_labels = np.vstack([labels, replay_labels])
            
            # Convert combined data to tensors
            features_tensor = torch.FloatTensor(combined_features)
            labels_tensor = torch.FloatTensor(combined_labels)
        
        # Zero the gradients from previous step
        # Gradients accumulate by default, so we need to clear them
        self.optimizer.zero_grad()
        
        # Forward pass: compute predictions
        predictions = self.model(features_tensor)
        
        # Compute loss (how far predictions are from labels)
        loss = self.criterion(predictions, labels_tensor)
        
        # Backward pass: compute gradients
        # This calculates how each parameter should change to reduce loss
        loss.backward()
        
        # Update model parameters using the optimizer
        # This actually changes the weights based on the gradients
        self.optimizer.step()
        
        # Store the loss value for tracking
        loss_value = loss.item()  # Extract scalar value from tensor
        self.training_losses.append(loss_value)
        
        # Increment adaptation counter
        self.adaptation_count += 1
        
        # Return the loss value
        return loss_value
    
    def continual_learn(self, new_features: np.ndarray, new_labels: np.ndarray,
                       epochs: int = 5) -> List[float]:
        """
        Perform continual learning on a new batch of data.
        
        Unlike single adaptation, this trains for multiple epochs on new data
        while using replay to maintain previous knowledge.
        
        Args:
            new_features: New training features
            new_labels: New training labels
            epochs: Number of training epochs
        
        Returns:
            List of losses for each epoch
        """
        epoch_losses = []  # Store loss for each epoch
        
        # Train for multiple epochs
        for epoch in range(epochs):
            # Perform one adaptation step with replay
            loss = self.adapt(new_features, new_labels, use_replay=True, replay_ratio=0.7)
            
            # Store the loss
            epoch_losses.append(loss)
        
        # Return all epoch losses
        return epoch_losses
    
    def domain_adapt(self, source_features: np.ndarray, source_labels: np.ndarray,
                     target_features: np.ndarray, adaptation_steps: int = 10) -> List[float]:
        """
        Perform domain adaptation from source domain to target domain.
        
        Domain adaptation helps when we have labeled data from one user (source)
        and need to adapt to a new user (target) with unlabeled data.
        
        This is a simplified implementation - in practice, more sophisticated
        techniques like adversarial domain adaptation would be used.
        
        Args:
            source_features: Features from the source domain (with labels)
            source_labels: Labels for source domain
            target_features: Features from the target domain (no labels)
            adaptation_steps: Number of adaptation iterations
        
        Returns:
            List of losses during adaptation
        """
        adaptation_losses = []
        
        # First, train on source domain
        print(f"   Training on source domain...")
        for step in range(adaptation_steps // 2):
            loss = self.adapt(source_features, source_labels, use_replay=False)
            adaptation_losses.append(loss)
        
        # Then, gradually adapt to target domain using pseudo-labels
        print(f"   Adapting to target domain...")
        for step in range(adaptation_steps // 2):
            # Generate pseudo-labels for target data using current model
            pseudo_labels = self.predict(target_features)
            
            # Train on target domain with pseudo-labels
            # Use lower weight for pseudo-labels (they might be wrong)
            loss = self.adapt(target_features, pseudo_labels, use_replay=True, replay_ratio=0.8)
            adaptation_losses.append(loss)
        
        return adaptation_losses
    
    def get_stats(self) -> Dict[str, any]:
        """
        Get statistics about the controller's learning progress.
        
        Returns:
            Dictionary containing various statistics
        """
        stats = {
            'adaptation_count': self.adaptation_count,  # How many times we've adapted
            'replay_buffer_size': self.replay_buffer.size(),  # Current buffer size
            'total_losses': len(self.training_losses),  # Total training steps
        }
        
        # Add loss statistics if we have any losses
        if len(self.training_losses) > 0:
            stats['mean_loss'] = np.mean(self.training_losses)
            stats['latest_loss'] = self.training_losses[-1]
            stats['min_loss'] = np.min(self.training_losses)
        
        return stats
    
    def save_model(self, filepath: str):
        """
        Save the model to a file.
        
        Args:
            filepath: Path where to save the model
        """
        # Save both the model state and optimizer state
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_losses': self.training_losses,
            'adaptation_count': self.adaptation_count
        }, filepath)
        print(f"   Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a saved model from a file.
        
        Args:
            filepath: Path to the saved model
        """
        # Load the checkpoint
        checkpoint = torch.load(filepath)
        
        # Restore model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Restore training history
        self.training_losses = checkpoint['training_losses']
        self.adaptation_count = checkpoint['adaptation_count']
        
        print(f"   Model loaded from {filepath}")


# Example usage demonstration
if __name__ == "__main__":
    print("=" * 60)
    print("Neuro-Adaptive AI Control System Demo")
    print("=" * 60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 1. Create the controller
    print("\n1. Creating neuro-adaptive controller...")
    # Assume we have 15 input features (from feature extraction)
    # and want to classify into 5 movement types
    controller = NeuroAdaptiveController(input_size=15, output_size=5, learning_rate=0.001)
    print(f"   Controller created with {controller.get_stats()}")
    
    # 2. Generate some simulated training data
    print("\n2. Generating simulated training data...")
    n_samples = 100
    train_features = np.random.randn(n_samples, 15)  # Random features
    train_labels = np.random.randn(n_samples, 5)     # Random labels (in practice, these would be meaningful)
    print(f"   Generated {n_samples} training samples")
    
    # 3. Perform initial learning
    print("\n3. Performing initial learning...")
    initial_losses = controller.continual_learn(train_features[:50], train_labels[:50], epochs=10)
    print(f"   Initial training complete. Final loss: {initial_losses[-1]:.4f}")
    
    # 4. Perform online adaptation with new data
    print("\n4. Simulating online adaptation...")
    new_features = train_features[50:60]  # 10 new samples
    new_labels = train_labels[50:60]
    loss = controller.adapt(new_features, new_labels, use_replay=True)
    print(f"   Adapted to new data. Loss: {loss:.4f}")
    
    # 5. Make predictions
    print("\n5. Making predictions on test data...")
    test_features = np.random.randn(5, 15)  # 5 test samples
    predictions = controller.predict(test_features)
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Sample prediction: {predictions[0]}")
    
    # 6. Display controller statistics
    print("\n6. Controller statistics:")
    stats = controller.get_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
