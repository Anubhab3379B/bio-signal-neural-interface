"""
Intent Inference Module (O5)

This module implements intent inference from biological signals.
It covers:
- Temporal pattern recognition in bio-signals
- Mapping signals to discrete or continuous intents
- Evaluation under controlled assumptions

Core to any assistive or prosthetic system.
"""

# Import necessary libraries
import numpy as np  # Numerical operations
import torch  # PyTorch for deep learning
import torch.nn as nn  # Neural network modules
import torch.optim as optim  # Optimizers
from typing import List, Dict, Tuple, Optional  # Type hints
from sklearn.metrics import accuracy_score, confusion_matrix  # For evaluation


class TemporalCNN(nn.Module):
    """
    Temporal Convolutional Neural Network for pattern recognition in bio-signals.
    
    This network processes time-series data using 1D convolutions that can
    detect temporal patterns across different time scales.
    
    Architecture:
        Input time series -> Conv1D layers -> Global pooling -> Dense layers -> Output
    """
    
    def __init__(self, input_channels: int = 1, sequence_length: int = 100,
                 num_classes: int = 5):
        """
        Initialize the Temporal CNN.
        
        Args:
            input_channels: Number of input channels (e.g., 1 for single sensor)
            sequence_length: Length of input time series
            num_classes: Number of intent classes to predict
        """
        # Call parent class initializer
        super(TemporalCNN, self).__init__()
        
        # Store parameters
        self.input_channels = input_channels
        self.sequence_length = sequence_length
        self.num_classes = num_classes
        
        # First convolutional layer
        # Processes input sequences with kernel size 5
        # Input: (batch, input_channels, sequence_length)
        # Output: (batch, 32, sequence_length)
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=32,
                               kernel_size=5, padding=2)
        
        # Batch normalization for conv1
        self.bn1 = nn.BatchNorm1d(32)
        
        # Max pooling to reduce temporal dimension
        # Reduces sequence length by factor of 2
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        
        # Second convolutional layer
        # Input: (batch, 32, sequence_length/2)
        # Output: (batch, 64, sequence_length/2)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64,
                               kernel_size=5, padding=2)
        
        # Batch normalization for conv2
        self.bn2 = nn.BatchNorm1d(64)
        
        # Second pooling layer
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        # Third convolutional layer
        # Input: (batch, 64, sequence_length/4)
        # Output: (batch, 128, sequence_length/4)
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128,
                               kernel_size=3, padding=1)
        
        # Batch normalization for conv3
        self.bn3 = nn.BatchNorm1d(128)
        
        # Global average pooling
        # Reduces entire time dimension to single value per channel
        # Output: (batch, 128)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Fully connected layers for classification
        self.fc1 = nn.Linear(128, 64)  # Hidden layer
        self.dropout = nn.Dropout(p=0.5)  # Dropout to prevent overfitting
        self.fc2 = nn.Linear(64, num_classes)  # Output layer
        
        # Activation function
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_channels, sequence_length)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # First conv block: Conv -> BatchNorm -> ReLU -> Pool
        x = self.conv1(x)  # Apply convolution
        x = self.bn1(x)    # Normalize
        x = self.relu(x)   # Activation
        x = self.pool1(x)  # Downsample
        
        # Second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)
        
        # Third conv block (no pooling)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        
        # Global average pooling across time dimension
        # This gives us a fixed-size representation regardless of input length
        x = self.global_pool(x)  # Shape: (batch, 128, 1)
        
        # Flatten: (batch, 128, 1) -> (batch, 128)
        x = x.squeeze(-1)
        
        # Fully connected layers
        x = self.fc1(x)        # Hidden layer
        x = self.relu(x)       # Activation
        x = self.dropout(x)    # Dropout
        x = self.fc2(x)        # Output layer
        
        # Return logits (no softmax here; we'll use CrossEntropyLoss which includes it)
        return x


class LSTMIntentClassifier(nn.Module):
    """
    LSTM-based classifier for intent recognition from sequential bio-signals.
    
    LSTM (Long Short-Term Memory) networks are particularly good at
    learning long-term temporal dependencies in sequential data.
    """
    
    def __init__(self, input_size: int = 15, hidden_size: int = 64,
                 num_layers: int = 2, num_classes: int = 5):
        """
        Initialize the LSTM classifier.
        
        Args:
            input_size: Number of features per time step
            hidden_size: Number of hidden units in LSTM
            num_layers: Number of LSTM layers to stack
            num_classes: Number of intent classes
        """
        super(LSTMIntentClassifier, self).__init__()
        
        # Store parameters
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        # LSTM layer
        # Input: (batch, sequence_length, input_size)
        # Output: (batch, sequence_length, hidden_size)
        # batch_first=True means input has shape (batch, seq, features)
        self.lstm = nn.LSTM(input_size=input_size,
                           hidden_size=hidden_size,
                           num_layers=num_layers,
                           batch_first=True,
                           dropout=0.3 if num_layers > 1 else 0)
        
        # Fully connected layer to produce class logits
        # We only use the final hidden state, so input is hidden_size
        self.fc = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Pass through LSTM
        # lstm_out: (batch, seq_len, hidden_size) - all hidden states
        # h_n: (num_layers, batch, hidden_size) - final hidden state per layer
        # c_n: (num_layers, batch, hidden_size) - final cell state per layer
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use the final hidden state from the last layer
        # h_n[-1] has shape (batch, hidden_size)
        final_hidden = h_n[-1]
        
        # Pass through fully connected layer
        logits = self.fc(final_hidden)
        
        return logits


class IntentInferenceSystem:
    """
    Complete system for inferring user intent from bio-signals.
    
    This system can:
    - Train on labeled bio-signal data
    - Classify discrete intents (e.g., "grasp", "release", "point")
    - Regress continuous intents (e.g., desired force, direction)
    - Evaluate performance with various metrics
    """
    
    def __init__(self, model_type: str = 'lstm', input_size: int = 15,
                 num_classes: int = 5, sequence_length: int = 100):
        """
        Initialize the intent inference system.
        
        Args:
            model_type: Type of model ('lstm' or 'tcn')
            input_size: Number of features per time step
            num_classes: Number of intent classes
            sequence_length: Length of input sequences
        """
        self.model_type = model_type
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        
        # Create the appropriate model
        if model_type == 'lstm':
            self.model = LSTMIntentClassifier(input_size=input_size,
                                             hidden_size=64,
                                             num_layers=2,
                                             num_classes=num_classes)
        elif model_type == 'tcn':
            self.model = TemporalCNN(input_channels=input_size,
                                    sequence_length=sequence_length,
                                    num_classes=num_classes)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Set model to training mode
        self.model.train()
        
        # Create optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Loss function for classification
        # CrossEntropyLoss combines LogSoftmax and NLLLoss
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.training_losses = []
        self.validation_accuracies = []
    
    def train_epoch(self, train_data: np.ndarray, train_labels: np.ndarray,
                   batch_size: int = 32) -> float:
        """
        Train for one epoch.
        
        Args:
            train_data: Training sequences, shape (n_samples, seq_len, features) for LSTM
                       or (n_samples, features, seq_len) for TCN
            train_labels: Training labels, shape (n_samples,)
            batch_size: Batch size for training
        
        Returns:
            Average loss for this epoch
        """
        # Convert to PyTorch tensors
        data_tensor = torch.FloatTensor(train_data)
        labels_tensor = torch.LongTensor(train_labels)  # Long for classification
        
        # Shuffle data
        perm = torch.randperm(len(data_tensor))
        data_shuffled = data_tensor[perm]
        labels_shuffled = labels_tensor[perm]
        
        # Track epoch loss
        epoch_loss = 0.0
        n_batches = 0
        
        # Process batches
        for i in range(0, len(data_shuffled), batch_size):
            # Get batch
            batch_data = data_shuffled[i:i+batch_size]
            batch_labels = labels_shuffled[i:i+batch_size]
            
            # Skip small batches
            if len(batch_data) < 2:
                continue
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            logits = self.model(batch_data)
            
            # Compute loss
            loss = self.criterion(logits, batch_labels)
            
            # Backward pass
            loss.backward()
            
            # Update weights
            self.optimizer.step()
            
            # Track loss
            epoch_loss += loss.item()
            n_batches += 1
        
        # Calculate average loss
        avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
        self.training_losses.append(avg_loss)
        
        return avg_loss
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """
        Make predictions on data.
        
        Args:
            data: Input sequences to classify
        
        Returns:
            Predicted class labels
        """
        # Set to evaluation mode
        self.model.eval()
        
        # Disable gradients
        with torch.no_grad():
            # Convert to tensor
            data_tensor = torch.FloatTensor(data)
            
            # Forward pass
            logits = self.model(data_tensor)
            
            # Get predicted classes (argmax of logits)
            predictions = torch.argmax(logits, dim=1)
            
            # Convert to numpy
            predictions_np = predictions.numpy()
        
        # Set back to training mode
        self.model.train()
        
        return predictions_np
    
    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            data: Input sequences
        
        Returns:
            Class probabilities, shape (n_samples, num_classes)
        """
        # Set to evaluation mode
        self.model.eval()
        
        with torch.no_grad():
            data_tensor = torch.FloatTensor(data)
            logits = self.model(data_tensor)
            
            # Apply softmax to get probabilities
            probabilities = torch.softmax(logits, dim=1)
            probabilities_np = probabilities.numpy()
        
        self.model.train()
        
        return probabilities_np
    
    def evaluate(self, test_data: np.ndarray, test_labels: np.ndarray) -> Dict:
        """
        Evaluate the model on test data.
        
        Args:
            test_data: Test sequences
            test_labels: True labels
        
        Returns:
            Dictionary containing evaluation metrics
        """
        # Make predictions
        predictions = self.predict(test_data)
        
        # Calculate accuracy
        # Accuracy = (number of correct predictions) / (total predictions)
        accuracy = accuracy_score(test_labels, predictions)
        
        # Calculate confusion matrix
        # Shows which classes are confused with each other
        conf_matrix = confusion_matrix(test_labels, predictions)
        
        # Calculate per-class accuracy
        per_class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
        
        # Store validation accuracy
        self.validation_accuracies.append(accuracy)
        
        # Return metrics
        return {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'per_class_accuracy': per_class_accuracy,
            'num_samples': len(test_labels)
        }
    
    def map_to_continuous_intent(self, probabilities: np.ndarray,
                                 intent_vectors: np.ndarray) -> np.ndarray:
        """
        Map discrete class probabilities to continuous intent values.
        
        For example, if we have classes [0, 1, 2, 3, 4] representing
        different grasp forces, we can map to continuous force values.
        
        Args:
            probabilities: Class probabilities, shape (n_samples, num_classes)
            intent_vectors: Continuous values for each class, shape (num_classes, output_dim)
                           e.g., [[0.0], [0.25], [0.5], [0.75], [1.0]] for force
        
        Returns:
            Continuous intent values, shape (n_samples, output_dim)
        """
        # Weighted sum of intent vectors using probabilities as weights
        # This gives us a "soft" mapping from discrete to continuous
        continuous_intents = np.dot(probabilities, intent_vectors)
        
        return continuous_intents


def generate_simulated_intent_data(n_samples: int = 500,
                                   sequence_length: int = 100,
                                   n_features: int = 15,
                                   n_classes: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate simulated bio-signal data with intent labels.
    
    This creates synthetic data for demonstration purposes.
    
    Args:
        n_samples: Number of samples to generate
        sequence_length: Length of each sequence
        n_features: Number of features per time step
        n_classes: Number of intent classes
    
    Returns:
        Tuple of (data, labels)
            data: shape (n_samples, sequence_length, n_features) for LSTM
            labels: shape (n_samples,)
    """
    # Initialize arrays
    data = np.zeros((n_samples, sequence_length, n_features))
    labels = np.zeros(n_samples, dtype=int)
    
    # Generate data for each class
    for i in range(n_samples):
        # Randomly assign a class
        class_label = np.random.randint(0, n_classes)
        labels[i] = class_label
        
        # Generate sequence with patterns specific to this class
        # Each class has a different frequency and amplitude
        base_freq = 5.0 + class_label * 2.0  # Different base frequency for each class
        t = np.linspace(0, 1, sequence_length)
        
        for j in range(n_features):
            # Create signal with class-specific patterns
            # Add some variation across features
            freq = base_freq + j * 0.5
            amplitude = 0.5 + class_label * 0.1
            
            # Generate sinusoidal pattern
            signal = amplitude * np.sin(2 * np.pi * freq * t)
            
            # Add noise
            noise = 0.1 * np.random.randn(sequence_length)
            
            # Store in data array
            data[i, :, j] = signal + noise
    
    return data, labels


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Intent Inference System Demo")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 1. Generate simulated data
    print("\n1. Generating simulated bio-signal data...")
    train_data, train_labels = generate_simulated_intent_data(n_samples=400,
                                                               sequence_length=100,
                                                               n_features=15,
                                                               n_classes=5)
    test_data, test_labels = generate_simulated_intent_data(n_samples=100,
                                                            sequence_length=100,
                                                            n_features=15,
                                                            n_classes=5)
    print(f"   Training data: {train_data.shape}, Labels: {train_labels.shape}")
    print(f"   Test data: {test_data.shape}, Labels: {test_labels.shape}")
    
    # 2. Create LSTM-based intent inference system
    print("\n2. Creating LSTM-based intent inference system...")
    lstm_system = IntentInferenceSystem(model_type='lstm',
                                       input_size=15,
                                       num_classes=5,
                                       sequence_length=100)
    print(f"   System created with {lstm_system.model_type.upper()} model")
    
    # 3. Train the system
    print("\n3. Training the system...")
    for epoch in range(10):
        loss = lstm_system.train_epoch(train_data, train_labels, batch_size=32)
        if (epoch + 1) % 2 == 0:
            print(f"   Epoch {epoch+1}/10, Loss: {loss:.4f}")
    
    # 4. Evaluate on test data
    print("\n4. Evaluating on test data...")
    metrics = lstm_system.evaluate(test_data, test_labels)
    print(f"   Test Accuracy: {metrics['accuracy']:.2%}")
    print(f"   Per-class accuracy: {metrics['per_class_accuracy']}")
    
    # 5. Make predictions
    print("\n5. Making predictions...")
    sample_data = test_data[:5]
    predictions = lstm_system.predict(sample_data)
    probabilities = lstm_system.predict_proba(sample_data)
    print(f"   Predicted classes: {predictions}")
    print(f"   True classes: {test_labels[:5]}")
    print(f"   Probabilities shape: {probabilities.shape}")
    
    # 6. Map to continuous intent
    print("\n6. Mapping to continuous intent (e.g., grasp force)...")
    # Define continuous values for each class (e.g., force levels)
    force_levels = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    continuous_intent = lstm_system.map_to_continuous_intent(probabilities, force_levels)
    print(f"   Continuous intent values: {continuous_intent.flatten()}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
