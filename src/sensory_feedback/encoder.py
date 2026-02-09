"""
Sensory Feedback Encoding Engine (A3 & O7)

This module converts real-world physical signals (pressure, texture, temperature)
into neural-friendly encodings. It implements:

- Autoencoders / VAEs for signal compression
- Signal-to-spike translation models
- Encoding strategies for different sensory modalities

Goal: Create artificial touch that feels natural (in simulation).

This is conceptual and simulation-stage only.
"""

# Import necessary libraries
import torch  # PyTorch for deep learning
import torch.nn as nn  # Neural network modules
import torch.nn.functional as F  # Activation functions and operations
import torch.optim as optim  # Optimizers
import numpy as np  # Numerical operations
from typing import Tuple, List, Dict, Optional  # Type hints


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder (VAE) for compressing sensory signals.
    
    A VAE learns to compress high-dimensional sensory data (like pressure maps)
    into a low-dimensional latent representation, then reconstruct it.
    
    This is useful for:
    1. Compression: Reducing data size for transmission to neural interface
    2. Denoising: Removing irrelevant variations in sensory data
    3. Feature learning: Learning meaningful representations of sensory input
    
    Architecture:
        Input -> Encoder -> Latent Space (mean & variance) -> Decoder -> Reconstructed Output
    """
    
    def __init__(self, input_dim: int = 100, latent_dim: int = 10):
        """
        Initialize the VAE.
        
        Args:
            input_dim: Dimensionality of input sensory signals (e.g., 100 pressure sensors)
            latent_dim: Dimensionality of compressed latent representation
        """
        # Call parent class initializer
        super(VariationalAutoencoder, self).__init__()
        
        # Store dimensions
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # ===== ENCODER =====
        # The encoder compresses input to latent representation
        
        # First encoder layer: input -> hidden
        self.encoder_fc1 = nn.Linear(input_dim, 64)
        
        # Second encoder layer: hidden -> hidden
        self.encoder_fc2 = nn.Linear(64, 32)
        
        # Latent mean layer: maps to mean of latent distribution
        self.fc_mu = nn.Linear(32, latent_dim)
        
        # Latent log-variance layer: maps to log-variance of latent distribution
        # We use log-variance instead of variance for numerical stability
        self.fc_logvar = nn.Linear(32, latent_dim)
        
        # ===== DECODER =====
        # The decoder reconstructs input from latent representation
        
        # First decoder layer: latent -> hidden
        self.decoder_fc1 = nn.Linear(latent_dim, 32)
        
        # Second decoder layer: hidden -> hidden
        self.decoder_fc2 = nn.Linear(32, 64)
        
        # Output layer: hidden -> reconstructed input
        self.decoder_fc3 = nn.Linear(64, input_dim)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution parameters (mean and log-variance).
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        
        Returns:
            Tuple of (mu, logvar) where:
                mu: Mean of latent distribution, shape (batch_size, latent_dim)
                logvar: Log-variance of latent distribution, shape (batch_size, latent_dim)
        """
        # Pass through first encoder layer with ReLU activation
        # ReLU(x) = max(0, x) adds non-linearity
        h = F.relu(self.encoder_fc1(x))
        
        # Pass through second encoder layer with ReLU
        h = F.relu(self.encoder_fc2(h))
        
        # Compute mean of latent distribution
        mu = self.fc_mu(h)
        
        # Compute log-variance of latent distribution
        logvar = self.fc_logvar(h)
        
        # Return mean and log-variance
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample from latent distribution.
        
        Instead of sampling z ~ N(mu, var) directly (which is not differentiable),
        we sample epsilon ~ N(0, 1) and compute z = mu + epsilon * std.
        This allows backpropagation through the sampling operation.
        
        Args:
            mu: Mean of latent distribution
            logvar: Log-variance of latent distribution
        
        Returns:
            Sampled latent vector z
        """
        # Compute standard deviation from log-variance
        # std = exp(0.5 * logvar) = sqrt(exp(logvar)) = sqrt(variance)
        std = torch.exp(0.5 * logvar)
        
        # Sample epsilon from standard normal distribution N(0, 1)
        # epsilon has the same shape as std
        epsilon = torch.randn_like(std)
        
        # Compute z = mu + epsilon * std
        # This samples from N(mu, std^2)
        z = mu + epsilon * std
        
        # Return sampled latent vector
        return z
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to reconstructed input.
        
        Args:
            z: Latent vector of shape (batch_size, latent_dim)
        
        Returns:
            Reconstructed input of shape (batch_size, input_dim)
        """
        # Pass through first decoder layer with ReLU
        h = F.relu(self.decoder_fc1(z))
        
        # Pass through second decoder layer with ReLU
        h = F.relu(self.decoder_fc2(h))
        
        # Pass through output layer with sigmoid activation
        # Sigmoid squashes output to [0, 1] range, suitable for normalized sensory data
        reconstruction = torch.sigmoid(self.decoder_fc3(h))
        
        # Return reconstructed input
        return reconstruction
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the entire VAE.
        
        Args:
            x: Input tensor
        
        Returns:
            Tuple of (reconstruction, mu, logvar)
        """
        # Encode input to latent distribution parameters
        mu, logvar = self.encode(x)
        
        # Sample latent vector using reparameterization trick
        z = self.reparameterize(mu, logvar)
        
        # Decode latent vector to reconstruction
        reconstruction = self.decode(z)
        
        # Return reconstruction and latent distribution parameters
        return reconstruction, mu, logvar


def vae_loss_function(reconstruction: torch.Tensor, original: torch.Tensor,
                     mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Compute VAE loss (reconstruction loss + KL divergence).
    
    The VAE loss has two components:
    1. Reconstruction loss: How well can we reconstruct the input?
    2. KL divergence: How close is the latent distribution to standard normal N(0,1)?
    
    Args:
        reconstruction: Reconstructed input from decoder
        original: Original input
        mu: Mean of latent distribution
        logvar: Log-variance of latent distribution
    
    Returns:
        Total loss (scalar)
    """
    # 1. Reconstruction loss: Binary Cross Entropy (BCE)
    # BCE measures the difference between original and reconstruction
    # reduction='sum' sums over all dimensions
    reconstruction_loss = F.binary_cross_entropy(reconstruction, original, reduction='sum')
    
    # 2. KL Divergence: Distance between q(z|x) and p(z) = N(0, 1)
    # The formula is: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    # Derivation comes from the KL divergence between two Gaussians
    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Total loss is reconstruction loss + KL divergence
    total_loss = reconstruction_loss + kl_divergence
    
    return total_loss


class SpikeEncoder:
    """
    Converts continuous sensory signals to spike trains.
    
    Spike encoding is used in neuromorphic systems to represent information
    as discrete events (spikes) over time, similar to biological neurons.
    
    This implements rate coding: higher signal intensity -> higher spike rate
    """
    
    def __init__(self, threshold: float = 0.5, max_spike_rate: float = 100.0,
                 time_step: float = 0.001):
        """
        Initialize the spike encoder.
        
        Args:
            threshold: Minimum signal value to generate spikes
            max_spike_rate: Maximum spikes per second
            time_step: Time resolution in seconds (e.g., 0.001 = 1ms)
        """
        self.threshold = threshold  # Minimum signal value for spiking
        self.max_spike_rate = max_spike_rate  # Maximum frequency of spikes
        self.time_step = time_step  # Time resolution
    
    def rate_encode(self, signal: np.ndarray, duration: float) -> np.ndarray:
        """
        Encode a continuous signal as a spike train using rate coding.
        
        In rate coding, the spike frequency is proportional to signal intensity.
        
        Args:
            signal: Continuous signal values, shape (n_sensors,)
            duration: Duration of spike train in seconds
        
        Returns:
            Spike train of shape (n_sensors, n_timesteps)
            where 1 indicates a spike and 0 indicates no spike
        """
        # Calculate number of time steps
        n_timesteps = int(duration / self.time_step)
        
        # Initialize spike train (all zeros)
        spike_train = np.zeros((len(signal), n_timesteps))
        
        # For each sensor
        for i in range(len(signal)):
            # Get signal intensity for this sensor
            intensity = signal[i]
            
            # If signal is below threshold, no spikes
            if intensity < self.threshold:
                continue
            
            # Calculate spike rate based on intensity
            # Normalize intensity to [0, 1] range, then scale to max spike rate
            spike_rate = min(intensity, 1.0) * self.max_spike_rate
            
            # Calculate inter-spike interval (time between spikes)
            if spike_rate > 0:
                inter_spike_interval = 1.0 / spike_rate  # seconds between spikes
                
                # Generate spikes at regular intervals
                time = 0.0
                while time < duration:
                    # Calculate time step index
                    time_idx = int(time / self.time_step)
                    
                    # Place a spike if within bounds
                    if time_idx < n_timesteps:
                        spike_train[i, time_idx] = 1
                    
                    # Move to next spike time
                    time += inter_spike_interval
        
        return spike_train
    
    def temporal_encode(self, signal: np.ndarray, duration: float) -> np.ndarray:
        """
        Encode a signal using temporal coding (time-to-first-spike).
        
        In temporal coding, signal intensity is encoded in spike timing:
        higher intensity -> earlier spike
        
        Args:
            signal: Continuous signal values
            duration: Duration in seconds
        
        Returns:
            Spike train where spike timing encodes intensity
        """
        # Calculate number of time steps
        n_timesteps = int(duration / self.time_step)
        
        # Initialize spike train
        spike_train = np.zeros((len(signal), n_timesteps))
        
        # For each sensor
        for i in range(len(signal)):
            intensity = signal[i]
            
            # If below threshold, no spike
            if intensity < self.threshold:
                continue
            
            # Calculate spike timing: higher intensity -> earlier spike
            # Map intensity [0, 1] to latency [duration, 0]
            normalized_intensity = min(max(intensity, 0.0), 1.0)  # Clamp to [0, 1]
            latency = duration * (1.0 - normalized_intensity)  # Invert: high intensity = low latency
            
            # Convert latency to time step index
            spike_idx = int(latency / self.time_step)
            
            # Place spike if within bounds
            if spike_idx < n_timesteps:
                spike_train[i, spike_idx] = 1
        
        return spike_train


class SensoryEncoder:
    """
    Complete sensory feedback encoding system.
    
    This class combines:
    - VAE for compression
    - Spike encoding for neural interface
    - Encoding for multiple sensory modalities (pressure, texture, temperature)
    """
    
    def __init__(self, input_dim: int = 100, latent_dim: int = 10):
        """
        Initialize the sensory encoder.
        
        Args:
            input_dim: Dimension of sensory input (e.g., number of sensors)
            latent_dim: Dimension of compressed representation
        """
        # Create VAE for compression
        self.vae = VariationalAutoencoder(input_dim, latent_dim)
        
        # Create spike encoder for neural interface
        self.spike_encoder = SpikeEncoder(threshold=0.3, max_spike_rate=100.0)
        
        # Create optimizer for training VAE
        self.optimizer = optim.Adam(self.vae.parameters(), lr=0.001)
        
        # Track training history
        self.training_losses = []
    
    def train_vae(self, data: np.ndarray, epochs: int = 10, batch_size: int = 32) -> List[float]:
        """
        Train the VAE on sensory data.
        
        Args:
            data: Training data of shape (n_samples, input_dim)
            epochs: Number of training epochs
            batch_size: Batch size for training
        
        Returns:
            List of losses for each epoch
        """
        # Convert data to PyTorch tensor
        data_tensor = torch.FloatTensor(data)
        
        # Store epoch losses
        epoch_losses = []
        
        # Training loop
        for epoch in range(epochs):
            # Shuffle data for each epoch
            perm = torch.randperm(len(data_tensor))
            data_shuffled = data_tensor[perm]
            
            # Initialize epoch loss
            epoch_loss = 0.0
            n_batches = 0
            
            # Process data in batches
            for i in range(0, len(data_shuffled), batch_size):
                # Get batch
                batch = data_shuffled[i:i+batch_size]
                
                # Skip if batch is too small
                if len(batch) < 2:
                    continue
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass through VAE
                reconstruction, mu, logvar = self.vae(batch)
                
                # Compute loss
                loss = vae_loss_function(reconstruction, batch, mu, logvar)
                
                # Backward pass
                loss.backward()
                
                # Update parameters
                self.optimizer.step()
                
                # Accumulate loss
                epoch_loss += loss.item()
                n_batches += 1
            
            # Calculate average loss for this epoch
            avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
            epoch_losses.append(avg_loss)
            self.training_losses.append(avg_loss)
        
        return epoch_losses
    
    def encode_pressure(self, pressure_map: np.ndarray) -> Dict:
        """
        Encode a pressure map (e.g., from pressure sensors on a prosthetic hand).
        
        Args:
            pressure_map: Array of pressure values from sensors
        
        Returns:
            Dictionary containing different encodings
        """
        # Normalize pressure map to [0, 1] if needed
        if np.max(pressure_map) > 1.0:
            pressure_normalized = pressure_map / np.max(pressure_map)
        else:
            pressure_normalized = pressure_map
        
        # 1. Compress using VAE
        pressure_tensor = torch.FloatTensor(pressure_normalized).unsqueeze(0)  # Add batch dim
        self.vae.eval()  # Set to evaluation mode
        with torch.no_grad():
            reconstruction, mu, logvar = self.vae(pressure_tensor)
            latent = mu  # Use mean as the encoding (no sampling for inference)
        
        # 2. Generate spike train
        spike_train = self.spike_encoder.rate_encode(pressure_normalized, duration=0.1)
        
        # Return all encodings
        return {
            'original': pressure_normalized,
            'compressed': latent.numpy()[0],  # Remove batch dimension
            'reconstruction': reconstruction.numpy()[0],
            'spike_train': spike_train,
            'compression_ratio': len(pressure_map) / len(latent.numpy()[0])
        }
    
    def encode_texture(self, texture_signal: np.ndarray) -> Dict:
        """
        Encode texture information (e.g., roughness, patterns).
        
        Texture might be represented as vibration patterns or spatial features.
        
        Args:
            texture_signal: Texture representation
        
        Returns:
            Encoded texture information
        """
        # Similar to pressure encoding
        # Normalize
        if np.max(texture_signal) > 1.0:
            texture_normalized = texture_signal / np.max(texture_signal)
        else:
            texture_normalized = texture_signal
        
        # Use temporal encoding for texture (captures fine temporal details)
        spike_train = self.spike_encoder.temporal_encode(texture_normalized, duration=0.1)
        
        # Compress using VAE
        texture_tensor = torch.FloatTensor(texture_normalized).unsqueeze(0)
        self.vae.eval()
        with torch.no_grad():
            reconstruction, mu, logvar = self.vae(texture_tensor)
            latent = mu
        
        return {
            'original': texture_normalized,
            'compressed': latent.numpy()[0],
            'spike_train': spike_train,
            'encoding_type': 'temporal'
        }
    
    def encode_temperature(self, temperature_values: np.ndarray) -> Dict:
        """
        Encode temperature information.
        
        Temperature typically changes slowly, so we use a simplified encoding.
        
        Args:
            temperature_values: Temperature values from sensors
        
        Returns:
            Encoded temperature information
        """
        # Normalize temperature to [0, 1]
        # Assume temperature is in a reasonable range, e.g., [20, 45] Celsius
        temp_min, temp_max = 20.0, 45.0
        temp_normalized = (temperature_values - temp_min) / (temp_max - temp_min)
        temp_normalized = np.clip(temp_normalized, 0, 1)  # Clamp to [0, 1]
        
        # Encode using rate coding (simple and effective for slowly changing signals)
        spike_train = self.spike_encoder.rate_encode(temp_normalized, duration=0.2)
        
        return {
            'original': temperature_values,
            'normalized': temp_normalized,
            'spike_train': spike_train,
            'encoding_type': 'rate'
        }


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Sensory Feedback Encoding Engine Demo")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 1. Create sensory encoder
    print("\n1. Creating sensory encoder...")
    encoder = SensoryEncoder(input_dim=100, latent_dim=10)
    print(f"   Encoder created with VAE (100 -> 10 compression)")
    
    # 2. Generate simulated sensory data
    print("\n2. Generating simulated sensory data...")
    # Simulate 200 samples of 100-dimensional sensory data
    training_data = np.random.rand(200, 100)
    print(f"   Generated {training_data.shape[0]} training samples")
    
    # 3. Train VAE
    print("\n3. Training VAE for compression...")
    losses = encoder.train_vae(training_data, epochs=20, batch_size=32)
    print(f"   Training complete. Final loss: {losses[-1]:.2f}")
    
    # 4. Encode pressure signal
    print("\n4. Encoding pressure map...")
    pressure_map = np.random.rand(100)  # 100 pressure sensors
    pressure_encoding = encoder.encode_pressure(pressure_map)
    print(f"   Compression ratio: {pressure_encoding['compression_ratio']:.1f}x")
    print(f"   Spike train shape: {pressure_encoding['spike_train'].shape}")
    print(f"   Total spikes: {np.sum(pressure_encoding['spike_train'])}")
    
    # 5. Encode texture signal
    print("\n5. Encoding texture signal...")
    texture_signal = np.random.rand(100)
    texture_encoding = encoder.encode_texture(texture_signal)
    print(f"   Encoding type: {texture_encoding['encoding_type']}")
    print(f"   Spike train shape: {texture_encoding['spike_train'].shape}")
    
    # 6. Encode temperature
    print("\n6. Encoding temperature...")
    temperature_values = np.array([25.0, 30.0, 35.0])  # 3 temperature sensors
    # Pad to match encoder input dimension
    temp_padded = np.pad(temperature_values, (0, 100 - len(temperature_values)), 'constant')
    temp_encoding = encoder.encode_temperature(temp_padded[:100])
    print(f"   Original temperatures: {temperature_values}")
    print(f"   Encoding type: {temp_encoding['encoding_type']}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
