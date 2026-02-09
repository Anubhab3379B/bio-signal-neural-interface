"""
Utility Functions for Bio-Signal Interface System

This module provides helper functions used across the project.
"""

# Import necessary libraries
import numpy as np  # For numerical operations
import matplotlib.pyplot as plt  # For plotting
from typing import List, Dict, Tuple, Optional  # Type hints
import json  # For saving/loading configuration


def plot_signal(signal: np.ndarray, sampling_rate: float = 1000.0,
                title: str = "Signal", xlabel: str = "Time (s)",
                ylabel: str = "Amplitude"):
    """
    Plot a time-series signal.
    
    This function creates a simple plot of a signal over time.
    
    Args:
        signal: 1D array of signal values
        sampling_rate: Samples per second (Hz)
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
    """
    # Create time axis
    # Number of samples divided by sampling rate gives time in seconds
    t = np.arange(len(signal)) / sampling_rate
    
    # Create figure
    plt.figure(figsize=(12, 4))
    
    # Plot signal
    plt.plot(t, signal, linewidth=1)
    
    # Add labels and title
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    
    # Add grid for easier reading
    plt.grid(True, alpha=0.3)
    
    # Tight layout to prevent label cutoff
    plt.tight_layout()
    
    # Show plot
    plt.show()


def plot_multiple_signals(signals: List[np.ndarray], labels: List[str],
                         sampling_rate: float = 1000.0,
                         title: str = "Multiple Signals"):
    """
    Plot multiple signals on the same axes for comparison.
    
    Args:
        signals: List of 1D signal arrays
        labels: List of labels for each signal
        sampling_rate: Samples per second
        title: Plot title
    """
    # Create figure
    plt.figure(figsize=(12, 6))
    
    # Plot each signal
    for signal, label in zip(signals, labels):
        # Create time axis for this signal (they might have different lengths)
        t = np.arange(len(signal)) / sampling_rate
        
        # Plot with label
        plt.plot(t, signal, label=label, linewidth=1)
    
    # Add labels and title
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(title)
    
    # Add legend to identify signals
    plt.legend()
    
    # Add grid
    plt.grid(True, alpha=0.3)
    
    # Tight layout
    plt.tight_layout()
    
    # Show plot
    plt.show()


def plot_spectrogram(signal: np.ndarray, sampling_rate: float = 1000.0,
                     title: str = "Spectrogram"):
    """
    Plot a spectrogram showing frequency content over time.
    
    A spectrogram visualizes how the frequency content of a signal
    changes over time. Useful for analyzing bio-signals.
    
    Args:
        signal: 1D signal array
        sampling_rate: Samples per second
        title: Plot title
    """
    # Create figure
    plt.figure(figsize=(12, 6))
    
    # Compute and plot spectrogram
    # plt.specgram uses Short-Time Fourier Transform (STFT)
    # It breaks the signal into short segments and computes FFT for each
    plt.specgram(signal, Fs=sampling_rate, cmap='viridis')
    
    # Add colorbar to show intensity scale
    plt.colorbar(label='Intensity (dB)')
    
    # Add labels and title
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(title)
    
    # Tight layout
    plt.tight_layout()
    
    # Show plot
    plt.show()


def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """
    Calculate Signal-to-Noise Ratio (SNR).
    
    SNR measures the ratio of signal power to noise power.
    Higher SNR = cleaner signal.
    
    Args:
        signal: Clean signal (without noise)
        noise: Noise component
    
    Returns:
        SNR in decibels (dB)
    """
    # Calculate signal power (mean of squared values)
    signal_power = np.mean(signal ** 2)
    
    # Calculate noise power
    noise_power = np.mean(noise ** 2)
    
    # Avoid division by zero
    if noise_power == 0:
        return float('inf')  # Infinite SNR (no noise)
    
    # Calculate SNR in dB: 10 * log10(signal_power / noise_power)
    snr_db = 10 * np.log10(signal_power / noise_power)
    
    return snr_db


def normalize_array(arr: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize an array to a standard scale.
    
    Args:
        arr: Input array
        method: Normalization method ('minmax' or 'zscore')
    
    Returns:
        Normalized array
    """
    if method == 'minmax':
        # Min-max normalization: scale to [0, 1]
        min_val = np.min(arr)
        max_val = np.max(arr)
        
        # Avoid division by zero
        if max_val == min_val:
            return np.zeros_like(arr)
        
        normalized = (arr - min_val) / (max_val - min_val)
    
    elif method == 'zscore':
        # Z-score normalization: mean=0, std=1
        mean = np.mean(arr)
        std = np.std(arr)
        
        # Avoid division by zero
        if std == 0:
            return arr - mean
        
        normalized = (arr - mean) / std
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized


def save_config(config: Dict, filepath: str):
    """
    Save configuration dictionary to JSON file.
    
    Args:
        config: Configuration dictionary
        filepath: Path to save the file
    """
    # Convert numpy types to Python types (JSON compatible)
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    # Convert all values in config
    config_converted = {k: convert_types(v) for k, v in config.items()}
    
    # Save to JSON file
    with open(filepath, 'w') as f:
        json.dump(config_converted, f, indent=2)
    
    print(f"Configuration saved to {filepath}")


def load_config(filepath: str) -> Dict:
    """
    Load configuration from JSON file.
    
    Args:
        filepath: Path to the configuration file
    
    Returns:
        Configuration dictionary
    """
    # Load from JSON file
    with open(filepath, 'r') as f:
        config = json.load(f)
    
    print(f"Configuration loaded from {filepath}")
    
    return config


def generate_dataset(n_samples: int = 100, signal_length: int = 1000,
                     n_features: int = 15, n_classes: int = 5,
                     save_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic dataset for testing.
    
    This creates simulated bio-signal data with class labels.
    
    Args:
        n_samples: Number of samples to generate
        signal_length: Length of each signal
        n_features: Number of features/channels
        n_classes: Number of classes
        save_path: Optional path to save the dataset
    
    Returns:
        Tuple of (data, labels)
            data: shape (n_samples, signal_length, n_features)
            labels: shape (n_samples,)
    """
    # Initialize arrays
    data = np.zeros((n_samples, signal_length, n_features))
    labels = np.zeros(n_samples, dtype=int)
    
    # Generate data for each sample
    for i in range(n_samples):
        # Randomly assign a class
        class_label = np.random.randint(0, n_classes)
        labels[i] = class_label
        
        # Generate signal with class-specific characteristics
        # Each class has different frequency components
        base_freq = 5.0 + class_label * 3.0
        t = np.linspace(0, 1, signal_length)
        
        for j in range(n_features):
            # Create sinusoidal pattern
            freq = base_freq + j * 0.5
            amplitude = 0.5 + class_label * 0.1
            
            # Generate signal
            signal = amplitude * np.sin(2 * np.pi * freq * t)
            
            # Add random noise
            noise = 0.1 * np.random.randn(signal_length)
            
            # Store signal
            data[i, :, j] = signal + noise
    
    # Save if path provided
    if save_path is not None:
        np.savez(save_path, data=data, labels=labels)
        print(f"Dataset saved to {save_path}")
    
    return data, labels


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Evaluate prediction quality with various metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Dictionary of metrics
    """
    # Calculate accuracy
    accuracy = np.mean(y_true == y_pred)
    
    # Calculate per-class accuracy
    unique_classes = np.unique(y_true)
    per_class_acc = {}
    
    for cls in unique_classes:
        # Get indices where true label is this class
        cls_indices = (y_true == cls)
        
        # Calculate accuracy for this class
        if np.sum(cls_indices) > 0:
            cls_accuracy = np.mean(y_pred[cls_indices] == cls)
            per_class_acc[int(cls)] = cls_accuracy
    
    return {
        'accuracy': accuracy,
        'per_class_accuracy': per_class_acc,
        'total_samples': len(y_true),
        'num_classes': len(unique_classes)
    }


# If run directly, demonstrate utility functions
if __name__ == "__main__":
    print("=" * 60)
    print("Utility Functions Demo")
    print("=" * 60)
    
    # 1. Generate test signal
    print("\n1. Generating test signal...")
    t = np.linspace(0, 1, 1000)
    signal = np.sin(2 * np.pi * 10 * t) + 0.2 * np.random.randn(1000)
    print(f"   Signal generated: {len(signal)} samples")
    
    # 2. Calculate SNR
    print("\n2. Calculating SNR...")
    clean_signal = np.sin(2 * np.pi * 10 * t)
    noise = signal - clean_signal
    snr = calculate_snr(clean_signal, noise)
    print(f"   SNR: {snr:.2f} dB")
    
    # 3. Normalize signal
    print("\n3. Normalizing signal...")
    normalized = normalize_array(signal, method='zscore')
    print(f"   Normalized mean: {np.mean(normalized):.4f}")
    print(f"   Normalized std: {np.std(normalized):.4f}")
    
    # 4. Generate dataset
    print("\n4. Generating synthetic dataset...")
    data, labels = generate_dataset(n_samples=50, signal_length=100,
                                   n_features=10, n_classes=3)
    print(f"   Dataset shape: {data.shape}")
    print(f"   Labels shape: {labels.shape}")
    
    # 5. Evaluate predictions
    print("\n5. Evaluating predictions...")
    y_true = labels[:20]
    y_pred = labels[:20].copy()
    y_pred[:5] = (y_pred[:5] + 1) % 3  # Introduce some errors
    metrics = evaluate_predictions(y_true, y_pred)
    print(f"   Accuracy: {metrics['accuracy']:.2%}")
    
    # 6. Save and load config
    print("\n6. Testing configuration save/load...")
    config = {
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 100
    }
    save_config(config, 'test_config.json')
    loaded_config = load_config('test_config.json')
    print(f"   Loaded config: {loaded_config}")
    
    print("\n" + "=" * 60)
    print("Utility demo complete!")
    print("=" * 60)
