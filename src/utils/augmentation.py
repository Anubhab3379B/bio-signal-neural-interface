"""
Data Augmentation for Bio-Signals

This module provides augmentation techniques to expand training datasets and improve
model robustness. Critical for learning from limited data.

UPGRADE BENEFITS:
- Train better models with less data
- Make models robust to noise and variations
- Prevent overfitting
- Simulate real-world variations
"""

import numpy as np  # Numerical operations
import torch  # PyTorch tensors
from scipy import signal  # Signal processing
from typing import Optional, Tuple, List  # Type hints


class SignalAugmenter:
    """
    Collection of augmentation techniques for bio-signals.
    
    WHY AUGMENTATION MATTERS:
    - Collecting real bio-signal data is expensive and time-consuming
    - Models can overfit to limited training data
    - Real-world signals vary due to sensor placement, user state, environment
    - Augmentation creates realistic variations to train robust models
    """
    
    def __init__(self, sampling_rate: float = 1000.0):
        """
        Initialize augmenter with sampling rate.
        
        Args:
            sampling_rate: Signal sampling rate in Hz
        """
        self.sampling_rate = sampling_rate
    
    def add_noise(self, signal_data: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
        """
        Add Gaussian noise to signal.
        
        SIMULATES: Sensor noise, environmental interference
        
        Args:
            signal_data: Input signal
            noise_level: Standard deviation of noise (relative to signal)
        
        Returns:
            Noisy signal
        
        Line-by-line explanation:
        """
        # Calculate signal standard deviation for scaling
        signal_std = np.std(signal_data)
        
        # Generate Gaussian noise with appropriate scale
        # noise_level controls strength relative to signal
        noise = np.random.normal(0, noise_level * signal_std, size=signal_data.shape)
        
        # Add noise to signal
        augmented = signal_data + noise
        
        return augmented
    
    def scale_amplitude(self, signal_data: np.ndarray, 
                       scale_range: Tuple[float, float] = (0.8, 1.2)) -> np.ndarray:
        """
        Randomly scale signal amplitude.
        
        SIMULATES: Different signal strengths due to:
        - Sensor contact quality
        - Individual differences
        - Muscle fatigue
        
        Args:
            signal_data: Input signal
            scale_range: (min_scale, max_scale) e.g., (0.8, 1.2) = ±20%
        
        Returns:
            Scaled signal
        """
        # Pick random scale factor within range
        scale_factor = np.random.uniform(scale_range[0], scale_range[1])
        
        # Scale the signal
        augmented = signal_data * scale_factor
        
        return augmented
    
    def time_shift(self, signal_data: np.ndarray, 
                   max_shift: int = 100) -> np.ndarray:
        """
        Randomly shift signal in time.
        
        SIMULATES: Temporal variations in event timing
        
        Args:
            signal_data: Input signal
            max_shift: Maximum shift in samples
        
        Returns:
            Time-shifted signal
        """
        # Pick random shift amount
        shift_amount = np.random.randint(-max_shift, max_shift)
        
        # Use numpy roll to shift circularly
        # This wraps the signal around (end connects to start)
        augmented = np.roll(signal_data, shift_amount)
        
        return augmented
    
    def time_warp(self, signal_data: np.ndarray, 
                  warp_strength: float = 0.1) -> np.ndarray:
        """
        Apply smooth time warping to signal.
        
        SIMULATES: Variations in movement speed or event duration
        
        Args:
            signal_data: Input signal
            warp_strength: Maximum time stretching/compression factor
        
        Returns:
            Time-warped signal
        """
        # Create original time axis
        original_length = len(signal_data)
        original_time = np.arange(original_length)
        
        # Create smooth warping function using cumulative sum of random walk
        # This creates smooth speed variations
        warp_steps = np.random.randn(original_length // 10)
        warp_steps = np.repeat(warp_steps, 10)[:original_length]
        warp_steps = warp_steps * warp_strength
        
        # Convert to cumulative warping
        warp_function = np.cumsum(warp_steps)
        warp_function = warp_function - warp_function[0]  # Start at 0
        
        # Create new time axis
        warped_time = original_time + warp_function
        
        # Interpolate signal at new time points
        augmented = np.interp(original_time, warped_time, signal_data)
        
        return augmented
    
    def add_baseline_wander(self, signal_data: np.ndarray, 
                           wander_frequency: float = 0.5,
                           wander_amplitude: float = 0.1) -> np.ndarray:
        """
        Add low-frequency baseline drift.
        
        SIMULATES: Sensor drift, movement artifacts, respiration
        
        Args:
            signal_data: Input signal
            wander_frequency: Frequency of drift in Hz
            wander_amplitude: Amplitude relative to signal
        
        Returns:
            Signal with baseline wander
        """
        # Create time axis
        t = np.arange(len(signal_data)) / self.sampling_rate
        
        # Generate random baseline wander
        # Use combination of sine waves at different frequencies
        baseline = 0
        for freq_mult in [0.5, 1.0, 1.5]:  # Multiple frequency components
            phase = np.random.uniform(0, 2*np.pi)  # Random phase
            baseline += np.sin(2 * np.pi * wander_frequency * freq_mult * t + phase)
        
        # Scale by signal amplitude
        signal_amplitude = np.std(signal_data)
        baseline = baseline * wander_amplitude * signal_amplitude
        
        # Add to signal
        augmented = signal_data + baseline
        
        return augmented
    
    def add_powerline_noise(self, signal_data: np.ndarray, 
                           frequency: float = 50.0,
                           amplitude: float = 0.05) -> np.ndarray:
        """
        Add powerline interference (50 or 60 Hz).
        
        SIMULATES: Electrical interference from power lines
        
        Args:
            signal_data: Input signal
            frequency: Powerline frequency (50 Hz EU, 60 Hz US)
            amplitude: Amplitude relative to signal
        
        Returns:
            Signal with powerline noise
        """
        # Create time axis
        t = np.arange(len(signal_data)) / self.sampling_rate
        
        # Generate powerline interference
        # Include harmonics (multiples of base frequency)
        powerline = 0
        for harmonic in [1, 2, 3]:  # 50/60 Hz and harmonics
            powerline += np.sin(2 * np.pi * frequency * harmonic * t)
        
        # Scale by signal amplitude
        signal_amplitude = np.std(signal_data)
        powerline = powerline * amplitude * signal_amplitude
        
        # Add to signal
        augmented = signal_data + powerline
        
        return augmented
    
    def spike_artifacts(self, signal_data: np.ndarray, 
                       n_spikes: int = 3,
                       spike_amplitude: float = 3.0) -> np.ndarray:
        """
        Add random spike artifacts.
        
        SIMULATES: Movement artifacts, electrical spikes, sensor glitches
        
        Args:
            signal_data: Input signal
            n_spikes: Number of spikes to add
            spike_amplitude: Spike amplitude in standard deviations
        
        Returns:
            Signal with spike artifacts
        """
        # Copy signal to modify
        augmented = signal_data.copy()
        
        # Signal statistics for scaling
        signal_std = np.std(signal_data)
        
        # Add random spikes
        for _ in range(n_spikes):
            # Random location
            spike_location = np.random.randint(0, len(signal_data))
            
            # Random spike width (5-20 samples)
            spike_width = np.random.randint(5, 20)
            
            # Random polarity (positive or negative)
            spike_polarity = np.random.choice([-1, 1])
            
            # Create spike with Gaussian shape
            spike_center = spike_width // 2
            x = np.arange(spike_width) - spike_center
            spike = spike_polarity * spike_amplitude * signal_std * np.exp(-x**2 / (spike_width/3)**2)
            
            # Add spike to signal (clip to valid range)
            start_idx = max(0, spike_location - spike_center)
            end_idx = min(len(augmented), spike_location + spike_center)
            spike_start = spike_center - (spike_location - start_idx)
            spike_end = spike_start + (end_idx - start_idx)
            
            augmented[start_idx:end_idx] += spike[spike_start:spike_end]
        
        return augmented
    
    def mixup(self, signal1: np.ndarray, signal2: np.ndarray, 
             alpha: float = 0.5) -> np.ndarray:
        """
        Mix two signals together (MixUp augmentation).
        
        CREATES: Interpolated examples between two signals
        BENEFITS: Improves model generalization and smoothness
        
        Args:
            signal1: First signal
            signal2: Second signal (must be same length)
            alpha: Mixing parameter (0=signal1, 1=signal2)
        
        Returns:
            Mixed signal
        """
        # Ensure signals are same length
        min_length = min(len(signal1), len(signal2))
        signal1 = signal1[:min_length]
        signal2 = signal2[:min_length]
        
        # Linear interpolation between signals
        mixed = alpha * signal1 + (1 - alpha) * signal2
        
        return mixed
    
    def random_augment(self, signal_data: np.ndarray, 
                      augmentation_prob: float = 0.5) -> np.ndarray:
        """
        Apply random combination of augmentations.
        
        This is the main augmentation function to use during training.
        Each augmentation is applied with some probability.
        
        Args:
            signal_data: Input signal
            augmentation_prob: Probability of applying each augmentation
        
        Returns:
            Augmented signal
        """
        augmented = signal_data.copy()
        
        # Randomly apply each augmentation
        if np.random.random() < augmentation_prob:
            augmented = self.add_noise(augmented, noise_level=np.random.uniform(0.05, 0.15))
        
        if np.random.random() < augmentation_prob:
            augmented = self.scale_amplitude(augmented, scale_range=(0.8, 1.2))
        
        if np.random.random() < augmentation_prob:
            augmented = self.time_shift(augmented, max_shift=int(0.1 * len(signal_data)))
        
        if np.random.random() < augmentation_prob:
            augmented = self.add_baseline_wander(augmented, wander_amplitude=0.1)
        
        if np.random.random() < augmentation_prob * 0.5:  # Less frequent
            augmented = self.add_powerline_noise(augmented, amplitude=0.05)
        
        if np.random.random() < augmentation_prob * 0.3:  # Even less frequent
            augmented = self.spike_artifacts(augmented, n_spikes=np.random.randint(1, 4))
        
        return augmented


def create_augmented_dataset(signals: np.ndarray, 
                            labels: np.ndarray,
                            augmentation_factor: int = 5,
                            sampling_rate: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create augmented dataset from original signals.
    
    MULTIPLIES dataset size by augmentation_factor.
    
    Args:
        signals: Original signals (n_samples, signal_length)
        labels: Labels for signals
        augmentation_factor: How many augmented versions per original
        sampling_rate: Signal sampling rate
    
    Returns:
        augmented_signals: Expanded signal dataset
        augmented_labels: Corresponding labels
    
    Line-by-line explanation:
    """
    # Create augmenter
    augmenter = SignalAugmenter(sampling_rate=sampling_rate)
    
    # Lists to store augmented data
    augmented_signals_list = []
    augmented_labels_list = []
    
    # Keep original data
    augmented_signals_list.append(signals)
    augmented_labels_list.append(labels)
    
    # Create augmented versions
    print(f"Creating {augmentation_factor}x augmented dataset...")
    for aug_idx in range(augmentation_factor - 1):  # -1 because we keep originals
        print(f"  Augmentation round {aug_idx + 1}/{augmentation_factor - 1}")
        
        # Augment each signal
        augmented_batch = []
        for signal in signals:
            aug_signal = augmenter.random_augment(signal, augmentation_prob=0.6)
            augmented_batch.append(aug_signal)
        
        # Store augmented batch
        augmented_signals_list.append(np.array(augmented_batch))
        augmented_labels_list.append(labels.copy())
    
    # Concatenate all together
    augmented_signals = np.concatenate(augmented_signals_list, axis=0)
    augmented_labels = np.concatenate(augmented_labels_list, axis=0)
    
    print(f"Original dataset: {len(signals)} samples")
    print(f"Augmented dataset: {len(augmented_signals)} samples")
    print(f"Expansion factor: {len(augmented_signals) / len(signals):.1f}x")
    
    return augmented_signals, augmented_labels


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Data Augmentation Demo")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(42)
    
    print("\n1. Creating test signal...")
    # Create synthetic EMG-like signal
    t = np.linspace(0, 2, 2000)
    signal_clean = (np.sin(2 * np.pi * 10 * t) + 
                   0.5 * np.sin(2 * np.pi * 25 * t) +
                   0.3 * np.random.randn(len(t)))
    
    print(f"Signal length: {len(signal_clean)} samples")
    print(f"Signal mean: {np.mean(signal_clean):.4f}")
    print(f"Signal std: {np.std(signal_clean):.4f}")
    
    print("\n2. Testing individual augmentations...")
    augmenter = SignalAugmenter(sampling_rate=1000.0)
    
    # Test each augmentation
    print("  - Adding noise...")
    noisy = augmenter.add_noise(signal_clean, noise_level=0.15)
    
    print("  - Scaling amplitude...")
    scaled = augmenter.scale_amplitude(signal_clean, scale_range=(0.7, 1.3))
    
    print("  - Time shifting...")
    shifted = augmenter.time_shift(signal_clean, max_shift=100)
    
    print("  - Time warping...")
    warped = augmenter.time_warp(signal_clean, warp_strength=0.2)
    
    print("  - Adding baseline wander...")
    wandered = augmenter.add_baseline_wander(signal_clean, wander_amplitude=0.2)
    
    print("  - Adding powerline noise...")
    powerline = augmenter.add_powerline_noise(signal_clean, amplitude=0.1)
    
    print("  - Adding spike artifacts...")
    spiked = augmenter.spike_artifacts(signal_clean, n_spikes=5)
    
    print("\n3. Testing random augmentation...")
    augmented = augmenter.random_augment(signal_clean, augmentation_prob=0.7)
    
    print(f"Augmented signal mean: {np.mean(augmented):.4f}")
    print(f"Augmented signal std: {np.std(augmented):.4f}")
    
    print("\n4. Creating augmented dataset...")
    # Create small dataset
    n_samples = 50
    signals = np.random.randn(n_samples, 1000)
    labels = np.random.randint(0, 3, n_samples)
    
    # Augment it
    aug_signals, aug_labels = create_augmented_dataset(
        signals, labels, augmentation_factor=5, sampling_rate=1000.0
    )
    
    print(f"\nDataset expanded from {n_samples} to {len(aug_signals)} samples")
    print(f"Label distribution preserved: {np.bincount(labels)} -> {np.bincount(aug_labels)}")
    
    print("\n" + "=" * 60)
    print("Key Takeaways:")
    print("- Augmentation creates realistic signal variations")
    print("- Expands dataset without collecting more data")
    print("- Makes models robust to noise and artifacts")
    print("- Critical for learning from limited data")
    print("=" * 60)
