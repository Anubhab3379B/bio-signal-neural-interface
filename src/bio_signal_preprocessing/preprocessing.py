"""
Bio-Signal Preprocessing Module

This module handles the representation and preprocessing of biological signals.
It provides functions for:
- Loading and representing time-series bio-signals
- Noise reduction using various filtering techniques
- Signal normalization
- Feature extraction from preprocessed signals

All signals are simulated for research and educational purposes.
"""

# Import necessary libraries
import numpy as np  # For numerical operations and array manipulations
from scipy import signal  # For signal processing functions like filtering
from scipy.fft import fft, fftfreq  # For frequency domain analysis
import pywt  # PyWavelets library for wavelet transforms
from typing import Tuple, List, Dict, Optional  # For type hints to make code more readable


class BioSignal:
    """
    Represents a biological signal with metadata.
    
    This class encapsulates a time-series biological signal (like EEG, EMG, ECG)
    along with important metadata like sampling rate and signal type.
    
    Attributes:
        data: The actual signal values as a NumPy array
        sampling_rate: Number of samples per second (Hz)
        signal_type: Type of bio-signal (e.g., 'EEG', 'EMG', 'ECG')
        timestamps: Time values corresponding to each sample
    """
    
    def __init__(self, data: np.ndarray, sampling_rate: float, signal_type: str = 'generic'):
        """
        Initialize a BioSignal object.
        
        Args:
            data: 1D NumPy array containing the signal values
            sampling_rate: How many samples per second were recorded (in Hz)
            signal_type: What type of biological signal this is
        """
        self.data = data  # Store the signal data
        self.sampling_rate = sampling_rate  # Store the sampling rate
        self.signal_type = signal_type  # Store the type of signal
        
        # Create timestamps based on the number of samples and sampling rate
        # np.arange creates an array from 0 to length of data
        # Dividing by sampling_rate converts sample indices to time in seconds
        self.timestamps = np.arange(len(data)) / sampling_rate
    
    def get_duration(self) -> float:
        """
        Calculate the total duration of the signal in seconds.
        
        Returns:
            Total time duration of the signal
        """
        # Duration is the last timestamp (total samples / sampling rate)
        return len(self.data) / self.sampling_rate
    
    def get_info(self) -> Dict[str, any]:
        """
        Get summary information about this signal.
        
        Returns:
            Dictionary containing signal metadata
        """
        return {
            'type': self.signal_type,  # Type of signal
            'duration': self.get_duration(),  # How long the signal is
            'sampling_rate': self.sampling_rate,  # Samples per second
            'num_samples': len(self.data),  # Total number of data points
            'mean': np.mean(self.data),  # Average signal value
            'std': np.std(self.data)  # Standard deviation (measure of variability)
        }


def generate_simulated_emg(duration: float = 5.0, sampling_rate: float = 1000.0, 
                           noise_level: float = 0.1) -> BioSignal:
    """
    Generate a simulated EMG (Electromyography) signal.
    
    EMG signals measure electrical activity from muscles. This simulation
    creates a signal with muscle activation patterns and realistic noise.
    
    Args:
        duration: How long the signal should be (in seconds)
        sampling_rate: Number of samples per second (Hz)
        noise_level: How much random noise to add (higher = noisier)
    
    Returns:
        BioSignal object containing the simulated EMG data
    """
    # Calculate total number of samples needed
    # duration * sampling_rate gives us the total number of points
    num_samples = int(duration * sampling_rate)
    
    # Create a time array from 0 to duration with the correct number of samples
    t = np.linspace(0, duration, num_samples)
    
    # Simulate muscle activation bursts
    # This creates periodic muscle contractions using sine waves
    # We use multiple frequencies to simulate realistic muscle activity
    emg_signal = (
        0.5 * np.sin(2 * np.pi * 8 * t) +  # 8 Hz component (low frequency activation)
        0.3 * np.sin(2 * np.pi * 15 * t) +  # 15 Hz component (medium frequency)
        0.2 * np.sin(2 * np.pi * 30 * t)    # 30 Hz component (higher frequency)
    )
    
    # Add random noise to simulate real-world interference
    # np.random.randn generates random values from a normal distribution
    noise = noise_level * np.random.randn(num_samples)
    emg_signal += noise
    
    # Add occasional bursts to simulate intentional muscle contractions
    # We create 3 burst events at random times
    for _ in range(3):
        # Choose a random time point for the burst
        burst_start = np.random.randint(0, num_samples - int(sampling_rate))
        # Create a burst that lasts 1 second
        burst_duration = int(sampling_rate)
        # Add a strong signal during the burst period
        emg_signal[burst_start:burst_start + burst_duration] += 2.0 * np.sin(
            2 * np.pi * 20 * t[burst_start:burst_start + burst_duration]
        )
    
    # Return the signal wrapped in a BioSignal object
    return BioSignal(emg_signal, sampling_rate, 'EMG')


def generate_simulated_eeg(duration: float = 5.0, sampling_rate: float = 256.0,
                           noise_level: float = 0.05) -> BioSignal:
    """
    Generate a simulated EEG (Electroencephalography) signal.
    
    EEG signals measure electrical activity from the brain. This simulation
    includes common brain wave patterns (alpha, beta, theta).
    
    Args:
        duration: How long the signal should be (in seconds)
        sampling_rate: Number of samples per second (Hz)
        noise_level: How much random noise to add
    
    Returns:
        BioSignal object containing the simulated EEG data
    """
    # Calculate total number of samples
    num_samples = int(duration * sampling_rate)
    
    # Create time array
    t = np.linspace(0, duration, num_samples)
    
    # Simulate different brain wave frequencies
    # Alpha waves (8-13 Hz): present during relaxed wakefulness
    alpha = 0.5 * np.sin(2 * np.pi * 10 * t)
    
    # Beta waves (13-30 Hz): present during active thinking
    beta = 0.3 * np.sin(2 * np.pi * 20 * t)
    
    # Theta waves (4-8 Hz): present during drowsiness
    theta = 0.2 * np.sin(2 * np.pi * 6 * t)
    
    # Combine all wave types to create realistic EEG signal
    eeg_signal = alpha + beta + theta
    
    # Add realistic noise
    noise = noise_level * np.random.randn(num_samples)
    eeg_signal += noise
    
    # Return the signal wrapped in a BioSignal object
    return BioSignal(eeg_signal, sampling_rate, 'EEG')


def apply_bandpass_filter(bio_signal: BioSignal, lowcut: float, highcut: float,
                          order: int = 4) -> BioSignal:
    """
    Apply a bandpass filter to remove unwanted frequencies.
    
    A bandpass filter keeps frequencies between lowcut and highcut,
    removing everything else. This is useful for removing noise that's
    outside the frequency range we care about.
    
    Args:
        bio_signal: The input BioSignal to filter
        lowcut: Lowest frequency to keep (in Hz)
        highcut: Highest frequency to keep (in Hz)
        order: Filter order (higher = sharper cutoff, but more computation)
    
    Returns:
        New BioSignal with filtered data
    """
    # Calculate the Nyquist frequency (half the sampling rate)
    # This is the maximum frequency we can represent in digital signals
    nyquist = 0.5 * bio_signal.sampling_rate
    
    # Normalize the cutoff frequencies by the Nyquist frequency
    # This is required by the butter filter function
    low = lowcut / nyquist  # Normalized low cutoff
    high = highcut / nyquist  # Normalized high cutoff
    
    # Design a Butterworth bandpass filter
    # 'butter' creates the filter coefficients
    # 'bandpass' means we keep frequencies between low and high
    b, a = signal.butter(order, [low, high], btype='bandpass')
    
    # Apply the filter to the signal data
    # filtfilt applies the filter forwards and backwards to eliminate phase shift
    filtered_data = signal.filtfilt(b, a, bio_signal.data)
    
    # Create and return a new BioSignal with the filtered data
    return BioSignal(filtered_data, bio_signal.sampling_rate, bio_signal.signal_type)


def apply_notch_filter(bio_signal: BioSignal, notch_freq: float = 50.0,
                       quality_factor: float = 30.0) -> BioSignal:
    """
    Apply a notch filter to remove a specific frequency.
    
    Notch filters are used to remove power line interference (50/60 Hz).
    They remove a very narrow frequency band while keeping everything else.
    
    Args:
        bio_signal: The input BioSignal to filter
        notch_freq: The specific frequency to remove (typically 50 or 60 Hz)
        quality_factor: How narrow the notch is (higher = narrower)
    
    Returns:
        New BioSignal with the notch frequency removed
    """
    # Calculate the Nyquist frequency
    nyquist = 0.5 * bio_signal.sampling_rate
    
    # Normalize the notch frequency
    normalized_freq = notch_freq / nyquist
    
    # Design an IIR notch filter
    # The filter will remove frequencies around notch_freq
    b, a = signal.iirnotch(normalized_freq, quality_factor)
    
    # Apply the filter to the data
    filtered_data = signal.filtfilt(b, a, bio_signal.data)
    
    # Return new filtered BioSignal
    return BioSignal(filtered_data, bio_signal.sampling_rate, bio_signal.signal_type)


def apply_wavelet_denoising(bio_signal: BioSignal, wavelet: str = 'db4',
                            level: int = 3) -> BioSignal:
    """
    Apply wavelet-based denoising to remove noise while preserving signal features.
    
    Wavelet denoising is more sophisticated than simple filtering. It decomposes
    the signal into different scales and removes noise at each scale.
    
    Args:
        bio_signal: The input BioSignal to denoise
        wavelet: Type of wavelet to use (db4 = Daubechies 4)
        level: Number of decomposition levels (higher = more detail)
    
    Returns:
        New BioSignal with reduced noise
    """
    # Decompose the signal using wavelet transform
    # This breaks the signal into approximation (low-freq) and detail (high-freq) coefficients
    coeffs = pywt.wavedec(bio_signal.data, wavelet, level=level)
    
    # Calculate a threshold for noise removal
    # The median absolute deviation (MAD) estimates the noise level
    # We use the detail coefficients at the finest scale (coeffs[-1])
    sigma = (1.0 / 0.6745) * np.median(np.abs(coeffs[-1]))
    
    # Universal threshold formula for wavelet denoising
    # This threshold determines which coefficients to consider as noise
    threshold = sigma * np.sqrt(2 * np.log(len(bio_signal.data)))
    
    # Apply soft thresholding to all detail coefficients
    # Soft thresholding shrinks coefficients toward zero
    # This removes noise while preserving important signal features
    denoised_coeffs = list(coeffs)  # Make a copy
    for i in range(1, len(denoised_coeffs)):  # Skip the approximation coefficients (index 0)
        # Apply soft thresholding: values below threshold become 0,
        # values above are reduced by the threshold amount
        denoised_coeffs[i] = pywt.threshold(denoised_coeffs[i], threshold, mode='soft')
    
    # Reconstruct the signal from the denoised coefficients
    denoised_data = pywt.waverec(denoised_coeffs, wavelet)
    
    # Wavelet reconstruction might change the length slightly due to padding
    # Trim or pad to match the original length
    if len(denoised_data) > len(bio_signal.data):
        denoised_data = denoised_data[:len(bio_signal.data)]  # Trim excess
    elif len(denoised_data) < len(bio_signal.data):
        # Pad with zeros if too short
        denoised_data = np.pad(denoised_data, (0, len(bio_signal.data) - len(denoised_data)))
    
    # Return new denoised BioSignal
    return BioSignal(denoised_data, bio_signal.sampling_rate, bio_signal.signal_type)


def normalize_signal(bio_signal: BioSignal, method: str = 'zscore') -> BioSignal:
    """
    Normalize the signal to a standard scale.
    
    Normalization makes signals from different sources comparable by
    putting them on the same scale.
    
    Args:
        bio_signal: The input BioSignal to normalize
        method: Normalization method ('zscore' or 'minmax')
            - zscore: Center at 0 with standard deviation of 1
            - minmax: Scale to range [0, 1]
    
    Returns:
        New BioSignal with normalized data
    """
    if method == 'zscore':
        # Z-score normalization: (x - mean) / std
        # This centers the data at 0 and scales by standard deviation
        mean = np.mean(bio_signal.data)  # Calculate the mean
        std = np.std(bio_signal.data)  # Calculate standard deviation
        
        # Avoid division by zero if signal is constant
        if std == 0:
            normalized_data = bio_signal.data - mean  # Just center it
        else:
            normalized_data = (bio_signal.data - mean) / std  # Full z-score
    
    elif method == 'minmax':
        # Min-max normalization: (x - min) / (max - min)
        # This scales the data to the range [0, 1]
        min_val = np.min(bio_signal.data)  # Find minimum value
        max_val = np.max(bio_signal.data)  # Find maximum value
        
        # Avoid division by zero if signal is constant
        if max_val == min_val:
            normalized_data = np.zeros_like(bio_signal.data)  # All zeros
        else:
            normalized_data = (bio_signal.data - min_val) / (max_val - min_val)
    
    else:
        # If an unknown method is specified, raise an error
        raise ValueError(f"Unknown normalization method: {method}. Use 'zscore' or 'minmax'.")
    
    # Return new normalized BioSignal
    return BioSignal(normalized_data, bio_signal.sampling_rate, bio_signal.signal_type)


def extract_features(bio_signal: BioSignal) -> Dict[str, float]:
    """
    Extract statistical and spectral features from the signal.
    
    Features are numerical characteristics that summarize important
    aspects of the signal. These are used as inputs to machine learning models.
    
    Args:
        bio_signal: The input BioSignal to extract features from
    
    Returns:
        Dictionary containing various features
    """
    # Initialize empty dictionary to store features
    features = {}
    
    # ===== TIME DOMAIN FEATURES =====
    # These features describe the signal in the time domain
    
    # Mean: Average value of the signal
    features['mean'] = np.mean(bio_signal.data)
    
    # Standard deviation: Measure of signal variability
    features['std'] = np.std(bio_signal.data)
    
    # Variance: Square of standard deviation
    features['variance'] = np.var(bio_signal.data)
    
    # Root Mean Square (RMS): Measure of signal magnitude
    # RMS = sqrt(mean(x^2))
    features['rms'] = np.sqrt(np.mean(bio_signal.data ** 2))
    
    # Zero crossing rate: How often the signal crosses zero
    # This indicates signal frequency content
    zero_crossings = np.sum(np.diff(np.sign(bio_signal.data)) != 0)  # Count sign changes
    features['zero_crossing_rate'] = zero_crossings / len(bio_signal.data)
    
    # Peak-to-peak amplitude: Difference between max and min
    features['peak_to_peak'] = np.max(bio_signal.data) - np.min(bio_signal.data)
    
    # Skewness: Measure of asymmetry in the distribution
    # Positive skew: tail on the right, Negative skew: tail on the left
    features['skewness'] = (np.mean((bio_signal.data - features['mean']) ** 3) / 
                           features['std'] ** 3)
    
    # Kurtosis: Measure of "tailedness" of the distribution
    # High kurtosis: sharp peak and heavy tails
    features['kurtosis'] = (np.mean((bio_signal.data - features['mean']) ** 4) / 
                           features['std'] ** 4)
    
    # ===== FREQUENCY DOMAIN FEATURES =====
    # These features describe the signal in the frequency domain
    
    # Compute Fast Fourier Transform (FFT)
    # FFT converts the signal from time domain to frequency domain
    fft_vals = fft(bio_signal.data)
    
    # Get frequency values corresponding to FFT output
    fft_freqs = fftfreq(len(bio_signal.data), 1/bio_signal.sampling_rate)
    
    # Take only positive frequencies (FFT output is symmetric)
    positive_freqs = fft_freqs[:len(fft_freqs)//2]
    positive_fft = np.abs(fft_vals[:len(fft_vals)//2])  # Magnitude of FFT
    
    # Dominant frequency: Frequency with the highest power
    if len(positive_fft) > 0:
        dominant_idx = np.argmax(positive_fft)  # Index of maximum value
        features['dominant_frequency'] = positive_freqs[dominant_idx]
    else:
        features['dominant_frequency'] = 0.0
    
    # Mean frequency: Weighted average of frequencies
    # Uses power spectrum as weights
    if np.sum(positive_fft) > 0:
        features['mean_frequency'] = (np.sum(positive_freqs * positive_fft) / 
                                      np.sum(positive_fft))
    else:
        features['mean_frequency'] = 0.0
    
    # Median frequency: Frequency that divides the power spectrum in half
    cumulative_power = np.cumsum(positive_fft)  # Cumulative sum of power
    if cumulative_power[-1] > 0:
        # Find where cumulative power reaches 50%
        median_idx = np.where(cumulative_power >= cumulative_power[-1] / 2)[0]
        if len(median_idx) > 0:
            features['median_frequency'] = positive_freqs[median_idx[0]]
        else:
            features['median_frequency'] = 0.0
    else:
        features['median_frequency'] = 0.0
    
    # Spectral entropy: Measure of signal complexity in frequency domain
    # Higher entropy = more complex/random signal
    # Normalize power spectrum to create a probability distribution
    if np.sum(positive_fft) > 0:
        power_spectrum_normalized = positive_fft / np.sum(positive_fft)
        # Remove zeros to avoid log(0)
        power_spectrum_normalized = power_spectrum_normalized[power_spectrum_normalized > 0]
        # Calculate entropy: -sum(p * log(p))
        features['spectral_entropy'] = -np.sum(power_spectrum_normalized * 
                                               np.log2(power_spectrum_normalized))
    else:
        features['spectral_entropy'] = 0.0
    
    # Return the dictionary of features
    return features


def create_preprocessing_pipeline(lowcut: float = 1.0, highcut: float = 100.0,
                                  notch_freq: float = 50.0,
                                  normalize_method: str = 'zscore') -> callable:
    """
    Create a complete preprocessing pipeline function.
    
    This function returns another function that applies a series of
    preprocessing steps in the correct order.
    
    Args:
        lowcut: Low cutoff for bandpass filter (Hz)
        highcut: High cutoff for bandpass filter (Hz)
        notch_freq: Frequency to remove with notch filter (Hz)
        normalize_method: Method for normalization ('zscore' or 'minmax')
    
    Returns:
        A function that takes a BioSignal and returns a preprocessed BioSignal
    """
    # Define the pipeline function
    def pipeline(bio_signal: BioSignal) -> BioSignal:
        """Apply the complete preprocessing pipeline."""
        # Step 1: Apply bandpass filter to remove out-of-band noise
        signal_filtered = apply_bandpass_filter(bio_signal, lowcut, highcut)
        
        # Step 2: Apply notch filter to remove power line interference
        signal_notched = apply_notch_filter(signal_filtered, notch_freq)
        
        # Step 3: Apply wavelet denoising for additional noise reduction
        signal_denoised = apply_wavelet_denoising(signal_notched)
        
        # Step 4: Normalize the signal to standard scale
        signal_normalized = normalize_signal(signal_denoised, normalize_method)
        
        # Return the fully preprocessed signal
        return signal_normalized
    
    # Return the pipeline function
    return pipeline


# Example usage demonstration (this runs when the module is executed directly)
if __name__ == "__main__":
    # Print a header
    print("=" * 60)
    print("Bio-Signal Preprocessing Module Demo")
    print("=" * 60)
    
    # 1. Generate a simulated EMG signal
    print("\n1. Generating simulated EMG signal...")
    emg = generate_simulated_emg(duration=5.0, sampling_rate=1000.0, noise_level=0.2)
    print(f"   Signal info: {emg.get_info()}")
    
    # 2. Create and apply preprocessing pipeline
    print("\n2. Creating preprocessing pipeline...")
    pipeline = create_preprocessing_pipeline(lowcut=10.0, highcut=200.0, notch_freq=50.0)
    
    print("   Applying preprocessing...")
    emg_preprocessed = pipeline(emg)
    print(f"   Preprocessed signal info: {emg_preprocessed.get_info()}")
    
    # 3. Extract features
    print("\n3. Extracting features from preprocessed signal...")
    features = extract_features(emg_preprocessed)
    print("   Extracted features:")
    for feature_name, feature_value in features.items():
        print(f"      {feature_name}: {feature_value:.4f}")
    
    # 4. Generate and process EEG signal
    print("\n4. Generating and processing simulated EEG signal...")
    eeg = generate_simulated_eeg(duration=10.0, sampling_rate=256.0)
    eeg_preprocessed = pipeline(eeg)
    eeg_features = extract_features(eeg_preprocessed)
    print(f"   EEG features extracted: {len(eeg_features)} features")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
