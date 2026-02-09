"""
Advanced Visualization Tools

This module provides enhanced visualization capabilities for bio-signal analysis.
All functions are optional upgrades to the basic plotting in utils/helpers.py
"""

# Import necessary libraries
import numpy as np  # Numerical operations
import matplotlib.pyplot as plt  # Basic plotting
from matplotlib.gridspec import GridSpec  # Advanced subplot layouts
import seaborn as sns  # Statistical visualizations
from typing import List, Dict, Optional, Tuple  # Type hints
from scipy import signal  # For spectrograms


def plot_signal_comparison(signals: List[np.ndarray], 
                           labels: List[str],
                           sampling_rate: float = 1000.0,
                           titles: Optional[List[str]] = None):
    """
    Create a multi-panel comparison of signals with spectrograms.
    
    This is an upgrade from basic plotting - shows time domain and frequency domain.
    
    Args:
        signals: List of signal arrays to compare
        labels: Labels for each signal
        sampling_rate: Sampling rate in Hz
        titles: Optional titles for each panel
    """
    # Determine number of signals
    n_signals = len(signals)
    
    # Create figure with grid layout
    # Each signal gets 2 rows: time domain + spectrogram
    fig = plt.figure(figsize=(15, 3 * n_signals))
    gs = GridSpec(n_signals, 2, figure=fig, width_ratios=[2, 1])
    
    # Plot each signal
    for idx, (sig, label) in enumerate(zip(signals, labels)):
        # Time domain plot (left)
        ax_time = fig.add_subplot(gs[idx, 0])
        t = np.arange(len(sig)) / sampling_rate  # Time axis
        ax_time.plot(t, sig, linewidth=0.8, label=label)
        ax_time.set_xlabel('Time (s)')
        ax_time.set_ylabel('Amplitude')
        ax_time.set_title(titles[idx] if titles else f'{label} - Time Domain')
        ax_time.grid(True, alpha=0.3)
        ax_time.legend()
        
        # Spectrogram (right)
        ax_spec = fig.add_subplot(gs[idx, 1])
        f, t_spec, Sxx = signal.spectrogram(sig, sampling_rate, nperseg=256)
        im = ax_spec.pcolormesh(t_spec, f, 10 * np.log10(Sxx + 1e-10), 
                                shading='gouraud', cmap='viridis')
        ax_spec.set_ylabel('Frequency (Hz)')
        ax_spec.set_xlabel('Time (s)')
        ax_spec.set_title(f'{label} - Spectrogram')
        ax_spec.set_ylim([0, min(200, sampling_rate/2)])  # Focus on relevant frequencies
        plt.colorbar(im, ax=ax_spec, label='Power (dB)')
    
    plt.tight_layout()
    plt.show()


def plot_feature_importance(features: Dict[str, float], 
                            top_n: int = 10,
                            title: str = "Feature Importance"):
    """
    Visualize feature importance as a horizontal bar chart.
    
    Useful for understanding which features matter most for predictions.
    
    Args:
        features: Dictionary of feature names and their importance scores
        top_n: Show only top N most important features
        title: Plot title
    """
    # Sort features by importance
    sorted_features = sorted(features.items(), key=lambda x: abs(x[1]), reverse=True)
    
    # Take top N
    top_features = sorted_features[:top_n]
    
    # Separate names and values
    names = [f[0] for f in top_features]
    values = [f[1] for f in top_features]
    
    # Create horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.5)))
    
    # Color bars by sign (positive = green, negative = red)
    colors = ['green' if v > 0 else 'red' for v in values]
    
    y_pos = np.arange(len(names))
    ax.barh(y_pos, values, color=colors, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel('Importance Score')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for i, v in enumerate(values):
        ax.text(v, i, f' {v:.3f}', va='center')
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix_advanced(cm: np.ndarray, 
                                   class_names: List[str],
                                   normalize: bool = True):
    """
    Plot an enhanced confusion matrix with percentages and annotations.
    
    Upgrade from basic confusion matrix - shows both counts and percentages.
    
    Args:
        cm: Confusion matrix (n_classes x n_classes)
        class_names: Names of the classes
        normalize: Whether to show percentages
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Normalize if requested
    if normalize:
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    else:
        cm_normalized = cm
    
    # Plot heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2%' if normalize else 'd',
                cmap='Blues', xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage' if normalize else 'Count'},
                ax=ax)
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''), 
                 fontsize=14, pad=20)
    
    # Add accuracy annotation
    accuracy = np.trace(cm) / np.sum(cm)
    ax.text(0.5, -0.15, f'Overall Accuracy: {accuracy:.2%}',
            transform=ax.transAxes, ha='center', fontsize=12,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()


def plot_training_history(history: Dict[str, List[float]], 
                          figsize: Tuple[int, int] = (15, 5)):
    """
    Plot training history with multiple metrics.
    
    Shows loss, accuracy, and other metrics over training epochs.
    
    Args:
        history: Dictionary with metric names as keys and lists of values
        figsize: Figure size
    """
    # Determine number of metrics
    n_metrics = len(history)
    
    # Create subplots
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    # Handle single metric case
    if n_metrics == 1:
        axes = [axes]
    
    # Plot each metric
    for idx, (metric_name, values) in enumerate(history.items()):
        ax = axes[idx]
        
        epochs = range(1, len(values) + 1)
        ax.plot(epochs, values, 'o-', linewidth=2, markersize=4)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric_name.replace('_', ' ').title())
        ax.set_title(f'{metric_name.replace("_", " ").title()} over Training')
        ax.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(epochs, values, 2)  # Quadratic fit
        p = np.poly1d(z)
        ax.plot(epochs, p(epochs), '--', alpha=0.5, label='Trend')
        ax.legend()
    
    plt.tight_layout()
    plt.show()


def plot_uncertainty_distribution(predictions: np.ndarray,
                                  uncertainties: np.ndarray,
                                  true_labels: Optional[np.ndarray] = None):
    """
    Visualize prediction uncertainty distribution.
    
    Shows how confident the model is across different predictions.
    
    Args:
        predictions: Predicted class labels
        uncertainties: Uncertainty values for each prediction
        true_labels: Optional true labels to show errors
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Left: Histogram of uncertainties
    ax1 = axes[0]
    ax1.hist(uncertainties, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Uncertainty')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Prediction Uncertainties')
    ax1.axvline(np.mean(uncertainties), color='red', linestyle='--', 
                label=f'Mean: {np.mean(uncertainties):.3f}')
    ax1.axvline(np.median(uncertainties), color='green', linestyle='--',
                label=f'Median: {np.median(uncertainties):.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Right: Uncertainty vs. Prediction (scatter)
    ax2 = axes[1]
    
    if true_labels is not None:
        # Color by correctness
        correct = (predictions == true_labels)
        ax2.scatter(predictions[correct], uncertainties[correct], 
                   c='green', alpha=0.5, label='Correct', s=30)
        ax2.scatter(predictions[~correct], uncertainties[~correct],
                   c='red', alpha=0.5, label='Incorrect', s=30)
        ax2.legend()
    else:
        ax2.scatter(predictions, uncertainties, alpha=0.5, s=30)
    
    ax2.set_xlabel('Predicted Class')
    ax2.set_ylabel('Uncertainty')
    ax2.set_title('Uncertainty vs. Prediction')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_signal_quality_assessment(signal: np.ndarray,
                                   sampling_rate: float = 1000.0,
                                   window_size: int = 1000):
    """
    Comprehensive signal quality visualization.
    
    Shows multiple quality metrics: SNR, stationarity, artifacts, etc.
    
    Args:
        signal: Input signal
        sampling_rate: Sampling rate in Hz
        window_size: Window size for sliding analysis
    """
    # Create figure with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Time domain with envelope (top-left)
    ax1 = axes[0, 0]
    t = np.arange(len(signal)) / sampling_rate
    ax1.plot(t, signal, linewidth=0.8, alpha=0.7, label='Signal')
    
    # Add envelope using Hilbert transform
    from scipy.signal import hilbert
    analytic_signal = hilbert(signal)
    envelope = np.abs(analytic_signal)
    ax1.plot(t, envelope, 'r-', linewidth=1.5, alpha=0.8, label='Envelope')
    ax1.plot(t, -envelope, 'r-', linewidth=1.5, alpha=0.8)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Signal with Envelope')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Rolling statistics (top-right)
    ax2 = axes[0, 1]
    # Calculate rolling mean and std
    rolling_mean = []
    rolling_std = []
    for i in range(0, len(signal) - window_size, window_size // 4):
        window = signal[i:i+window_size]
        rolling_mean.append(np.mean(window))
        rolling_std.append(np.std(window))
    
    t_windows = np.arange(len(rolling_mean)) * (window_size // 4) / sampling_rate
    ax2_twin = ax2.twinx()
    
    line1 = ax2.plot(t_windows, rolling_mean, 'b-', label='Rolling Mean', linewidth=2)
    line2 = ax2_twin.plot(t_windows, rolling_std, 'r-', label='Rolling Std', linewidth=2)
    
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Mean', color='b')
    ax2_twin.set_ylabel('Std Dev', color='r')
    ax2.set_title('Signal Stationarity Check')
    
    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # 3. Frequency content (bottom-left)
    ax3 = axes[1, 0]
    from scipy.fft import fft, fftfreq
    fft_vals = fft(signal)
    fft_freqs = fftfreq(len(signal), 1/sampling_rate)
    
    # Take positive frequencies only
    positive_freqs = fft_freqs[:len(fft_freqs)//2]
    positive_fft = np.abs(fft_vals[:len(fft_vals)//2])
    
    ax3.plot(positive_freqs, 20*np.log10(positive_fft + 1e-10), linewidth=1)
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Power (dB)')
    ax3.set_title('Frequency Content')
    ax3.set_xlim([0, min(200, sampling_rate/2)])
    ax3.grid(True, alpha=0.3)
    
    # 4. Quality metrics summary (bottom-right)
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Calculate quality metrics
    metrics_text = "Signal Quality Metrics\n" + "="*40 + "\n\n"
    metrics_text += f"Duration: {len(signal)/sampling_rate:.2f} s\n"
    metrics_text += f"Sampling Rate: {sampling_rate} Hz\n"
    metrics_text += f"Mean: {np.mean(signal):.4f}\n"
    metrics_text += f"Std Dev: {np.std(signal):.4f}\n"
    metrics_text += f"Min: {np.min(signal):.4f}\n"
    metrics_text += f"Max: {np.max(signal):.4f}\n"
    metrics_text += f"Peak-to-Peak: {np.ptp(signal):.4f}\n\n"
    
    # Zero crossing rate
    zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)
    zcr = zero_crossings / len(signal)
    metrics_text += f"Zero Crossing Rate: {zcr:.4f}\n\n"
    
    # Dominant frequency
    dominant_idx = np.argmax(positive_fft)
    dominant_freq = positive_freqs[dominant_idx]
    metrics_text += f"Dominant Frequency: {dominant_freq:.2f} Hz\n"
    
    ax4.text(0.1, 0.9, metrics_text, transform=ax4.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Advanced Visualization Tools Demo")
    print("=" * 60)
    
    # Generate test signals
    np.random.seed(42)
    t = np.linspace(0, 2, 2000)
    
    signal1 = np.sin(2 * np.pi * 10 * t) + 0.2 * np.random.randn(len(t))
    signal2 = np.sin(2 * np.pi * 20 * t) + 0.3 * np.sin(2 * np.pi * 5 * t)
    
    print("\n1. Demonstrating signal comparison with spectrograms...")
    plot_signal_comparison([signal1, signal2], 
                          ['Noisy 10 Hz', 'Multi-frequency'],
                          sampling_rate=1000.0)
    
    print("\n2. Demonstrating feature importance...")
    features = {
        'rms': 0.85,
        'zero_crossing_rate': 0.72,
        'dominant_frequency': 0.68,
        'mean_frequency': 0.45,
        'spectral_entropy': 0.38,
        'variance': -0.15
    }
    plot_feature_importance(features, top_n=6)
    
    print("\n3. Demonstrating confusion matrix...")
    cm = np.array([[45, 3, 2], [4, 48, 1], [2, 1, 44]])
    plot_confusion_matrix_advanced(cm, ['Class A', 'Class B', 'Class C'])
    
    print("\n4. Demonstrating training history...")
    history = {
        'loss': [0.8, 0.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15, 0.13, 0.12],
        'accuracy': [0.6, 0.7, 0.75, 0.8, 0.83, 0.86, 0.88, 0.89, 0.90, 0.91]
    }
    plot_training_history(history)
    
    print("\n5. Demonstrating uncertainty distribution...")
    predictions = np.random.randint(0, 3, 100)
    uncertainties = np.random.beta(2, 5, 100)  # Skewed distribution
    true_labels = np.random.randint(0, 3, 100)
    plot_uncertainty_distribution(predictions, uncertainties, true_labels)
    
    print("\n6. Demonstrating signal quality assessment...")
    plot_signal_quality_assessment(signal1, sampling_rate=1000.0)
    
    print("\n" + "=" * 60)
    print("Advanced visualization demo complete!")
    print("=" * 60)
