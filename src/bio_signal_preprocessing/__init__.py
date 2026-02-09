"""
Bio-Signal Preprocessing Package

This package provides tools for processing biological signals.
"""

# Import main classes and functions for easy access
from .preprocessing import (
    BioSignal,
    generate_simulated_emg,
    generate_simulated_eeg,
    apply_bandpass_filter,
    apply_notch_filter,
    apply_wavelet_denoising,
    normalize_signal,
    extract_features,
    create_preprocessing_pipeline
)

# Define what gets imported with "from bio_signal_preprocessing import *"
__all__ = [
    'BioSignal',
    'generate_simulated_emg',
    'generate_simulated_eeg',
    'apply_bandpass_filter',
    'apply_notch_filter',
    'apply_wavelet_denoising',
    'normalize_signal',
    'extract_features',
    'create_preprocessing_pipeline'
]
