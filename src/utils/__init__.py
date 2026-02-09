"""
Utilities Package

Provides helper functions for visualization, data processing, and configuration.
Includes both basic utilities and advanced upgrade modules.
"""

# Basic helpers
from .helpers import (
    plot_signal,
    plot_multiple_signals,
    plot_spectrogram,
    calculate_snr,
    normalize_array,
    save_config,
    load_config,
    generate_dataset,
    evaluate_predictions
)

# UPGRADE: Advanced visualization
try:
    from .advanced_viz import (
        plot_signal_comparison,
        plot_feature_importance,
        plot_confusion_matrix_advanced,
        plot_training_history,
        plot_uncertainty_distribution,
        plot_signal_quality_assessment
    )
    _has_advanced_viz = True
except ImportError:
    _has_advanced_viz = False

# UPGRADE: Uncertainty quantification
try:
    from .uncertainty import (
        MCDropoutModel,
        EnsembleModel,
        calibrate_uncertainty,
        reject_uncertain_predictions
    )
    _has_uncertainty = True
except ImportError:
    _has_uncertainty = False

# UPGRADE: Data augmentation
try:
    from .augmentation import (
        SignalAugmenter,
        create_augmented_dataset
    )
    _has_augmentation = True
except ImportError:
    _has_augmentation = False

# UPGRADE: Model checkpointing
try:
    from .checkpoint import (
        ModelCheckpoint,
        save_model_for_deployment
    )
    _has_checkpoint = True
except ImportError:
    _has_checkpoint = False

# Build __all__ list dynamically
__all__ = [
    'plot_signal',
    'plot_multiple_signals',
    'plot_spectrogram',
    'calculate_snr',
    'normalize_array',
    'save_config',
    'load_config',
    'generate_dataset',
    'evaluate_predictions'
]

if _has_advanced_viz:
    __all__.extend([
        'plot_signal_comparison',
        'plot_feature_importance',
        'plot_confusion_matrix_advanced',
        'plot_training_history',
        'plot_uncertainty_distribution',
        'plot_signal_quality_assessment'
    ])

if _has_uncertainty:
    __all__.extend([
        'MCDropoutModel',
        'EnsembleModel',
        'calibrate_uncertainty',
        'reject_uncertain_predictions'
    ])

if _has_augmentation:
    __all__.extend([
        'SignalAugmenter',
        'create_augmented_dataset'
    ])

if _has_checkpoint:
    __all__.extend([
        'ModelCheckpoint',
        'save_model_for_deployment'
    ])
