"""
Intent Inference Package

Provides temporal pattern recognition and intent classification from bio-signals.
Includes original classifiers and advanced attention-based models.
"""

# Original classifiers
from .classifier import (
    TemporalCNN,
    LSTMIntentClassifier,
    IntentInferenceSystem,
    generate_simulated_intent_data
)

# UPGRADE: Attention-based classifier
try:
    from .attention_classifier import (
        SelfAttention,
        MultiHeadAttention,
        AttentionIntentClassifier,
        visualize_attention
    )
    _has_attention = True
except ImportError:
    _has_attention = False

# Build __all__ list dynamically
__all__ = [
    'TemporalCNN',
    'LSTMIntentClassifier',
    'IntentInferenceSystem',
    'generate_simulated_intent_data'
]

if _has_attention:
    __all__.extend([
        'SelfAttention',
        'MultiHeadAttention',
        'AttentionIntentClassifier',
        'visualize_attention'
    ])
