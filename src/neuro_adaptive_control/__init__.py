"""
Neuro-Adaptive Control Package

Provides online learning and continual learning capabilities for bio-signal control.
"""

# Import main classes for easy access
from .adaptive_controller import (
    AdaptiveNeuralNetwork,
    ReplayBuffer,
    NeuroAdaptiveController
)

# Define public API
__all__ = [
    'AdaptiveNeuralNetwork',
    'ReplayBuffer',
    'NeuroAdaptiveController'
]
