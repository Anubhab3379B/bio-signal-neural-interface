"""
Sensory Feedback Package

Provides encoding of sensory signals for neural interfaces.
"""

from .encoder import (
    VariationalAutoencoder,
    SpikeEncoder,
    SensoryEncoder,
    vae_loss_function
)

__all__ = [
    'VariationalAutoencoder',
    'SpikeEncoder',
    'SensoryEncoder',
    'vae_loss_function'
]
