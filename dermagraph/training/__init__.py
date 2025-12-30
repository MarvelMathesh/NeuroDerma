"""
DermaGraph Training Module
==========================

Exports for training components.
"""

from dermagraph.training.trainer import Trainer
from dermagraph.training.validation import Validator, compute_pauc
from dermagraph.training.ssl_pretraining import (
    SSLPreTrainer,
    SSLPreTrainingLoop,
    GraphAugmentation,
    GraphContrastiveLoss,
    PatientContrastiveLoss,
)

__all__ = [
    "Trainer",
    "Validator",
    "compute_pauc",
    "SSLPreTrainer",
    "SSLPreTrainingLoop",
    "GraphAugmentation",
    "GraphContrastiveLoss",
    "PatientContrastiveLoss",
]
