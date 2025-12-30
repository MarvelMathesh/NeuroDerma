"""
DermaGraph Inference Module
===========================

Research-grade inference tools:
- Test-Time Augmentation (TTA)
- MC-Dropout uncertainty estimation
- Confidence calibration
- Domain adaptation for site bias
"""

from dermagraph.inference.tta import (
    TTATransforms,
    TTAPredictor,
    ConfidenceCalibrator,
    ensemble_tta_predictions,
)
from dermagraph.inference.domain_adaptation import (
    GradientReversalLayer,
    DomainDiscriminator,
    DomainConditionalBatchNorm,
    DomainAdaptationHead,
    SiteAwareSampler,
    compute_dann_alpha,
)

__all__ = [
    # TTA
    "TTATransforms",
    "TTAPredictor",
    "ConfidenceCalibrator",
    "ensemble_tta_predictions",
    # Domain Adaptation
    "GradientReversalLayer",
    "DomainDiscriminator",
    "DomainConditionalBatchNorm",
    "DomainAdaptationHead",
    "SiteAwareSampler",
    "compute_dann_alpha",
]