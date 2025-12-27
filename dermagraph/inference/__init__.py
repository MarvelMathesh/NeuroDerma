"""
DermaGraph Inference Module
===========================

Contains inference utilities including:
- TTA (Test Time Augmentation)
- Ensemble inference
"""

from dermagraph.inference.tta import TTAWrapper, TTAPredictor

__all__ = ["TTAWrapper", "TTAPredictor"]
