"""
DermaGraph: Hierarchical Multi-Instance Graph Learning for Skin Lesion Analysis
"""

__version__ = "0.1.0"

from dermagraph.config.config import DermaGraphConfig
from dermagraph.models.dermagraph import DermaGraph

__all__ = ["DermaGraph", "DermaGraphConfig"]
