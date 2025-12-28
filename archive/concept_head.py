"""
Neuro-Symbolic Concept Bottleneck
==================================

Projects graph outputs to interpretable clinical concepts (ABCD criteria)
and applies differentiable logic for explainable predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class ConceptLayer(nn.Module):
    """
    Projects embeddings to individual clinical concepts.
    
    Each concept head outputs a probability (0-1) representing
    the presence of a clinical sign.
    """
    
    def __init__(
        self,
        in_dim: int,
        concept_name: str,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.concept_name = concept_name
        
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_dim) input features
            
        Returns:
            (N, 1) concept probability
        """
        return self.head(x)


class DifferentiableLogic(nn.Module):
    """
    Differentiable logic layer using T-norms.
    
    Implements fuzzy logic operations:
    - Product T-norm: AND(a, b) = a * b
    - Gödel T-norm: AND(a, b) = min(a, b)
    - Probabilistic OR: OR(a, b) = max(a, b) or a + b - a*b
    
    Default rule: P(malignant) = Ugliness * max(Asymmetry, Color)
    
    This enforces clinical reasoning: a lesion is concerning if
    it is an outlier (ugly) AND has suspicious morphology.
    """
    
    def __init__(
        self,
        logic_type: str = "product_tnorm",
        learnable: bool = True,
    ):
        super().__init__()
        self.logic_type = logic_type
        
        # Optional learnable weights for rule combinations
        if learnable:
            self.rule_weights = nn.Parameter(torch.ones(3))  # 3 rule components
        else:
            self.register_buffer('rule_weights', torch.ones(3))
    
    def forward(
        self,
        concepts: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Apply clinical logic rules.
        
        Rule: Malignancy = Ugliness ∧ (Asymmetry ∨ Color ∨ Border)
        
        Args:
            concepts: Dictionary of concept tensors
            
        Returns:
            (N,) malignancy probability
        """
        # Extract concepts
        ugliness = concepts.get("ugliness", torch.zeros(1))
        asymmetry = concepts.get("asymmetry", torch.zeros(1))
        border = concepts.get("border", torch.zeros(1))
        color = concepts.get("color", torch.zeros(1))
        diameter = concepts.get("diameter", torch.zeros(1))
        
        # Ensure same shape
        N = max(len(c) for c in [ugliness, asymmetry, border, color, diameter])
        
        # Apply OR operation for morphological features
        if self.logic_type == "product_tnorm":
            # OR using max
            morphology = torch.maximum(asymmetry, torch.maximum(border, color))
            # AND using product
            malignancy = ugliness.squeeze(-1) * morphology.squeeze(-1)
            
        elif self.logic_type == "godel_tnorm":
            # OR using max
            morphology = torch.maximum(asymmetry, torch.maximum(border, color))
            # AND using min (Gödel)
            malignancy = torch.minimum(ugliness.squeeze(-1), morphology.squeeze(-1))
            
        elif self.logic_type == "probabilistic":
            # Probabilistic OR: P(A∨B) = P(A) + P(B) - P(A)*P(B)
            morph_ab = asymmetry + border - asymmetry * border
            morphology = morph_ab + color - morph_ab * color
            malignancy = ugliness.squeeze(-1) * morphology.squeeze(-1)
            
        else:
            raise ValueError(f"Unknown logic type: {self.logic_type}")
        
        return malignancy.clamp(0, 1)


class ConceptBottleneck(nn.Module):
    """
    Concept Bottleneck Model for interpretable skin cancer detection.
    
    Projects neural embeddings through interpretable clinical concepts
    (ABCD criteria + Ugliness) before final prediction.
    
    Provides explanations like:
    "Flagged because: High Ugliness (0.87), High Color Variation (0.73)"
    """
    
    CONCEPT_NAMES = ["asymmetry", "border", "color", "diameter", "ugliness"]
    
    def __init__(
        self,
        in_dim: int,
        deviation_dim: int,
        hidden_dim: int = 64,
        logic_type: str = "product_tnorm",
        use_concept_supervision: bool = False,
    ):
        """
        Args:
            in_dim: Input embedding dimension
            deviation_dim: Deviation vector dimension (for ugliness)
            hidden_dim: Hidden dimension in concept heads
            logic_type: Type of fuzzy logic operations
            use_concept_supervision: Whether to use concept labels for training
        """
        super().__init__()
        
        self.use_concept_supervision = use_concept_supervision
        
        # ABCD concept heads (from node embeddings)
        self.asymmetry_head = ConceptLayer(in_dim, "asymmetry", hidden_dim)
        self.border_head = ConceptLayer(in_dim, "border", hidden_dim)
        self.color_head = ConceptLayer(in_dim, "color", hidden_dim)
        self.diameter_head = ConceptLayer(in_dim, "diameter", hidden_dim)
        
        # Ugliness head (from deviation vectors)
        self.ugliness_head = ConceptLayer(deviation_dim, "ugliness", hidden_dim)
        
        # Logic layer
        self.logic = DifferentiableLogic(logic_type)
        
        # Fallback MLP head (for comparison)
        self.mlp_head = nn.Sequential(
            nn.Linear(in_dim + deviation_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        
        # Blend between logic and MLP (learnable)
        self.blend_weight = nn.Parameter(torch.tensor(0.7))  # Start preferring logic
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        deviation: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            node_embeddings: (N, in_dim) from graph encoder
            deviation: (N, deviation_dim) ugliness vectors
            
        Returns:
            prediction: (N,) malignancy probabilities
            concepts: Dictionary of concept activations for explanation
        """
        # Compute concept activations
        concepts = {
            "asymmetry": self.asymmetry_head(node_embeddings),
            "border": self.border_head(node_embeddings),
            "color": self.color_head(node_embeddings),
            "diameter": self.diameter_head(node_embeddings),
            "ugliness": self.ugliness_head(deviation),
        }
        
        # Apply logic rules
        logic_pred = self.logic(concepts)
        
        # MLP prediction (fallback)
        combined = torch.cat([node_embeddings, deviation], dim=-1)
        mlp_pred = self.mlp_head(combined).squeeze(-1)
        
        # Blend predictions
        blend = torch.sigmoid(self.blend_weight)
        prediction = blend * logic_pred + (1 - blend) * mlp_pred
        
        # Replace NaN/Inf with 0.5 (neutral prediction) and clamp for stability
        prediction = torch.nan_to_num(prediction, nan=0.5, posinf=1.0, neginf=0.0)
        prediction = prediction.clamp(1e-6, 1 - 1e-6)
        
        return prediction, concepts
    
    def get_explanation(
        self,
        concepts: Dict[str, torch.Tensor],
        threshold: float = 0.5,
    ) -> str:
        """
        Generate human-readable explanation from concepts.
        
        Args:
            concepts: Dictionary of concept tensors
            threshold: Threshold for "high" vs "low"
            
        Returns:
            Explanation string
        """
        explanations = []
        
        for name, value in concepts.items():
            v = value.mean().item()
            if v > threshold:
                explanations.append(f"High {name.capitalize()} ({v:.2f})")
            else:
                explanations.append(f"Low {name.capitalize()} ({v:.2f})")
        
        return "; ".join(explanations)


class SimpleClassificationHead(nn.Module):
    """
    Simple classification head for ablation studies.
    
    Direct MLP without concept bottleneck.
    """
    
    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(-1)
