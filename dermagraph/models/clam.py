"""
Clustering-constrained Attention MIL (CLAM)
===========================================

Instance-level attention with clustering for refined aggregation.

Reference:
    Lu et al., "Data-efficient and Weakly Supervised Computational Pathology" (Nature BME 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CLAMAggregator(nn.Module):
    """
    CLAM Aggregator for Multiple Instance Learning.
    
    Combines attention-based MIL with instance-level clustering
    for more discriminative bag representations.
    """
    
    def __init__(
        self,
        embed_dim: int = 1024,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1,
        instance_loss_weight: float = 0.3,
    ):
        """
        Args:
            embed_dim: Input embedding dimension
            hidden_dim: Hidden dimension for attention
            num_classes: Number of output classes
            dropout: Dropout rate
            instance_loss_weight: Weight for instance-level loss
        """
        super().__init__()
        
        self.instance_loss_weight = instance_loss_weight
        
        # Attention network
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        
        # Instance classifier (for auxiliary loss)
        self.instance_classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
    
    def forward(
        self,
        instances: torch.Tensor,
        return_attention: bool = True,
        return_instance_scores: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Aggregate instances with attention.
        
        Args:
            instances: (N, embed_dim) instance features
            return_attention: Return attention weights
            return_instance_scores: Return instance-level predictions
            
        Returns:
            bag_repr: (embed_dim,) bag representation
            attention: (N,) attention weights
        """
        # Compute attention scores
        attn_scores = self.attention(instances)  # (N, 1)
        attention = F.softmax(attn_scores, dim=0).squeeze(-1)  # (N,)
        
        # Weighted aggregation
        bag_repr = torch.sum(attention.unsqueeze(-1) * instances, dim=0)
        bag_repr = self.layer_norm(bag_repr)
        
        if return_instance_scores:
            instance_scores = self.instance_classifier(instances)
            return bag_repr, attention, instance_scores
        
        if return_attention:
            return bag_repr, attention
        return bag_repr, None
    
    def get_instance_loss(
        self,
        instances: torch.Tensor,
        attention: torch.Tensor,
        bag_label: int,
        top_k: int = 8,
    ) -> torch.Tensor:
        """
        Compute instance-level pseudo-label loss.
        
        For positive bags: top attended instances are positive
        For negative bags: all instances are negative
        
        Args:
            instances: (N, embed_dim) instance features
            attention: (N,) attention weights
            bag_label: Bag-level label (0 or 1)
            top_k: Number of top instances to use
            
        Returns:
            Instance-level loss
        """
        N = instances.shape[0]
        instance_logits = self.instance_classifier(instances)  # (N, 2)
        
        if bag_label == 1:
            # Positive bag: top-k attended instances are positive
            _, top_indices = torch.topk(attention, min(top_k, N))
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=instances.device)
            pseudo_labels[top_indices] = 1
        else:
            # Negative bag: all instances are negative
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=instances.device)
        
        loss = F.cross_entropy(instance_logits, pseudo_labels)
        return loss * self.instance_loss_weight
