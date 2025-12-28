"""
Attention-Based Multiple Instance Learning (ABMIL)
==================================================

Implementation of attention-based aggregation for patient-level prediction.

Reference:
    Ilse et al., "Attention-based Deep Multiple Instance Learning" (ICML 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class GatedAttention(nn.Module):
    """
    Gated Attention mechanism for Multiple Instance Learning.
    
    Computes attention weights using a gating mechanism that allows
    the model to learn which instances (lesions) are most relevant
    for the bag-level (patient) prediction.
    
    Architecture:
        attention = sigmoid(Wg·h) ⊙ tanh(Wa·h)
        α = softmax(V·attention)
    """
    
    def __init__(
        self,
        embed_dim: int = 1024,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        """
        Args:
            embed_dim: Dimension of input instance embeddings
            hidden_dim: Hidden dimension for attention computation
            dropout: Dropout rate
        """
        super().__init__()
        
        self.attention_a = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        
        self.attention_b = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Sigmoid(),
            nn.Dropout(dropout),
        )
        
        self.attention_v = nn.Linear(hidden_dim, 1)
    
    def forward(
        self, 
        instances: torch.Tensor,
        return_attention: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute attention-weighted bag representation.
        
        Args:
            instances: (N, embed_dim) instance features
            return_attention: Whether to return attention weights
            
        Returns:
            bag_repr: (embed_dim,) bag representation
            attention: (N,) attention weights (if return_attention=True)
        """
        # Gated attention
        a = self.attention_a(instances)  # (N, hidden_dim)
        b = self.attention_b(instances)  # (N, hidden_dim)
        gated = a * b  # Element-wise gating
        
        # Attention scores
        scores = self.attention_v(gated)  # (N, 1)
        attention = F.softmax(scores, dim=0).squeeze(-1)  # (N,)
        
        # Weighted aggregation
        bag_repr = torch.sum(attention.unsqueeze(-1) * instances, dim=0)  # (embed_dim,)
        
        if return_attention:
            return bag_repr, attention
        return bag_repr, None


class ABMILAggregator(nn.Module):
    """
    ABMIL Aggregator with optional multi-head attention.
    
    Extends basic gated attention with:
    - Multi-head attention for diverse views
    - Layer normalization for stability
    - Residual connection for gradient flow
    """
    
    def __init__(
        self,
        embed_dim: int = 1024,
        hidden_dim: int = 256,
        num_heads: int = 1,
        dropout: float = 0.1,
    ):
        """
        Args:
            embed_dim: Dimension of input embeddings
            hidden_dim: Hidden dimension for attention
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        
        self.num_heads = num_heads
        
        if num_heads > 1:
            self.attention_heads = nn.ModuleList([
                GatedAttention(embed_dim, hidden_dim, dropout)
                for _ in range(num_heads)
            ])
            self.head_fusion = nn.Linear(embed_dim * num_heads, embed_dim)
        else:
            self.attention = GatedAttention(embed_dim, hidden_dim, dropout)
        
        self.layer_norm = nn.LayerNorm(embed_dim)
    
    def forward(
        self,
        instances: torch.Tensor,
        return_attention: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Aggregate instances into bag representation.
        
        Args:
            instances: (N, embed_dim) instance features
            return_attention: Whether to return attention weights
            
        Returns:
            bag_repr: (embed_dim,) normalized bag representation
            attention: (N,) or (num_heads, N) attention weights
        """
        if self.num_heads > 1:
            # Multi-head attention
            head_outputs = []
            all_attentions = []
            
            for head in self.attention_heads:
                bag, attn = head(instances, return_attention=True)
                head_outputs.append(bag)
                all_attentions.append(attn)
            
            # Fuse heads
            bag_repr = self.head_fusion(torch.cat(head_outputs, dim=-1))
            attention = torch.stack(all_attentions, dim=0) if return_attention else None
        else:
            bag_repr, attention = self.attention(instances, return_attention)
        
        # Normalize
        bag_repr = self.layer_norm(bag_repr)
        
        return bag_repr, attention
