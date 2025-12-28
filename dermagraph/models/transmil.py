"""
Transformer-based Multiple Instance Learning (TransMIL)
=======================================================

Transformer architecture for MIL aggregation.

Reference:
    Shao et al., "TransMIL: Transformer based Correlated MIL" (NeurIPS 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class NystromAttention(nn.Module):
    """
    Nyström-based efficient self-attention.
    
    Approximates full attention with O(n) complexity using landmarks.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        num_landmarks: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_landmarks = num_landmarks
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, embed_dim) input sequence
            
        Returns:
            (N, embed_dim) attended sequence
        """
        N, C = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(1, 2, 0, 3)  # (3, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Standard attention for small N
        if N <= self.num_landmarks * 2:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)
            out = attn @ v
        else:
            # Nyström approximation for large N
            landmarks = min(self.num_landmarks, N)
            indices = torch.linspace(0, N - 1, landmarks).long().to(x.device)
            
            q_land = q[:, indices]  # (heads, landmarks, head_dim)
            k_land = k[:, indices]
            
            # Kernel approximation
            kernel_1 = F.softmax(q @ k_land.transpose(-2, -1) * self.scale, dim=-1)
            kernel_2 = F.softmax(q_land @ k_land.transpose(-2, -1) * self.scale, dim=-1)
            kernel_3 = F.softmax(q_land @ k.transpose(-2, -1) * self.scale, dim=-1)
            
            # Pseudo-inverse approximation
            kernel_2_inv = torch.linalg.pinv(kernel_2)
            out = kernel_1 @ kernel_2_inv @ kernel_3 @ v
        
        out = out.transpose(0, 1).reshape(N, C)  # (N, embed_dim)
        out = self.proj(out)
        
        return out


class TransMILAggregator(nn.Module):
    """
    TransMIL Aggregator.
    
    Uses pyramid position encoding and transformer layers
    for correlated instance aggregation.
    """
    
    def __init__(
        self,
        embed_dim: int = 1024,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        """
        Args:
            embed_dim: Input embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
        """
        super().__init__()
        
        # Positional encoding (learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1000, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # CLS token for aggregation
        self.cls_token = nn.Parameter(torch.zeros(1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
            )
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(
        self,
        instances: torch.Tensor,
        return_attention: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Aggregate instances using transformer.
        
        Args:
            instances: (N, embed_dim) instance features
            return_attention: Whether to return attention weights
            
        Returns:
            bag_repr: (embed_dim,) bag representation
            attention: (N,) attention weights
        """
        N, C = instances.shape
        
        # Add positional encoding
        pos = self.pos_embed[:, :N, :]
        x = instances.unsqueeze(0) + pos  # (1, N, C)
        
        # Prepend CLS token
        cls = self.cls_token.unsqueeze(0)  # (1, 1, C)
        x = torch.cat([cls, x], dim=1)  # (1, N+1, C)
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        
        # Extract CLS representation
        bag_repr = x[0, 0]  # (C,)
        
        # Compute attention for interpretability
        if return_attention:
            # Use dot-product attention between CLS and instances
            attn_scores = torch.matmul(x[0, 0:1], x[0, 1:].T)  # (1, N)
            attention = F.softmax(attn_scores / math.sqrt(C), dim=-1).squeeze(0)
        else:
            attention = None
        
        return bag_repr, attention
