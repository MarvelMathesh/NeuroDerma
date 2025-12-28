"""
Ugly Duckling Attention Mechanism (UDAM)
========================================

Core innovation: Graph attention that explicitly computes contrastive
deviation vectors to detect outliers within a patient's lesion landscape.

Unlike standard GNNs that aggregate (smooth) neighbor features, UDAM
measures how different each lesion is from its neighborhood.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class PositionalEncoding(nn.Module):
    """
    3D positional encoding using Fourier features.
    
    Maps 3D coordinates to high-dimensional space preserving
    fine-grained spatial information.
    """
    
    def __init__(
        self,
        pos_dim: int = 3,
        embed_dim: int = 64,
        num_scales: int = 10,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_scales = num_scales
        
        # Create frequency bands
        scales = 2.0 ** torch.arange(num_scales)
        self.register_buffer('scales', scales)
        
        # Linear projection
        input_dim = pos_dim * num_scales * 2  # sin + cos
        self.linear = nn.Linear(input_dim, embed_dim)
    
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: (N, 3) 3D coordinates
            
        Returns:
            (N, embed_dim) positional embeddings
        """
        # Safety: replace NaN/Inf in positions
        positions = torch.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Expand positions with frequency bands
        # positions: (N, 3) -> (N, 3, num_scales)
        scaled = positions.unsqueeze(-1) * self.scales
        
        # Apply sin and cos
        sin_features = torch.sin(scaled * math.pi)
        cos_features = torch.cos(scaled * math.pi)
        
        # Concatenate and flatten
        features = torch.cat([sin_features, cos_features], dim=-1)
        features = features.flatten(1)  # (N, 3 * num_scales * 2)
        
        return self.linear(features)


class GATv2Attention(nn.Module):
    """
    GATv2 attention mechanism.
    
    Computes attention scores for graph edges using learned attention.
    More expressive than original GAT as attention is computed
    after concatenating transformed features.
    """
    
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.out_dim = out_dim
        self.negative_slope = negative_slope
        
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"
        
        # Learnable parameters
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.zeros(num_heads, 2 * self.head_dim))
        
        # Initialization
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a.unsqueeze(0))
        
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (N, in_dim) node features
            edge_index: (2, E) edge indices
            
        Returns:
            out: (N, out_dim) updated node features
            attention: (E, num_heads) attention weights
        """
        N = x.size(0)
        E = edge_index.size(1)
        
        # Transform features: (N, out_dim)
        h = self.W(x)
        
        # Reshape for multi-head: (N, num_heads, head_dim)
        h = h.view(N, self.num_heads, self.head_dim)
        
        # Get source and target nodes
        src, tgt = edge_index[0], edge_index[1]
        
        # Gather features for edges: (E, num_heads, head_dim)
        h_src = h[src]
        h_tgt = h[tgt]
        
        # Compute attention scores
        # Concatenate source and target: (E, num_heads, 2 * head_dim)
        edge_features = torch.cat([h_src, h_tgt], dim=-1)
        
        # Attention: (E, num_heads)
        attention = (edge_features * self.a).sum(dim=-1)
        attention = self.leaky_relu(attention)
        
        # Softmax over incoming edges
        attention = self._softmax_edges(attention, tgt, N)
        attention = self.dropout(attention)
        
        # Aggregate: (N, num_heads, head_dim)
        out = torch.zeros(N, self.num_heads, self.head_dim, device=x.device)
        
        # Weighted sum
        weighted = h_src * attention.unsqueeze(-1)
        out.index_add_(0, tgt, weighted)
        
        # Reshape: (N, out_dim)
        out = out.view(N, self.out_dim)
        
        return out, attention
    
    def _softmax_edges(
        self,
        attention: torch.Tensor,
        tgt: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Compute softmax over incoming edges for each node."""
        # CRITICAL FIX: Handle nodes with no incoming edges
        # index_reduce with 'amax' returns -inf for nodes with no edges
        # which causes NaN when we compute exp(attention - max)
        
        # Initialize with very negative value (not -inf)
        max_vals = torch.full((num_nodes, attention.size(1)), -1e9, device=attention.device)
        max_vals.index_reduce_(0, tgt, attention, 'amax', include_self=True)
        
        # Replace any remaining -inf with 0 (safety)
        max_vals = torch.where(torch.isinf(max_vals), torch.zeros_like(max_vals), max_vals)
        
        # Subtract max for numerical stability
        attention = attention - max_vals[tgt]
        
        # Clamp before exp to prevent overflow
        attention = attention.clamp(-50, 50)
        
        # Exp
        attention = attention.exp()
        
        # Sum per node (add small epsilon for nodes with no edges)
        sum_vals = torch.full((num_nodes, attention.size(1)), 1e-8, device=attention.device)
        sum_vals.index_add_(0, tgt, attention)
        
        # Normalize
        attention = attention / sum_vals[tgt]
        
        # Final safety clamp
        attention = attention.clamp(0, 1)
        
        return attention


class ContrastiveDeviationHead(nn.Module):
    """
    Computes deviation vectors measuring how different a node is from its neighbors.
    
    Core formula: δ_i = Σ_j α_ij * (h_i - h_j)²
    
    This explicitly encodes "outlier-ness" - if δ_i is large, the lesion
    is an "Ugly Duckling" compared to its neighborhood.
    """
    
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.projection = nn.Linear(in_dim, out_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        attention: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (N, in_dim) node features
            edge_index: (2, E) edge indices
            attention: (E, num_heads) attention weights
            
        Returns:
            deviation: (N, out_dim) deviation vectors
        """
        N = x.size(0)
        src, tgt = edge_index[0], edge_index[1]
        
        # Compute squared differences: (E, in_dim)
        diff = x[tgt] - x[src]
        # Clamp differences to prevent explosion
        diff = diff.clamp(-10, 10)
        diff_sq = diff ** 2
        
        # Weight by attention (average over heads): (E, 1)
        attn_weights = attention.mean(dim=-1, keepdim=True)
        # Safety: clamp attention weights
        attn_weights = attn_weights.clamp(0, 1)
        
        # Weighted differences: (E, in_dim)
        weighted_diff = diff_sq * attn_weights
        
        # Aggregate per node: (N, in_dim)
        deviation = torch.zeros(N, x.size(1), device=x.device)
        deviation.index_add_(0, tgt, weighted_diff)
        
        # Project to output dimension
        deviation = self.projection(deviation)
        
        # Final safety clamp
        deviation = torch.nan_to_num(deviation, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return deviation


class UglyDucklingAttention(nn.Module):
    """
    Ugly Duckling Attention Module (UDAM).
    
    Combines GATv2 attention with contrastive deviation computation
    to explicitly model the "Ugly Duckling" sign in dermatology.
    
    A lesion is flagged as suspicious if it differs significantly
    from its neighbors in both appearance and spatial context.
    """
    
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_deviation: bool = True,
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.use_deviation = use_deviation
        
        # GATv2 layers
        self.attention_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for i in range(num_layers):
            in_d = in_dim if i == 0 else hidden_dim
            out_d = hidden_dim
            
            self.attention_layers.append(
                GATv2Attention(in_d, out_d, num_heads, dropout)
            )
            self.norms.append(nn.LayerNorm(out_d))
        
        # Deviation head
        if use_deviation:
            self.deviation_head = ContrastiveDeviationHead(hidden_dim, out_dim)
        
        # Output projection
        output_dim = hidden_dim + out_dim if use_deviation else hidden_dim
        self.output_proj = nn.Linear(output_dim, out_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (N, in_dim) node features
            edge_index: (2, E) edge indices
            
        Returns:
            h: (N, out_dim) updated node embeddings
            deviation: (N, out_dim) deviation vectors (ugliness scores)
        """
        h = x
        attention = None
        
        # Apply GATv2 layers
        for i in range(self.num_layers):
            h_new, attention = self.attention_layers[i](h, edge_index)
            h_new = self.norms[i](h_new)
            
            # Residual connection (if dimensions match)
            if h.size(-1) == h_new.size(-1):
                h = h + self.dropout(h_new)
            else:
                h = self.dropout(h_new)
            
            h = F.relu(h)
        
        # Compute deviation vectors
        if self.use_deviation and attention is not None:
            deviation = self.deviation_head(h, edge_index, attention)
        else:
            deviation = torch.zeros(h.size(0), self.output_proj.out_features, device=h.device)
        
        # Combine aggregated and deviation features
        if self.use_deviation:
            h = torch.cat([h, deviation], dim=-1)
        
        h = self.output_proj(h)
        
        return h, deviation


class GraphEncoder(nn.Module):
    """
    Full graph encoder combining node features, positional encoding,
    and ugly duckling attention.
    """
    
    def __init__(
        self,
        visual_dim: int = 384,
        metadata_dim: int = 150,
        pos_dim: int = 3,
        pos_embed_dim: int = 64,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(pos_dim, pos_embed_dim)
        
        # Node feature fusion
        fused_dim = visual_dim + metadata_dim + pos_embed_dim
        self.node_fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # UDAM
        self.udam = UglyDucklingAttention(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
    
    def forward(
        self,
        visual_features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            visual_features: (N, visual_dim) from backbone
            metadata: (N, metadata_dim) processed tabular features
            positions: (N, 3) 3D coordinates
            edge_index: (2, E) graph edges
            
        Returns:
            node_embeddings: (N, out_dim) final node representations
            deviation: (N, out_dim) ugliness scores
        """
        # Safety: handle NaN in inputs
        visual_features = torch.nan_to_num(visual_features, nan=0.0, posinf=0.0, neginf=0.0)
        metadata = torch.nan_to_num(metadata, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Positional encoding (handles NaN internally)
        pos_embed = self.pos_encoder(positions)
        
        # Fuse all features
        fused = torch.cat([visual_features, metadata, pos_embed], dim=-1)
        node_features = self.node_fusion(fused)
        
        # Safety: clamp after fusion to prevent explosion
        node_features = node_features.clamp(-10, 10)
        
        # Apply UDAM
        node_embeddings, deviation = self.udam(node_features, edge_index)
        
        return node_embeddings, deviation
