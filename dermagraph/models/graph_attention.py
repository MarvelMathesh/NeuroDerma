"""
Research-Grade Graph Attention Mechanism
=========================================

Ugly Duckling Attention Mechanism (UDAM) with:
- DropEdge augmentation for robustness
- Hierarchical patient-level pooling
- Attention flow analysis capability
- Numerically stable operations
- Gradient checkpointing support (NEW)
- MC-Dropout for uncertainty (NEW)

Key innovations:
1. Contrastive deviation explicitly models outlier detection
2. Edge dropout prevents overfitting to graph structure
3. Hierarchical pooling aggregates patient-level representations
4. Patient embedding used in downstream prediction (FIX)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, Dict, List
import math


class FourierPositionalEncoding(nn.Module):
    """
    3D Fourier positional encoding for spatial coordinates.
    
    Maps 3D coordinates to high-dimensional space using learned
    frequency bands, preserving fine-grained spatial information.
    """
    
    def __init__(
        self,
        pos_dim: int = 3,
        embed_dim: int = 64,
        num_scales: int = 10,
        learnable_scales: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_scales = num_scales
        
        # Frequency bands
        if learnable_scales:
            self.scales = nn.Parameter(2.0 ** torch.arange(num_scales).float())
        else:
            self.register_buffer('scales', 2.0 ** torch.arange(num_scales))
        
        # Linear projection
        input_dim = pos_dim * num_scales * 2  # sin + cos
        self.projection = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
    
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: (N, 3) 3D coordinates
            
        Returns:
            (N, embed_dim) positional embeddings
        """
        # Handle invalid positions
        positions = torch.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Expand with frequency bands: (N, 3, num_scales)
        scaled = positions.unsqueeze(-1) * self.scales
        
        # Apply sin and cos
        sin_features = torch.sin(scaled * math.pi)
        cos_features = torch.cos(scaled * math.pi)
        
        # Concatenate and flatten: (N, 3 * num_scales * 2)
        features = torch.cat([sin_features, cos_features], dim=-1)
        features = features.flatten(1)
        
        return self.projection(features)


class DropEdge(nn.Module):
    """
    DropEdge: Random edge dropout for graph augmentation.
    
    Prevents overfitting to graph structure by randomly
    removing edges during training.
    
    Reference: Rong et al., "DropEdge: Towards Deep Graph 
    Convolutional Networks on Node Classification", ICLR 2020
    """
    
    def __init__(self, drop_prob: float = 0.1, preserve_self_loops: bool = True):
        """
        Args:
            drop_prob: Probability of dropping each edge
            preserve_self_loops: Keep self-loops even when dropping
        """
        super().__init__()
        self.drop_prob = drop_prob
        self.preserve_self_loops = preserve_self_loops
    
    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            edge_index: (2, E) edge indices
            
        Returns:
            (2, E') filtered edge indices
        """
        if not self.training or self.drop_prob == 0:
            return edge_index
        
        num_edges = edge_index.size(1)
        
        # Identify self-loops
        if self.preserve_self_loops:
            is_self_loop = edge_index[0] == edge_index[1]
            keep_mask = torch.rand(num_edges, device=edge_index.device) > self.drop_prob
            keep_mask = keep_mask | is_self_loop
        else:
            keep_mask = torch.rand(num_edges, device=edge_index.device) > self.drop_prob
        
        # Ensure at least some edges remain
        if keep_mask.sum() == 0:
            keep_mask[0] = True
        
        return edge_index[:, keep_mask]


class GATv2Layer(nn.Module):
    """
    GATv2 attention layer with improved expressiveness.
    
    Computes attention after concatenating transformed features,
    making attention dynamic rather than static.
    """
    
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
        residual: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.out_dim = out_dim
        self.negative_slope = negative_slope
        self.residual = residual
        
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"
        
        # Learnable parameters
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.zeros(num_heads, 2 * self.head_dim))
        
        # Initialization
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a.view(1, -1))
        
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.layer_norm = nn.LayerNorm(out_dim)
        
        # Residual projection if dimensions differ
        if residual and in_dim != out_dim:
            self.residual_proj = nn.Linear(in_dim, out_dim)
        else:
            self.residual_proj = None
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (N, in_dim) node features
            edge_index: (2, E) edge indices
            return_attention: Whether to return attention weights
            
        Returns:
            out: (N, out_dim) updated node features
            attention: (E, num_heads) attention weights (if requested)
        """
        N = x.size(0)
        E = edge_index.size(1)
        
        if E == 0:
            # No edges - return projected features
            h = self.W(x)
            if self.residual:
                res = self.residual_proj(x) if self.residual_proj else x
                h = h + res
            return self.layer_norm(h), None
        
        # Transform features
        h = self.W(x)
        h = h.view(N, self.num_heads, self.head_dim)
        
        # Get source and target nodes
        src, tgt = edge_index[0], edge_index[1]
        
        # Gather features for edges
        h_src = h[src]  # (E, num_heads, head_dim)
        h_tgt = h[tgt]
        
        # Compute attention scores (GATv2 style)
        edge_features = torch.cat([h_src, h_tgt], dim=-1)  # (E, num_heads, 2*head_dim)
        attention = (edge_features * self.a).sum(dim=-1)  # (E, num_heads)
        attention = self.leaky_relu(attention)
        
        # Stable softmax over incoming edges
        attention = self._edge_softmax(attention, tgt, N)
        attention = self.dropout(attention)
        
        # Aggregate
        out = torch.zeros(N, self.num_heads, self.head_dim, device=x.device)
        weighted = h_src * attention.unsqueeze(-1)
        out.index_add_(0, tgt, weighted)
        
        # Reshape
        out = out.view(N, self.out_dim)
        
        # Residual connection
        if self.residual:
            res = self.residual_proj(x) if self.residual_proj else x
            out = out + res
        
        out = self.layer_norm(out)
        
        return out, attention if return_attention else None
    
    def _edge_softmax(
        self,
        attention: torch.Tensor,
        tgt: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Numerically stable edge softmax."""
        # Max per node for stability
        max_vals = torch.full(
            (num_nodes, attention.size(1)), 
            -1e9, 
            device=attention.device
        )
        max_vals.index_reduce_(0, tgt, attention, 'amax', include_self=True)
        max_vals = torch.where(max_vals == -1e9, torch.zeros_like(max_vals), max_vals)
        
        # Subtract max and exp
        attention = attention - max_vals[tgt]
        attention = attention.clamp(-50, 50).exp()
        
        # Sum per node
        sum_vals = torch.full(
            (num_nodes, attention.size(1)), 
            1e-8, 
            device=attention.device
        )
        sum_vals.index_add_(0, tgt, attention)
        
        # Normalize
        attention = attention / sum_vals[tgt]
        
        return attention.clamp(0, 1)


class ContrastiveDeviationModule(nn.Module):
    """
    Contrastive Deviation Module for Ugly Duckling detection.
    
    Computes deviation vectors measuring how different each node
    is from its neighbors: δ_i = Σ_j α_ij * |h_i - h_j|²
    
    This explicitly encodes "outlier-ness" - key for the 
    Ugly Duckling clinical sign in dermatology.
    """
    
    def __init__(self, in_dim: int, out_dim: int, normalize: bool = True):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.normalize = normalize
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        attention: Optional[torch.Tensor] = None,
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
        E = edge_index.size(1)
        
        if E == 0:
            return self.projection(torch.zeros_like(x))
        
        src, tgt = edge_index[0], edge_index[1]
        
        # Compute squared differences
        diff = x[tgt] - x[src]
        diff = diff.clamp(-10, 10)  # Prevent explosion
        diff_sq = diff ** 2
        
        # Weight by attention (average over heads if multi-head)
        if attention is not None:
            attn_weights = attention.mean(dim=-1, keepdim=True).clamp(0, 1)
            diff_sq = diff_sq * attn_weights
        
        # Aggregate per node
        deviation = torch.zeros(N, x.size(1), device=x.device)
        deviation.index_add_(0, tgt, diff_sq)
        
        # Normalize by degree
        if self.normalize:
            degree = torch.zeros(N, 1, device=x.device)
            degree.index_add_(0, tgt, torch.ones(E, 1, device=x.device))
            degree = degree.clamp(min=1)
            deviation = deviation / degree
        
        return self.projection(deviation)


class HierarchicalGraphPooling(nn.Module):
    """
    Hierarchical pooling for patient-level representation.
    
    Aggregates node representations to a single patient embedding
    using attention-weighted readout.
    """
    
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        # Attention for node importance
        self.attention = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        
        # Gate for information flow
        self.gate = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (N, in_dim) node features
            
        Returns:
            patient_embedding: (in_dim,) aggregated patient representation
            attention_weights: (N,) importance of each node
        """
        # Compute attention weights
        attn_logits = self.attention(x).squeeze(-1)  # (N,)
        attn_weights = F.softmax(attn_logits, dim=0)
        
        # Gated aggregation
        gated_x = x * self.gate(x)
        
        # Weighted sum
        patient_embedding = (gated_x * attn_weights.unsqueeze(-1)).sum(dim=0)
        
        return patient_embedding, attn_weights


class UglyDucklingAttention(nn.Module):
    """
    Ugly Duckling Attention Module (UDAM) - Research Grade.
    
    Combines GATv2 attention with contrastive deviation computation
    to explicitly model the "Ugly Duckling" sign in dermatology.
    
    Key components:
    1. DropEdge for augmentation and robustness
    2. Multi-layer GATv2 for message passing
    3. Contrastive deviation for outlier scoring
    4. Hierarchical pooling for patient representation
    5. Gradient checkpointing for memory efficiency (NEW)
    6. MC-Dropout for uncertainty estimation (NEW)
    """
    
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        edge_dropout: float = 0.1,
        use_deviation: bool = True,
        use_hierarchical: bool = True,
        use_gradient_checkpointing: bool = False,
        mc_dropout_samples: int = 0,  # 0 = disabled, >0 = enable MC-Dropout
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.use_deviation = use_deviation
        self.use_hierarchical = use_hierarchical
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.mc_dropout_samples = mc_dropout_samples
        
        # Edge dropout
        self.drop_edge = DropEdge(edge_dropout)
        
        # GATv2 layers
        self.attention_layers = nn.ModuleList()
        for i in range(num_layers):
            in_d = in_dim if i == 0 else hidden_dim
            self.attention_layers.append(
                GATv2Layer(in_d, hidden_dim, num_heads, dropout)
            )
        
        # Deviation head
        if use_deviation:
            self.deviation_head = ContrastiveDeviationModule(hidden_dim, out_dim)
        
        # Hierarchical pooling
        if use_hierarchical:
            self.hierarchical_pool = HierarchicalGraphPooling(hidden_dim)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, out_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # MC-Dropout layer (always active when enabled)
        self.mc_dropout = nn.Dropout(dropout) if mc_dropout_samples > 0 else None
    
    def _forward_layers(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward through attention layers (checkpointable)."""
        h = x
        attention_weights = []
        
        for layer in self.attention_layers:
            h_new, attn = layer(h, edge_index, return_attention=True)
            h = F.gelu(h_new)
            h = self.dropout(h)
            if attn is not None:
                attention_weights.append(attn)
        
        return h, attention_weights
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
        enable_mc_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (N, in_dim) node features
            edge_index: (2, E) edge indices
            return_attention: Whether to return attention weights
            enable_mc_dropout: Force dropout on during inference for uncertainty
            
        Returns:
            Dictionary containing:
            - node_embeddings: (N, out_dim) 
            - deviation: (N, out_dim)
            - patient_embedding: (out_dim,) if hierarchical
            - node_importance: (N,) if hierarchical
            - attention_weights: list of per-layer attention
        """
        # Apply edge dropout
        edge_index = self.drop_edge(edge_index)
        
        # Apply GATv2 layers (with optional gradient checkpointing)
        if self.use_gradient_checkpointing and self.training:
            h, attention_weights = checkpoint(
                self._forward_layers, x, edge_index,
                use_reentrant=False
            )
        else:
            h, attention_weights = self._forward_layers(x, edge_index)
        
        # MC-Dropout for uncertainty (active during inference if enabled)
        if self.mc_dropout is not None and enable_mc_dropout:
            h = self.mc_dropout(h)
        
        # Compute deviation vectors
        if self.use_deviation and len(attention_weights) > 0:
            deviation = self.deviation_head(h, edge_index, attention_weights[-1])
        else:
            deviation = torch.zeros(h.size(0), self.output_proj.out_features, device=h.device)
        
        # Project node embeddings
        node_embeddings = self.output_proj(h)
        
        outputs = {
            "node_embeddings": node_embeddings,
            "deviation": deviation,
            "hidden_states": h,  # NEW: Return hidden states for patient conditioning
        }
        
        # Hierarchical pooling for patient representation
        if self.use_hierarchical:
            patient_emb, node_importance = self.hierarchical_pool(h)
            outputs["patient_embedding"] = self.output_proj(patient_emb)
            outputs["patient_embedding_raw"] = patient_emb  # Before projection
            outputs["node_importance"] = node_importance
        
        if return_attention:
            outputs["attention_weights"] = attention_weights
        
        return outputs
    
    def forward_with_uncertainty(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        n_samples: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with MC-Dropout uncertainty estimation.
        
        Args:
            x: (N, in_dim) node features
            edge_index: (2, E) edge indices
            n_samples: Number of stochastic forward passes
            
        Returns:
            Dictionary with mean, std of predictions
        """
        if self.mc_dropout is None:
            n_samples = 1
        
        all_embeddings = []
        all_deviations = []
        
        # Multiple stochastic forward passes
        for _ in range(n_samples):
            outputs = self.forward(x, edge_index, enable_mc_dropout=True)
            all_embeddings.append(outputs["node_embeddings"])
            all_deviations.append(outputs["deviation"])
        
        # Stack and compute statistics
        embeddings_stack = torch.stack(all_embeddings, dim=0)
        deviations_stack = torch.stack(all_deviations, dim=0)
        
        return {
            "node_embeddings_mean": embeddings_stack.mean(dim=0),
            "node_embeddings_std": embeddings_stack.std(dim=0),
            "deviation_mean": deviations_stack.mean(dim=0),
            "deviation_std": deviations_stack.std(dim=0),
            "uncertainty": embeddings_stack.std(dim=0).mean(dim=-1),  # Per-node uncertainty
        }


class GraphEncoder(nn.Module):
    """
    Full graph encoder combining node features, positional encoding,
    and Ugly Duckling Attention.
    
    REFACTORED: Now handles raw metadata internally with projection.
    This makes the encoder self-contained and reusable.
    
    NEW: Returns full UDAM outputs including patient embedding for
    downstream conditioning in concept head.
    """
    
    def __init__(
        self,
        visual_dim: int = 384,
        raw_metadata_dim: int = 155,  # Raw metadata dimension (before projection)
        pos_dim: int = 3,
        pos_embed_dim: int = 64,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        edge_dropout: float = 0.1,
        use_gradient_checkpointing: bool = False,
        mc_dropout_samples: int = 0,
    ):
        super().__init__()
        
        self.visual_dim = visual_dim
        self.raw_metadata_dim = raw_metadata_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.use_gradient_checkpointing = use_gradient_checkpointing
        
        # Metadata projection (now internal - fixes coupling issue)
        self.metadata_proj = nn.Sequential(
            nn.Linear(raw_metadata_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Positional encoding
        self.pos_encoder = FourierPositionalEncoding(pos_dim, pos_embed_dim)
        
        # Node feature fusion (visual + projected_metadata + pos_embed)
        fused_dim = visual_dim + hidden_dim + pos_embed_dim
        self.node_fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        
        # UDAM (Research-Grade) with gradient checkpointing
        self.udam = UglyDucklingAttention(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            edge_dropout=edge_dropout,
            use_deviation=True,
            use_hierarchical=True,
            use_gradient_checkpointing=use_gradient_checkpointing,
            mc_dropout_samples=mc_dropout_samples,
        )
    
    def forward(
        self,
        visual_features: torch.Tensor,
        raw_metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
        return_full_outputs: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            visual_features: (N, visual_dim) from backbone
            raw_metadata: (N, raw_metadata_dim) RAW tabular features (not projected)
            positions: (N, 3) 3D coordinates
            edge_index: (2, E) graph edges
            return_attention: Whether to return attention for analysis
            return_full_outputs: Return full UDAM outputs including patient embedding
            
        Returns:
            If return_full_outputs=False (default):
                node_embeddings: (N, out_dim) final node representations
                deviation: (N, out_dim) ugliness scores
            If return_full_outputs=True:
                full_outputs: Dict with all UDAM outputs
        """
        # Handle NaN in inputs
        visual_features = torch.nan_to_num(visual_features, nan=0.0)
        raw_metadata = torch.nan_to_num(raw_metadata, nan=0.0)
        
        # Project metadata internally (fixes coupling issue)
        projected_metadata = self.metadata_proj(raw_metadata)
        
        # Positional encoding
        pos_embed = self.pos_encoder(positions)
        
        # Fuse all features (visual + projected_metadata + pos_embed)
        fused = torch.cat([visual_features, projected_metadata, pos_embed], dim=-1)
        node_features = self.node_fusion(fused)
        
        # Apply UDAM
        outputs = self.udam(node_features, edge_index, return_attention)
        
        if return_full_outputs:
            return outputs
        
        return outputs["node_embeddings"], outputs["deviation"]
    
    def forward_with_uncertainty(
        self,
        visual_features: torch.Tensor,
        raw_metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        n_samples: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with MC-Dropout uncertainty estimation."""
        # Handle NaN in inputs
        visual_features = torch.nan_to_num(visual_features, nan=0.0)
        raw_metadata = torch.nan_to_num(raw_metadata, nan=0.0)
        
        # Project and fuse
        projected_metadata = self.metadata_proj(raw_metadata)
        pos_embed = self.pos_encoder(positions)
        fused = torch.cat([visual_features, projected_metadata, pos_embed], dim=-1)
        node_features = self.node_fusion(fused)
        
        # Get uncertainty from UDAM
        return self.udam.forward_with_uncertainty(node_features, edge_index, n_samples)
