"""
Visual Backbone with LoRA Adaptation
=====================================

Implements EVA02-Small backbone with Low-Rank Adaptation (LoRA)
for efficient domain-specific fine-tuning. Includes GeM pooling
and multi-dropout ensemble head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Optional, List
from peft import LoraConfig, get_peft_model


class GeM(nn.Module):
    """
    Generalized Mean Pooling (GeM).
    
    Learnable pooling that interpolates between average and max pooling.
    p=1: average pooling
    p=inf: max pooling
    p=3: default, often works well empirically
    
    Shown to outperform average pooling for fine-grained image classification.
    """
    
    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p) if learnable else p
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) feature maps
            
        Returns:
            (B, C) pooled features
        """
        return self.gem(x, p=self.p, eps=self.eps)
    
    def gem(self, x: torch.Tensor, p: float = 3.0, eps: float = 1e-6) -> torch.Tensor:
        return F.avg_pool2d(
            x.clamp(min=eps).pow(p),
            (x.size(-2), x.size(-1))
        ).pow(1.0 / p).flatten(1)
    
    def __repr__(self):
        p_val = self.p.item() if isinstance(self.p, nn.Parameter) else self.p
        return f"{self.__class__.__name__}(p={p_val:.4f}, eps={self.eps})"


class MultiDropout(nn.Module):
    """
    Multi-Dropout Ensemble for robust predictions.
    
    Averages predictions from multiple dropout masks, reducing variance
    and improving generalization through implicit model ensembling.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_dropouts: int = 5,
        dropout_rate: float = 0.5,
    ):
        super().__init__()
        self.dropouts = nn.ModuleList([
            nn.Dropout(dropout_rate) for _ in range(num_dropouts)
        ])
        self.linear = nn.Linear(in_features, out_features)
        self.num_dropouts = num_dropouts
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_features) input features
            
        Returns:
            (B, out_features) averaged predictions
        """
        if self.training:
            outputs = [self.linear(dropout(x)) for dropout in self.dropouts]
            return torch.mean(torch.stack(outputs), dim=0)
        else:
            # No dropout during inference
            return self.linear(x)


class DermaBackbone(nn.Module):
    """
    Visual backbone for skin lesion feature extraction.
    
    Architecture:
    1. EVA02-Small pretrained backbone (MIM on ImageNet-22k)
    2. LoRA adapters for efficient fine-tuning
    3. GeM pooling for robust aggregation
    4. Multi-dropout projection head
    
    Memory optimizations:
    - Gradient checkpointing support
    - Mixed precision compatible
    """
    
    SUPPORTED_BACKBONES = [
        "eva02_small_patch14_336.mim_in22k_ft_in1k",
        "eva02_tiny_patch14_336.mim_in22k_ft_in1k",
        "convnextv2_nano.fcmae_ft_in22k_in1k",
        "vit_small_patch16_224.augreg_in21k_ft_in1k",
        "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        "edgenext_base.in21k_ft_in1k",
    ]
    
    def __init__(
        self,
        model_name: str = "eva02_small_patch14_336.mim_in22k_ft_in1k",
        pretrained: bool = True,
        use_lora: bool = True,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        lora_target_modules: Optional[List[str]] = None,
        pooling: str = "gem",
        gem_p: float = 3.0,
        embed_dim: int = 384,
        use_multi_dropout: bool = True,
        num_dropouts: int = 5,
        dropout_rate: float = 0.5,
        gradient_checkpointing: bool = True,
    ):
        """
        Args:
            model_name: timm model name
            pretrained: Load pretrained weights
            use_lora: Apply LoRA adapters
            lora_rank: LoRA rank
            lora_alpha: LoRA alpha scaling
            lora_dropout: LoRA dropout rate
            lora_target_modules: Modules to apply LoRA
            pooling: Pooling type ("gem", "avg", "max")
            gem_p: GeM power parameter
            embed_dim: Output embedding dimension
            use_multi_dropout: Use multi-dropout ensemble
            num_dropouts: Number of dropout heads
            dropout_rate: Dropout probability
            gradient_checkpointing: Enable gradient checkpointing
        """
        super().__init__()
        
        self.model_name = model_name
        self.embed_dim = embed_dim
        self.use_multi_dropout = use_multi_dropout
        
        # Create backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
        )
        
        # Get backbone output dimension
        self.backbone_dim = self._get_backbone_dim()
        
        # Apply LoRA if enabled
        if use_lora:
            self._apply_lora(
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_modules=lora_target_modules,
            )
        
        # Enable gradient checkpointing
        if gradient_checkpointing and hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(enable=True)
        
        # Pooling layer
        if pooling == "gem":
            self.pooling = GeM(p=gem_p)
        elif pooling == "avg":
            self.pooling = nn.AdaptiveAvgPool2d((1, 1))
        elif pooling == "max":
            self.pooling = nn.AdaptiveMaxPool2d((1, 1))
        else:
            self.pooling = nn.Identity()
        
        # Projection head
        if use_multi_dropout:
            self.projection = nn.Sequential(
                nn.Linear(self.backbone_dim, embed_dim),
                nn.ReLU(inplace=True),
            )
            self.head = MultiDropout(
                embed_dim, embed_dim,
                num_dropouts=num_dropouts,
                dropout_rate=dropout_rate,
            )
        else:
            self.projection = nn.Sequential(
                nn.Linear(self.backbone_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(embed_dim, embed_dim),
            )
            self.head = nn.Identity()
    
    def _get_backbone_dim(self) -> int:
        """Determine backbone output dimension."""
        # Check common attribute names
        if hasattr(self.backbone, 'num_features'):
            return self.backbone.num_features
        elif hasattr(self.backbone, 'embed_dim'):
            return self.backbone.embed_dim
        elif hasattr(self.backbone, 'head'):
            if hasattr(self.backbone.head, 'in_features'):
                return self.backbone.head.in_features
        
        # Fallback: run forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 336, 336)
            out = self.backbone(dummy)
            if isinstance(out, torch.Tensor):
                return out.shape[-1]
        
        raise ValueError(f"Cannot determine backbone dimension for {self.model_name}")
    
    def _apply_lora(
        self,
        rank: int,
        alpha: int,
        dropout: float,
        target_modules: Optional[List[str]],
    ):
        """Apply LoRA adapters to backbone."""
        if target_modules is None:
            # Default targets for ViT-based models
            if "eva" in self.model_name or "vit" in self.model_name:
                target_modules = ["qkv", "proj"]
            elif "convnext" in self.model_name:
                target_modules = ["pwconv1", "pwconv2"]
            else:
                target_modules = ["qkv"]
        
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
        )
        
        self.backbone = get_peft_model(self.backbone, lora_config)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract visual features.
        
        Args:
            x: (B, C, H, W) input images
            
        Returns:
            (B, embed_dim) feature embeddings
        """
        # Backbone forward
        features = self.backbone(x)
        
        # Handle different output formats
        if len(features.shape) == 4:
            # (B, C, H, W) - needs pooling
            features = self.pooling(features)
            if len(features.shape) == 4:
                features = features.flatten(1)
        elif len(features.shape) == 3:
            # (B, N, C) - ViT tokens, take CLS or mean
            features = features[:, 0]  # CLS token
        
        # Projection and head
        features = self.projection(features)
        features = self.head(features)
        
        # CRITICAL: Replace NaN/Inf to prevent propagation through the model
        features = torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return features
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def print_trainable_ratio(self):
        """Print trainable vs total parameters."""
        trainable = self.get_trainable_params()
        total = self.get_total_params()
        print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
