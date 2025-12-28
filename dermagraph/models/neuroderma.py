"""
NeuroDerma Model
================

Unified model architecture for dermoscopy image classification.

Architecture:
    1. Visual backbone (EVA02 with LoRA)
    2. Instance aggregation (ABMIL, TransMIL, CLAM, or Mean)
    3. MLP classifier
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Literal
from dataclasses import dataclass

from dermagraph.models.backbone import DermaBackbone
from dermagraph.models.abmil import ABMILAggregator
from dermagraph.models.transmil import TransMILAggregator
from dermagraph.models.clam import CLAMAggregator


@dataclass
class NeuroDermaConfig:
    """Configuration for NeuroDerma model."""
    
    # Backbone
    backbone_name: str = "eva02_large_patch14_448.mim_in22k_ft_in22k_in1k"
    backbone_pretrained: bool = True
    use_lora: bool = True
    lora_rank: int = 16
    embed_dim: int = 1024
    
    # Aggregation
    aggregator: Literal["abmil", "transmil", "clam", "mean"] = "abmil"
    hidden_dim: int = 256
    num_heads: int = 4
    dropout: float = 0.2
    
    # Classifier
    classifier_hidden: int = 256
    classifier_dropout: float = 0.3


class NeuroDerma(nn.Module):
    """
    NeuroDerma: Neural network for dermoscopy classification.
    
    Processes multiple lesion images from a single patient and
    aggregates them into a patient-level prediction.
    """
    
    def __init__(self, config: NeuroDermaConfig):
        """
        Args:
            config: Model configuration
        """
        super().__init__()
        self.config = config
        
        # Visual backbone
        self.backbone = DermaBackbone(
            model_name=config.backbone_name,
            pretrained=config.backbone_pretrained,
            use_lora=config.use_lora,
            lora_rank=config.lora_rank,
            embed_dim=config.embed_dim,
        )
        
        # Aggregator
        self.aggregator = self._build_aggregator(config)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.classifier_hidden),
            nn.GELU(),
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.classifier_hidden, 1),
        )
    
    def _build_aggregator(self, config: NeuroDermaConfig) -> nn.Module:
        """Build aggregation module based on config."""
        if config.aggregator == "abmil":
            return ABMILAggregator(
                embed_dim=config.embed_dim,
                hidden_dim=config.hidden_dim,
                num_heads=config.num_heads,
                dropout=config.dropout,
            )
        elif config.aggregator == "transmil":
            return TransMILAggregator(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                num_layers=2,
                dropout=config.dropout,
            )
        elif config.aggregator == "clam":
            return CLAMAggregator(
                embed_dim=config.embed_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            )
        elif config.aggregator == "mean":
            return MeanAggregator()
        else:
            raise ValueError(f"Unknown aggregator: {config.aggregator}")
    
    def forward(
        self,
        images: torch.Tensor,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for raw images.
        
        Args:
            images: (N, 3, H, W) batch of lesion images
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary with predictions and optional attention
        """
        # Extract features
        features = self.backbone(images)  # (N, embed_dim)
        
        # Aggregate
        bag_repr, attention = self.aggregator(features, return_attention=True)
        
        # Classify
        logits = self.classifier(bag_repr)  # (1,)
        predictions = torch.sigmoid(logits)
        
        outputs = {
            "predictions": predictions,
            "logits": logits,
            "features": features,
            "bag_representation": bag_repr,
        }
        
        if return_attention:
            outputs["attention"] = attention
        
        return outputs
    
    def forward_features(
        self,
        features: torch.Tensor,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for pre-extracted features.
        
        Args:
            features: (N, embed_dim) pre-computed instance features
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary with predictions and optional attention
        """
        # Aggregate
        bag_repr, attention = self.aggregator(features, return_attention=True)
        
        # Classify
        logits = self.classifier(bag_repr)
        predictions = torch.sigmoid(logits)
        
        outputs = {
            "predictions": predictions,
            "logits": logits,
            "bag_representation": bag_repr,
        }
        
        if return_attention:
            outputs["attention"] = attention
        
        return outputs
    
    def forward_batch(
        self,
        batch: Dict[str, Any],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for batched patient data.
        
        Args:
            batch: Dictionary with 'features', 'targets', etc.
            device: Target device
            
        Returns:
            Aggregated predictions and targets
        """
        all_predictions = []
        all_targets = []
        all_attentions = []
        
        features_list = batch["features"]
        targets_list = batch["targets"]
        
        for i in range(len(features_list)):
            features = features_list[i].to(device)
            targets = targets_list[i].to(device)
            
            outputs = self.forward_features(features, return_attention=True)
            
            # Patient-level prediction (same for all lesions)
            all_predictions.append(outputs["predictions"])
            
            # Patient-level target (max of lesion targets)
            patient_target = targets.max()
            all_targets.append(patient_target)
            
            if "attention" in outputs:
                all_attentions.append(outputs["attention"])
        
        return {
            "predictions": torch.stack(all_predictions).squeeze(-1),
            "targets": torch.stack(all_targets),
            "attentions": all_attentions if all_attentions else None,
        }


class MeanAggregator(nn.Module):
    """Simple mean pooling aggregator (baseline)."""
    
    def forward(
        self,
        instances: torch.Tensor,
        return_attention: bool = True,
    ):
        bag_repr = instances.mean(dim=0)
        attention = torch.ones(instances.shape[0], device=instances.device) / instances.shape[0]
        return bag_repr, attention if return_attention else None
