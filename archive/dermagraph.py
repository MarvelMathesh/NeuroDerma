"""
DermaGraph: Full Model Architecture
====================================

Combines visual backbone, graph encoder, and concept bottleneck
into a unified end-to-end model for skin lesion analysis.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any

from dermagraph.config.config import DermaGraphConfig
from dermagraph.models.backbone import DermaBackbone
from dermagraph.models.graph_attention import GraphEncoder
from dermagraph.models.concept_head import ConceptBottleneck, SimpleClassificationHead


class DermaGraph(nn.Module):
    """
    DermaGraph: Hierarchical Multi-Instance Graph Learning for Skin Lesion Analysis.
    
    Architecture:
    1. Visual Backbone (EVA02 + LoRA): Extracts lesion features
    2. Graph Encoder (UDAM): Models patient context via graph attention
    3. Concept Bottleneck: Provides interpretable predictions
    
    Key innovations:
    - Patient-level graph construction with spatial & semantic edges
    - Ugly Duckling Attention for outlier detection
    - Neuro-symbolic reasoning through clinical concepts
    """
    
    def __init__(self, config: DermaGraphConfig, metadata_dim: int = 155):
        super().__init__()
        
        self.config = config
        self.metadata_dim = metadata_dim
        
        # Visual backbone
        self.backbone = DermaBackbone(
            model_name=config.backbone.model_name,
            pretrained=config.backbone.pretrained,
            use_lora=config.backbone.use_lora,
            lora_rank=config.backbone.lora_rank,
            lora_alpha=config.backbone.lora_alpha,
            lora_dropout=config.backbone.lora_dropout,
            pooling=config.backbone.pooling,
            gem_p=config.backbone.gem_p,
            embed_dim=config.backbone.embed_dim,
            use_multi_dropout=config.backbone.use_multi_dropout,
            num_dropouts=config.backbone.num_dropouts,
            dropout_rate=config.backbone.dropout_rate,
            gradient_checkpointing=config.training.gradient_checkpointing,
        )
        
        # Metadata projection
        self.metadata_proj = nn.Sequential(
            nn.Linear(metadata_dim, config.graph.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        # Graph encoder
        self.graph_encoder = GraphEncoder(
            visual_dim=config.backbone.embed_dim,
            metadata_dim=config.graph.hidden_dim,
            pos_dim=3,
            pos_embed_dim=config.graph.pos_encoding_dim,
            hidden_dim=config.graph.hidden_dim,
            out_dim=config.graph.deviation_dim,
            num_heads=config.graph.num_heads,
            num_layers=config.graph.num_layers,
            dropout=config.graph.attention_dropout,
        )
        
        # Concept bottleneck head
        self.concept_head = ConceptBottleneck(
            in_dim=config.graph.deviation_dim,
            deviation_dim=config.graph.deviation_dim,
            hidden_dim=64,
            logic_type=config.concept.logic_type,
            use_concept_supervision=config.concept.use_concept_supervision,
        )
        
        # Alternative simple head for ablation
        self.simple_head = SimpleClassificationHead(
            in_dim=config.graph.deviation_dim * 2,
            hidden_dim=128,
        )
        
        # Mode flag
        self.use_concept_bottleneck = True
    
    def forward(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for a single patient graph.
        
        Args:
            images: (N, C, H, W) lesion images
            metadata: (N, D_meta) processed metadata features
            positions: (N, 3) 3D TBP coordinates
            edge_index: (2, E) graph edges
            
        Returns:
            Dictionary containing:
            - predictions: (N,) malignancy probabilities
            - concepts: Dictionary of concept activations
            - embeddings: (N, D) node embeddings
            - deviation: (N, D) deviation vectors
        """
        # Extract visual features
        visual_features = self.backbone(images)  # (N, embed_dim)
        
        # Project metadata
        meta_features = self.metadata_proj(metadata)  # (N, hidden_dim)
        
        # Graph encoding with UDAM
        node_embeddings, deviation = self.graph_encoder(
            visual_features=visual_features,
            metadata=meta_features,
            positions=positions,
            edge_index=edge_index,
        )
        
        # Prediction head
        if self.use_concept_bottleneck:
            predictions, concepts = self.concept_head(node_embeddings, deviation)
        else:
            combined = torch.cat([node_embeddings, deviation], dim=-1)
            predictions = self.simple_head(combined)
            concepts = {}
        
        return {
            "predictions": predictions,
            "concepts": concepts,
            "embeddings": node_embeddings,
            "deviation": deviation,
        }
    
    def forward_batch(
        self,
        batch: Dict[str, Any],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for batched patient data.
        
        Since patients have variable numbers of lesions, we process
        each patient individually and aggregate results.
        
        Args:
            batch: Dictionary from patient_collate_fn
            device: Target device
            
        Returns:
            Aggregated outputs for all patients
        """
        all_predictions = []
        all_targets = []
        all_concepts = {name: [] for name in ConceptBottleneck.CONCEPT_NAMES}
        
        # Process each patient
        for i in range(len(batch["images"])):
            images = batch["images"][i].to(device)
            metadata = batch["metadata"][i].to(device)
            positions = batch["positions"][i].to(device)
            edge_index = batch["edge_index"][i].to(device)
            targets = batch["targets"][i].to(device)
            
            # Forward pass
            outputs = self.forward(images, metadata, positions, edge_index)
            
            all_predictions.append(outputs["predictions"])
            all_targets.append(targets)
            
            # Collect concepts
            for name, value in outputs["concepts"].items():
                all_concepts[name].append(value)
        
        # Concatenate all results
        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        
        concepts = {}
        for name, values in all_concepts.items():
            if values:
                concepts[name] = torch.cat(values)
        
        return {
            "predictions": predictions,
            "targets": targets,
            "concepts": concepts,
        }
    
    def forward_cached(
        self,
        features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass using pre-computed backbone features.
        
        This is 10-20x faster than forward() since it skips the backbone.
        
        Args:
            features: (N, embed_dim) pre-computed backbone features
            metadata: (N, D_meta) processed metadata features
            positions: (N, 3) 3D TBP coordinates
            edge_index: (2, E) graph edges
            
        Returns:
            Same output structure as forward()
        """
        # Use pre-computed features directly (skip backbone!)
        visual_features = features
        
        # Project metadata (same as in forward())
        meta_features = self.metadata_proj(metadata)  # (N, hidden_dim)
        
        # Graph encoding
        node_embeddings, deviation = self.graph_encoder(
            visual_features,
            meta_features,  # Use projected metadata
            positions,
            edge_index,
        )
        
        # Prediction head
        if self.use_concept_bottleneck:
            predictions, concepts = self.concept_head(node_embeddings, deviation)
        else:
            combined = torch.cat([node_embeddings, deviation], dim=-1)
            predictions = self.simple_head(combined)
            concepts = {}
        
        return {
            "predictions": predictions,
            "concepts": concepts,
            "embeddings": node_embeddings,
            "deviation": deviation,
        }
    
    def forward_batch_cached(
        self,
        batch: Dict[str, Any],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for batched data using pre-computed features.
        
        This is 10-20x faster than forward_batch().
        
        Args:
            batch: Dictionary from cached_collate_fn (contains "features" instead of "images")
            device: Target device
            
        Returns:
            Aggregated outputs for all patients
        """
        all_predictions = []
        all_targets = []
        all_concepts = {name: [] for name in ConceptBottleneck.CONCEPT_NAMES}
        
        # Process each patient
        for i in range(len(batch["features"])):
            features = batch["features"][i].to(device)
            metadata = batch["metadata"][i].to(device)
            positions = batch["positions"][i].to(device)
            edge_index = batch["edge_index"][i].to(device)
            targets = batch["targets"][i].to(device)
            
            # Forward pass with cached features
            outputs = self.forward_cached(features, metadata, positions, edge_index)
            
            all_predictions.append(outputs["predictions"])
            all_targets.append(targets)
            
            # Collect concepts
            for name, value in outputs["concepts"].items():
                all_concepts[name].append(value)
        
        # Concatenate all results
        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        
        concepts = {}
        for name, values in all_concepts.items():
            if values:
                concepts[name] = torch.cat(values)
        
        return {
            "predictions": predictions,
            "targets": targets,
            "concepts": concepts,
        }
    
    def set_mode(self, use_concept_bottleneck: bool):
        """Switch between concept bottleneck and simple head."""
        self.use_concept_bottleneck = use_concept_bottleneck
    
    def freeze_backbone(self):
        """Freeze visual backbone for transfer learning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze visual backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def print_model_summary(self):
        """Print model summary with parameter counts."""
        print("=" * 50)
        print("DermaGraph Model Summary")
        print("=" * 50)
        
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        
        graph_params = sum(p.numel() for p in self.graph_encoder.parameters())
        concept_params = sum(p.numel() for p in self.concept_head.parameters())
        
        total = self.get_trainable_params()
        
        print(f"Backbone: {backbone_trainable:,} / {backbone_params:,} trainable")
        print(f"Graph Encoder: {graph_params:,}")
        print(f"Concept Head: {concept_params:,}")
        print(f"Total Trainable: {total:,}")
        print("=" * 50)


class DermaGraphLightning:
    """
    PyTorch Lightning wrapper for DermaGraph (placeholder).
    
    For full training pipeline, see training/trainer.py
    """
    pass
