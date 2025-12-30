"""
DermaGraph: Research-Grade Model Architecture
==============================================

Combines visual backbone, graph encoder, and concept bottleneck
into a unified end-to-end model for skin lesion analysis.

Research-grade features:
- Pure concept bottleneck (no MLP bypass)
- Edge dropout for robustness
- Hierarchical patient pooling with embedding conditioning (NEW)
- Learnable temperature scheduling
- Orthogonality regularization for concepts (NEW)
- MC-Dropout uncertainty estimation (NEW)
- Gradient checkpointing support (NEW)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any

from dermagraph.config.config import DermaGraphConfig
from dermagraph.models.backbone import DermaBackbone
from dermagraph.models.graph_attention import GraphEncoder
from dermagraph.models.concept_head import PureConceptBottleneck


class DermaGraph(nn.Module):
    """
    DermaGraph: Hierarchical Multi-Instance Graph Learning for Skin Lesion Analysis.
    
    Research-Grade Architecture:
    1. Visual Backbone (EVA02 + LoRA): Extracts lesion features
    2. Graph Encoder (UDAM + DropEdge): Models patient context via graph attention
    3. Pure Concept Bottleneck: Provides fully interpretable predictions
    
    Key innovations:
    - Patient-level graph construction with spatial & semantic edges
    - Ugly Duckling Attention for outlier detection
    - Neuro-symbolic reasoning through clinical concepts
    - DropEdge augmentation for robustness
    - Hierarchical pooling for patient representation
    - Patient embedding conditioning in concept head (NEW)
    - Orthogonality loss for concept decorrelation (NEW)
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
        
        # Graph encoder with edge dropout and gradient checkpointing
        self.graph_encoder = GraphEncoder(
            visual_dim=config.backbone.embed_dim,
            raw_metadata_dim=metadata_dim,
            pos_dim=3,
            pos_embed_dim=config.graph.pos_encoding_dim,
            hidden_dim=config.graph.hidden_dim,
            out_dim=config.graph.deviation_dim,
            num_heads=config.graph.num_heads,
            num_layers=config.graph.num_layers,
            dropout=config.graph.attention_dropout,
            edge_dropout=config.graph.edge_dropout,
            use_gradient_checkpointing=config.training.gradient_checkpointing,
            mc_dropout_samples=getattr(config.graph, 'mc_dropout_samples', 0),
        )
        
        # Pure concept bottleneck head with patient conditioning
        self.concept_head = PureConceptBottleneck(
            in_dim=config.graph.deviation_dim,
            deviation_dim=config.graph.deviation_dim,
            hidden_dim=64,
            logic_type=config.concept.logic_type,
            dropout=0.1,
            use_residual_concepts=True,
            init_temperature=config.concept.init_temperature,
            min_temperature=config.concept.min_temperature,
            max_temperature=config.concept.max_temperature,
            temperature_schedule=config.concept.temperature_schedule,
            use_patient_context=True,  # NEW: Enable patient embedding conditioning
            patient_dim=config.graph.hidden_dim,  # Use graph hidden_dim
            concept_names=getattr(config.concept, 'concept_names', None),
        )
        self.use_concept_bottleneck = config.concept.pure_concept_mode
    
    def forward(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        concept_interventions: Optional[Dict[str, torch.Tensor]] = None,
        return_orthogonality_loss: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for a single patient graph.
        
        Args:
            images: (N, C, H, W) lesion images
            metadata: (N, D_meta) processed metadata features
            positions: (N, 3) 3D TBP coordinates
            edge_index: (2, E) graph edges
            concept_interventions: Optional dict to override concept values
            return_orthogonality_loss: Return concept orthogonality loss
            
        Returns:
            Dictionary containing:
            - predictions: (N,) malignancy probabilities
            - concepts: Dictionary of concept activations
            - embeddings: (N, D) node embeddings
            - deviation: (N, D) deviation vectors
            - patient_embedding: (D,) patient-level representation
            - (optional) orthogonality_loss: Concept decorrelation loss
        """
        # Extract visual features
        visual_features = self.backbone(images)
        
        # Graph encoding with UDAM - get FULL outputs including patient embedding
        graph_outputs = self.graph_encoder(
            visual_features=visual_features,
            raw_metadata=metadata,
            positions=positions,
            edge_index=edge_index,
            return_full_outputs=True,
        )
        
        node_embeddings = graph_outputs["node_embeddings"]
        deviation = graph_outputs["deviation"]
        patient_embedding = graph_outputs.get("patient_embedding_raw")  # Raw for conditioning
        
        # Pure concept bottleneck prediction with patient conditioning
        if return_orthogonality_loss:
            predictions, concepts, ortho_loss = self.concept_head(
                node_embeddings, deviation, concept_interventions,
                patient_embedding=patient_embedding,
                return_orthogonality_loss=True,
            )
        else:
            predictions, concepts = self.concept_head(
                node_embeddings, deviation, concept_interventions,
                patient_embedding=patient_embedding,
            )
            ortho_loss = None
        
        result = {
            "predictions": predictions,
            "concepts": concepts,
            "embeddings": node_embeddings,
            "deviation": deviation,
            "patient_embedding": graph_outputs.get("patient_embedding"),
            "node_importance": graph_outputs.get("node_importance"),
        }
        
        if ortho_loss is not None:
            result["orthogonality_loss"] = ortho_loss
        
        return result
    
    def forward_batch(
        self,
        batch: Dict[str, Any],
        device: torch.device,
        return_orthogonality_loss: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for batched patient data.
        
        Since patients have variable numbers of lesions, we process
        each patient individually and aggregate results.
        """
        all_predictions = []
        all_targets = []
        all_concepts = {name: [] for name in PureConceptBottleneck.CONCEPT_NAMES}
        all_ortho_losses = []
        
        for i in range(len(batch["images"])):
            images = batch["images"][i].to(device)
            metadata = batch["metadata"][i].to(device)
            positions = batch["positions"][i].to(device)
            edge_index = batch["edge_index"][i].to(device)
            targets = batch["targets"][i].to(device)
            
            outputs = self.forward(
                images, metadata, positions, edge_index,
                return_orthogonality_loss=return_orthogonality_loss,
            )
            
            all_predictions.append(outputs["predictions"])
            all_targets.append(targets)
            
            for name, value in outputs["concepts"].items():
                all_concepts[name].append(value)
            
            if return_orthogonality_loss and "orthogonality_loss" in outputs:
                all_ortho_losses.append(outputs["orthogonality_loss"])
        
        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        
        concepts = {}
        for name, values in all_concepts.items():
            if values:
                concepts[name] = torch.cat(values)
        
        result = {
            "predictions": predictions,
            "targets": targets,
            "concepts": concepts,
        }
        
        if all_ortho_losses:
            result["orthogonality_loss"] = torch.stack(all_ortho_losses).mean()
        
        return result
    
    def forward_cached(
        self,
        features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        concept_interventions: Optional[Dict[str, torch.Tensor]] = None,
        return_orthogonality_loss: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass using pre-computed backbone features.
        
        10-20x faster than forward() since it skips the backbone.
        """
        # Use pre-computed features directly
        visual_features = features
        
        # Graph encoding with full outputs
        graph_outputs = self.graph_encoder(
            visual_features,
            metadata,
            positions,
            edge_index,
            return_full_outputs=True,
        )
        
        node_embeddings = graph_outputs["node_embeddings"]
        deviation = graph_outputs["deviation"]
        patient_embedding = graph_outputs.get("patient_embedding_raw")
        
        # Pure concept bottleneck prediction with patient conditioning
        if return_orthogonality_loss:
            predictions, concepts, ortho_loss = self.concept_head(
                node_embeddings, deviation, concept_interventions,
                patient_embedding=patient_embedding,
                return_orthogonality_loss=True,
            )
        else:
            predictions, concepts = self.concept_head(
                node_embeddings, deviation, concept_interventions,
                patient_embedding=patient_embedding,
            )
            ortho_loss = None
        
        result = {
            "predictions": predictions,
            "concepts": concepts,
            "embeddings": node_embeddings,
            "deviation": deviation,
            "patient_embedding": graph_outputs.get("patient_embedding"),
            "node_importance": graph_outputs.get("node_importance"),
        }
        
        if ortho_loss is not None:
            result["orthogonality_loss"] = ortho_loss
        
        return result
    
    def forward_batch_cached(
        self,
        batch: Dict[str, Any],
        device: torch.device,
        return_orthogonality_loss: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for batched data using pre-computed features.
        
        10-20x faster than forward_batch().
        """
        all_predictions = []
        all_targets = []
        all_concepts = {name: [] for name in PureConceptBottleneck.CONCEPT_NAMES}
        all_ortho_losses = []
        
        for i in range(len(batch["features"])):
            features = batch["features"][i].to(device)
            metadata = batch["metadata"][i].to(device)
            positions = batch["positions"][i].to(device)
            edge_index = batch["edge_index"][i].to(device)
            targets = batch["targets"][i].to(device)
            
            outputs = self.forward_cached(
                features, metadata, positions, edge_index,
                return_orthogonality_loss=return_orthogonality_loss,
            )
            
            all_predictions.append(outputs["predictions"])
            all_targets.append(targets)
            
            for name, value in outputs["concepts"].items():
                all_concepts[name].append(value)
            
            if return_orthogonality_loss and "orthogonality_loss" in outputs:
                all_ortho_losses.append(outputs["orthogonality_loss"])
        
        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        
        concepts = {}
        for name, values in all_concepts.items():
            if values:
                concepts[name] = torch.cat(values)
        
        result = {
            "predictions": predictions,
            "targets": targets,
            "concepts": concepts,
        }
        
        if all_ortho_losses:
            result["orthogonality_loss"] = torch.stack(all_ortho_losses).mean()
        
        return result
    
    def forward_with_uncertainty(
        self,
        features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        n_samples: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with MC-Dropout uncertainty estimation.
        
        Args:
            features: Pre-computed backbone features
            metadata: Metadata features
            positions: 3D positions
            edge_index: Graph edges
            n_samples: Number of stochastic forward passes
            
        Returns:
            Dictionary with mean, std of predictions and uncertainty
        """
        return self.graph_encoder.forward_with_uncertainty(
            features, metadata, positions, edge_index, n_samples
        )
    
    def intervene_concepts(
        self,
        features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        interventions: Dict[str, float],
    ) -> Dict[str, torch.Tensor]:
        """
        Perform concept intervention for counterfactual reasoning.
        
        Allows clinicians to override concept values and see
        how predictions change.
        
        Args:
            features: Pre-computed backbone features
            metadata: Metadata features
            positions: 3D positions
            edge_index: Graph edges
            interventions: Dict mapping concept names to override values (0-1)
            
        Returns:
            Intervened predictions and concepts
        """
        batch_size = features.size(0)
        device = features.device
        
        # Convert scalar interventions to tensors
        concept_interventions = {}
        for name, value in interventions.items():
            concept_interventions[name] = torch.full(
                (batch_size, 1), value, device=device
            )
        
        return self.forward_cached(
            features, metadata, positions, edge_index, concept_interventions
        )
    
    def get_explanation(
        self,
        features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> List[str]:
        """Get human-readable explanations for predictions."""
        outputs = self.forward_cached(features, metadata, positions, edge_index)
        return self.concept_head.get_explanation(outputs["concepts"])
    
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
        print("=" * 60)
        print("DermaGraph Model Summary")
        print("=" * 60)
        
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        
        graph_params = sum(p.numel() for p in self.graph_encoder.parameters())
        concept_params = sum(p.numel() for p in self.concept_head.parameters())
        
        total = self.get_trainable_params()
        
        print(f"Backbone: {backbone_trainable:,} / {backbone_params:,} trainable")
        print(f"Graph Encoder: {graph_params:,}")
        print(f"Concept Head: {concept_params:,}")
        print(f"Total Trainable: {total:,}")
        print(f"Edge Dropout: {self.config.graph.edge_dropout}")
        print(f"Patient Conditioning: {self.concept_head.use_patient_context}")
        print("=" * 60)
