"""
Self-Supervised Graph Pre-Training
===================================

Novel pre-training objectives for DermaGraph:
1. Graph Contrastive Learning - patient-level graph augmentation
2. Deviation Prediction - mask nodes and predict their deviation vectors
3. Node Attribute Masking - reconstruct masked node features

This provides a major novelty contribution for publication.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import random
import math


class GraphAugmentation(nn.Module):
    """
    Graph augmentation strategies for contrastive learning.
    
    Generates two augmented views of the same patient graph.
    """
    
    def __init__(
        self,
        node_drop_prob: float = 0.1,
        edge_drop_prob: float = 0.2,
        feature_mask_prob: float = 0.1,
        feature_noise_std: float = 0.1,
    ):
        super().__init__()
        self.node_drop_prob = node_drop_prob
        self.edge_drop_prob = edge_drop_prob
        self.feature_mask_prob = feature_mask_prob
        self.feature_noise_std = feature_noise_std
    
    def augment(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply augmentations to create a new view.
        
        Args:
            features: (N, D) node features
            edge_index: (2, E) edges
            positions: (N, 3) spatial positions
            
        Returns:
            aug_features, aug_edges, aug_positions, node_mask
        """
        N = features.size(0)
        device = features.device
        
        # Node dropping: randomly drop some nodes
        node_mask = torch.rand(N, device=device) > self.node_drop_prob
        if node_mask.sum() == 0:
            node_mask[0] = True  # Keep at least one node
        
        # Get kept node indices and create remapping
        kept_indices = node_mask.nonzero().squeeze(-1)
        index_map = torch.full((N,), -1, device=device, dtype=torch.long)
        index_map[kept_indices] = torch.arange(len(kept_indices), device=device)
        
        # Filter nodes
        aug_features = features[node_mask]
        aug_positions = positions[node_mask]
        
        # Filter edges (keep only edges between kept nodes)
        src_kept = node_mask[edge_index[0]]
        tgt_kept = node_mask[edge_index[1]]
        edge_mask = src_kept & tgt_kept
        
        if edge_mask.sum() > 0:
            aug_edges = edge_index[:, edge_mask]
            # Remap edge indices
            aug_edges = index_map[aug_edges]
        else:
            # No edges left - create self-loops
            aug_edges = torch.stack([
                torch.arange(len(kept_indices), device=device),
                torch.arange(len(kept_indices), device=device)
            ])
        
        # Edge dropping
        if self.edge_drop_prob > 0 and aug_edges.size(1) > 1:
            edge_keep = torch.rand(aug_edges.size(1), device=device) > self.edge_drop_prob
            if edge_keep.sum() > 0:
                aug_edges = aug_edges[:, edge_keep]
        
        # Feature masking: randomly zero out some feature dimensions
        if self.feature_mask_prob > 0:
            feature_mask = torch.rand(aug_features.size(1), device=device) > self.feature_mask_prob
            aug_features = aug_features * feature_mask.float()
        
        # Feature noise
        if self.feature_noise_std > 0:
            noise = torch.randn_like(aug_features) * self.feature_noise_std
            aug_features = aug_features + noise
        
        return aug_features, aug_edges, aug_positions, node_mask


class GraphContrastiveLoss(nn.Module):
    """
    InfoNCE loss for graph contrastive learning.
    
    Maximizes agreement between different augmented views
    of the same patient graph while pushing apart different patients.
    """
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss between two views.
        
        Args:
            z1: (B, D) embeddings from first view
            z2: (B, D) embeddings from second view
            
        Returns:
            Scalar loss value
        """
        batch_size = z1.size(0)
        
        # Normalize embeddings
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        # Compute similarity matrix
        sim_11 = torch.mm(z1, z1.t()) / self.temperature
        sim_22 = torch.mm(z2, z2.t()) / self.temperature
        sim_12 = torch.mm(z1, z2.t()) / self.temperature
        
        # Create labels (positive pairs are on diagonal)
        labels = torch.arange(batch_size, device=z1.device)
        
        # InfoNCE loss (symmetric)
        loss_12 = F.cross_entropy(sim_12, labels)
        loss_21 = F.cross_entropy(sim_12.t(), labels)
        
        return (loss_12 + loss_21) / 2


class PatientContrastiveLoss(nn.Module):
    """
    Cross-Patient Contrastive Learning with Memory Bank.
    
    Novel contribution: Uses a momentum-updated memory bank to store
    patient embeddings, enabling effective cross-patient contrastive
    learning even with batch_size=1 training.
    
    Key innovations:
    1. Memory bank for cross-patient negatives (solves batch_size=1 problem)
    2. Hard negative mining based on metadata similarity
    3. Temperature annealing for curriculum learning
    
    Reference: MoCo (He et al., CVPR 2020) adapted for patient graphs
    """
    
    def __init__(
        self,
        embed_dim: int = 128,
        memory_size: int = 4096,
        temperature: float = 0.07,
        momentum: float = 0.999,
        use_hard_negatives: bool = True,
        hard_negative_ratio: float = 0.3,
    ):
        """
        Args:
            embed_dim: Dimension of patient embeddings
            memory_size: Size of the memory bank (K in MoCo)
            temperature: Softmax temperature (lower = sharper)
            momentum: Momentum coefficient for memory bank update
            use_hard_negatives: Enable hard negative mining
            hard_negative_ratio: Fraction of negatives that are "hard"
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.memory_size = memory_size
        self.temperature = temperature
        self.momentum = momentum
        self.use_hard_negatives = use_hard_negatives
        self.hard_negative_ratio = hard_negative_ratio
        
        # Memory bank for patient embeddings (queue)
        self.register_buffer("memory_bank", torch.randn(memory_size, embed_dim))
        self.memory_bank = F.normalize(self.memory_bank, dim=1)
        
        # Metadata similarity scores for hard negative mining
        self.register_buffer("memory_metadata", torch.zeros(memory_size))
        
        # Queue pointer
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        
        # Track if memory is initialized
        self.register_buffer("memory_initialized", torch.tensor(False))
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, embeddings: torch.Tensor, metadata_scores: Optional[torch.Tensor] = None):
        """
        Update memory bank with new patient embeddings (FIFO queue).
        
        Args:
            embeddings: (B, D) normalized patient embeddings
            metadata_scores: (B,) optional metadata similarity scores for hard mining
        """
        batch_size = embeddings.size(0)
        ptr = int(self.queue_ptr)
        
        # Handle wrap-around
        if ptr + batch_size > self.memory_size:
            # Split the batch
            first_part = self.memory_size - ptr
            self.memory_bank[ptr:] = embeddings[:first_part]
            self.memory_bank[:batch_size - first_part] = embeddings[first_part:]
            
            if metadata_scores is not None:
                self.memory_metadata[ptr:] = metadata_scores[:first_part]
                self.memory_metadata[:batch_size - first_part] = metadata_scores[first_part:]
            
            ptr = batch_size - first_part
        else:
            self.memory_bank[ptr:ptr + batch_size] = embeddings
            if metadata_scores is not None:
                self.memory_metadata[ptr:ptr + batch_size] = metadata_scores
            ptr = (ptr + batch_size) % self.memory_size
        
        self.queue_ptr[0] = ptr
        self.memory_initialized.fill_(True)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        metadata_score: Optional[torch.Tensor] = None,
        update_memory: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute patient-level contrastive loss with memory bank.
        
        Args:
            query: (B, D) embeddings from augmented view 1
            key: (B, D) embeddings from augmented view 2 (positive pairs)
            metadata_score: (B,) optional scores for hard negative mining
            update_memory: Whether to update memory bank with keys
            
        Returns:
            loss: Scalar contrastive loss
            metrics: Dictionary with auxiliary metrics
        """
        batch_size = query.size(0)
        
        # L2 normalize
        query = F.normalize(query, dim=1)
        key = F.normalize(key, dim=1)
        
        # Clone memory bank to avoid in-place modification issues
        memory_bank_snapshot = self.memory_bank.clone().detach()
        
        # Positive logits: (B, 1)
        # Each query matched with its corresponding key
        l_pos = torch.einsum('bd,bd->b', query, key).unsqueeze(-1) / self.temperature
        
        # Negative logits: (B, K)
        # Each query against all keys in memory bank (use snapshot)
        l_neg = torch.mm(query, memory_bank_snapshot.t()) / self.temperature
        
        # Hard negative mining (optional)
        if self.use_hard_negatives and self.memory_initialized and metadata_score is not None:
            # Find negatives with similar metadata (harder negatives)
            num_hard = int(self.memory_size * self.hard_negative_ratio)
            
            # Compute metadata similarity between current patients and memory
            meta_sim = (metadata_score.unsqueeze(1) - self.memory_metadata.unsqueeze(0)).abs()
            
            # Lower metadata distance = harder negative (more similar patient)
            hard_indices = meta_sim.argsort(dim=1)[:, :num_hard]
            
            # Boost hard negatives by adding small positive offset
            hard_boost = torch.zeros_like(l_neg)
            hard_boost.scatter_(1, hard_indices, 0.1)  # Small boost for hard negatives
            l_neg = l_neg + hard_boost
        
        # Logits: (B, 1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)
        
        # Labels: positive is always at index 0
        labels = torch.zeros(batch_size, dtype=torch.long, device=query.device)
        
        # Cross-entropy loss
        loss = F.cross_entropy(logits, labels)
        
        # Update memory bank with momentum keys (after computing loss)
        if update_memory:
            self._dequeue_and_enqueue(key.detach(), metadata_score)
        
        # Compute auxiliary metrics
        with torch.no_grad():
            # Accuracy: how often is positive ranked highest
            top1_correct = (logits.argmax(dim=1) == 0).float().mean()
            
            # Average positive similarity
            pos_sim = (l_pos * self.temperature).mean()
            
            # Average negative similarity  
            neg_sim = (l_neg * self.temperature).mean()
        
        metrics = {
            "contrastive_acc": top1_correct,
            "pos_similarity": pos_sim,
            "neg_similarity": neg_sim,
            "temperature": torch.tensor(self.temperature),
        }
        
        return loss, metrics
    
    def set_temperature(self, temperature: float):
        """Update temperature (for annealing schedule)."""
        self.temperature = temperature


class DeviationPredictionLoss(nn.Module):
    """
    Self-supervised objective: predict deviation vectors for masked nodes.
    
    The model must learn to understand the neighborhood structure
    to predict how different a node would be from its neighbors.
    """
    
    def __init__(self, in_dim: int = 128, out_dim: int = 128):
        """
        Args:
            in_dim: Input dimension (node embedding dimension, typically out_dim from encoder)
            out_dim: Output dimension (deviation dimension)
        """
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, in_dim * 2),
            nn.LayerNorm(in_dim * 2),
            nn.GELU(),
            nn.Linear(in_dim * 2, out_dim),
        )
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        target_deviations: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute deviation prediction loss for masked nodes.
        
        Args:
            node_embeddings: (N, hidden_dim) node features
            target_deviations: (N, out_dim) ground truth deviations
            mask: (N,) boolean mask of nodes to predict
            
        Returns:
            Scalar loss value
        """
        if mask.sum() == 0:
            return torch.tensor(0.0, device=node_embeddings.device)
        
        # Predict deviations for masked nodes
        predicted = self.predictor(node_embeddings[mask])
        target = target_deviations[mask]
        
        # MSE loss
        loss = F.mse_loss(predicted, target)
        
        return loss


class NodeAttributeReconstruction(nn.Module):
    """
    Self-supervised objective: reconstruct masked node attributes.
    
    Similar to masked language modeling in BERT but for graph nodes.
    """
    
    def __init__(self, in_dim: int, feature_dim: int):
        """
        Args:
            in_dim: Input dimension (node embedding dimension)
            feature_dim: Original feature dimension to reconstruct
        """
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(in_dim, in_dim * 2),
            nn.LayerNorm(in_dim * 2),
            nn.GELU(),
            nn.Linear(in_dim * 2, feature_dim),
        )
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        original_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute reconstruction loss for masked nodes.
        
        Args:
            node_embeddings: (N, hidden_dim) encoded features
            original_features: (N, feature_dim) original node features
            mask: (N,) boolean mask of nodes to reconstruct
            
        Returns:
            Scalar loss value
        """
        if mask.sum() == 0:
            return torch.tensor(0.0, device=node_embeddings.device)
        
        # Reconstruct features for masked nodes
        reconstructed = self.decoder(node_embeddings[mask])
        target = original_features[mask]
        
        # MSE loss
        loss = F.mse_loss(reconstructed, target)
        
        return loss


class SSLPreTrainer(nn.Module):
    """
    Self-Supervised Learning Pre-Trainer for DermaGraph.
    
    Multi-task pre-training with:
    1. Graph contrastive learning (patient-level) - WITH MEMORY BANK
    2. Cross-patient contrastive learning - NOVEL CONTRIBUTION
    3. Deviation prediction (node-level)
    4. Node attribute reconstruction (node-level)
    
    This is a major novelty contribution for research publication.
    
    Key innovations over standard SSL:
    - Memory bank enables cross-patient contrast even with batch_size=1
    - Momentum encoder for stable representations
    - Hard negative mining based on patient metadata similarity
    - Temperature annealing for curriculum learning
    """
    
    def __init__(
        self,
        graph_encoder: nn.Module,
        hidden_dim: int = 256,
        out_dim: int = 128,
        feature_dim: int = 384,
        contrastive_weight: float = 1.0,
        cross_patient_weight: float = 0.5,  # NEW: weight for cross-patient contrast
        deviation_weight: float = 0.5,
        reconstruction_weight: float = 0.5,
        mask_prob: float = 0.15,
        temperature: float = 0.1,
        memory_size: int = 4096,  # NEW: size of memory bank
        momentum: float = 0.999,  # NEW: momentum for memory bank updates
        use_hard_negatives: bool = True,  # NEW: enable hard negative mining
    ):
        """
        Args:
            graph_encoder: The graph encoder module to pre-train
            hidden_dim: Hidden dimension of encoder
            out_dim: Output dimension
            feature_dim: Original feature dimension
            contrastive_weight: Weight for intra-patient contrastive loss
            cross_patient_weight: Weight for cross-patient contrastive loss (NEW)
            deviation_weight: Weight for deviation prediction loss
            reconstruction_weight: Weight for reconstruction loss
            mask_prob: Probability of masking nodes
            temperature: Temperature for contrastive loss
            memory_size: Size of memory bank for cross-patient contrast (NEW)
            momentum: Momentum coefficient for memory updates (NEW)
            use_hard_negatives: Enable hard negative mining (NEW)
        """
        super().__init__()
        
        self.graph_encoder = graph_encoder
        self.mask_prob = mask_prob
        
        # Loss weights
        self.contrastive_weight = contrastive_weight
        self.cross_patient_weight = cross_patient_weight
        self.deviation_weight = deviation_weight
        self.reconstruction_weight = reconstruction_weight
        
        # Temperature annealing state
        self.initial_temperature = temperature
        self.current_temperature = temperature
        
        # Augmentation
        self.augmentation = GraphAugmentation(
            node_drop_prob=0.1,
            edge_drop_prob=0.2,
            feature_mask_prob=0.05,
            feature_noise_std=0.05,
        )
        
        # Projection head for contrastive learning (query encoder)
        self.projector = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        
        # Momentum projection head (key encoder) - for stable targets
        self.momentum_projector = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        
        # Initialize momentum projector with same weights
        for param_q, param_k in zip(self.projector.parameters(), self.momentum_projector.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False  # Momentum encoder is not trained by gradients
        
        self.momentum = momentum
        
        # Loss functions
        self.intra_patient_loss = GraphContrastiveLoss(temperature)  # Within-patient augmentation contrast
        
        # NEW: Cross-patient contrastive loss with memory bank
        self.cross_patient_loss = PatientContrastiveLoss(
            embed_dim=out_dim,
            memory_size=memory_size,
            temperature=temperature,
            momentum=momentum,
            use_hard_negatives=use_hard_negatives,
        )
        
        # Deviation prediction uses node embeddings (out_dim) to predict deviations (out_dim)
        self.deviation_loss = DeviationPredictionLoss(in_dim=out_dim, out_dim=out_dim)
        self.reconstruction_loss = NodeAttributeReconstruction(out_dim, feature_dim)
    
    @torch.no_grad()
    def _momentum_update(self):
        """Update momentum encoder weights (exponential moving average)."""
        for param_q, param_k in zip(self.projector.parameters(), self.momentum_projector.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1.0 - self.momentum)
    
    def set_temperature(self, epoch: int, total_epochs: int, schedule: str = "cosine"):
        """
        Anneal temperature during training for curriculum learning.
        
        Args:
            epoch: Current epoch
            total_epochs: Total training epochs
            schedule: 'cosine', 'linear', or 'constant'
        """
        if schedule == "cosine":
            # Cosine annealing from initial_temp to initial_temp/10
            min_temp = self.initial_temperature / 10
            progress = epoch / max(total_epochs - 1, 1)
            self.current_temperature = min_temp + 0.5 * (self.initial_temperature - min_temp) * (1 + math.cos(math.pi * progress))
        elif schedule == "linear":
            # Linear decay
            min_temp = self.initial_temperature / 10
            self.current_temperature = self.initial_temperature - (self.initial_temperature - min_temp) * (epoch / max(total_epochs - 1, 1))
        else:
            self.current_temperature = self.initial_temperature
        
        # Update temperatures in loss functions
        self.intra_patient_loss.temperature = self.current_temperature
        self.cross_patient_loss.set_temperature(self.current_temperature)
    
    def forward(
        self,
        visual_features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        patient_metadata_score: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute SSL pre-training losses.
        
        Args:
            visual_features: (N, D) visual features
            metadata: (N, M) metadata features
            positions: (N, 3) spatial positions
            edge_index: (2, E) graph edges
            patient_metadata_score: (1,) optional patient-level score for hard mining
            
        Returns:
            Dictionary of losses and metrics
        """
        N = visual_features.size(0)
        device = visual_features.device
        
        # Combine features for augmentation
        combined_features = torch.cat([visual_features, metadata], dim=-1)
        
        # Create two augmented views
        aug1_feat, aug1_edges, aug1_pos, mask1 = self.augmentation.augment(
            combined_features, edge_index, positions
        )
        aug2_feat, aug2_edges, aug2_pos, mask2 = self.augmentation.augment(
            combined_features, edge_index, positions
        )
        
        # Split back into visual and metadata
        visual_dim = visual_features.size(1)
        aug1_visual = aug1_feat[:, :visual_dim]
        aug1_meta = aug1_feat[:, visual_dim:]
        aug2_visual = aug2_feat[:, :visual_dim]
        aug2_meta = aug2_feat[:, visual_dim:]
        
        # Encode both views
        emb1, dev1 = self.graph_encoder(aug1_visual, aug1_meta, aug1_pos, aug1_edges)
        emb2, dev2 = self.graph_encoder(aug2_visual, aug2_meta, aug2_pos, aug2_edges)
        
        # Patient-level representations (mean pooling)
        patient1 = emb1.mean(dim=0, keepdim=True)
        patient2 = emb2.mean(dim=0, keepdim=True)
        
        # ============================================================
        # 1. INTRA-PATIENT CONTRASTIVE LOSS
        #    Maximizes agreement between two augmented views of SAME patient
        # ============================================================
        z1_query = self.projector(patient1)
        z2_query = self.projector(patient2)
        
        # For single patient, use cosine similarity
        if z1_query.size(0) == 1:
            intra_contrastive = 1 - F.cosine_similarity(z1_query, z2_query).mean()
        else:
            intra_contrastive = self.intra_patient_loss(z1_query, z2_query)
        
        # ============================================================
        # 2. CROSS-PATIENT CONTRASTIVE LOSS (NOVEL CONTRIBUTION)
        #    Uses memory bank to contrast against OTHER patients
        # ============================================================
        # Update momentum encoder
        self._momentum_update()
        
        # Generate keys with momentum encoder (no gradient)
        with torch.no_grad():
            z1_key = self.momentum_projector(patient1.detach())
            z2_key = self.momentum_projector(patient2.detach())
        
        # Cross-patient contrastive loss with memory bank
        cross_loss1, cross_metrics1 = self.cross_patient_loss(
            query=z1_query,
            key=z2_key,
            metadata_score=patient_metadata_score,
            update_memory=True,
        )
        cross_loss2, cross_metrics2 = self.cross_patient_loss(
            query=z2_query,
            key=z1_key,
            metadata_score=patient_metadata_score,
            update_memory=False,  # Already updated
        )
        cross_patient_contrastive = (cross_loss1 + cross_loss2) / 2
        
        # ============================================================
        # 3. DEVIATION PREDICTION LOSS
        #    Mask nodes and predict their deviation vectors
        # ============================================================
        mask = torch.rand(emb1.size(0), device=device) < self.mask_prob
        if mask.sum() > 0:
            deviation = self.deviation_loss.forward(
                emb1, dev1.detach(), mask
            )
        else:
            deviation = torch.tensor(0.0, device=device)
        
        # ============================================================
        # 4. NODE ATTRIBUTE RECONSTRUCTION LOSS
        #    BERT-style masked feature reconstruction
        # ============================================================
        mask_recon = torch.rand(N, device=device) < self.mask_prob
        
        # Get full encodings without augmentation for reconstruction target
        full_emb, _ = self.graph_encoder(
            visual_features, metadata, positions, edge_index
        )
        
        if mask_recon.sum() > 0:
            reconstruction = self.reconstruction_loss.forward(
                full_emb, combined_features, mask_recon
            )
        else:
            reconstruction = torch.tensor(0.0, device=device)
        
        # ============================================================
        # TOTAL LOSS (weighted combination)
        # ============================================================
        total = (
            self.contrastive_weight * intra_contrastive +
            self.cross_patient_weight * cross_patient_contrastive +
            self.deviation_weight * deviation +
            self.reconstruction_weight * reconstruction
        )
        
        return {
            "ssl_total": total,
            "ssl_intra_contrastive": intra_contrastive.detach(),
            "ssl_cross_patient": cross_patient_contrastive.detach(),
            "ssl_deviation": deviation.detach() if isinstance(deviation, torch.Tensor) else torch.tensor(deviation),
            "ssl_reconstruction": reconstruction.detach() if isinstance(reconstruction, torch.Tensor) else torch.tensor(reconstruction),
            "ssl_temperature": torch.tensor(self.current_temperature),
            "ssl_contrastive_acc": (cross_metrics1["contrastive_acc"] + cross_metrics2["contrastive_acc"]) / 2,
        }


class SSLPreTrainingLoop:
    """
    Pre-training loop for self-supervised learning with temperature scheduling.
    
    Features:
    - Temperature annealing (cosine/linear/constant)
    - Cross-patient contrastive learning
    - Comprehensive logging
    - Automatic best checkpoint saving
    
    Usage:
        pretrainer = SSLPreTrainer(graph_encoder, ...)
        loop = SSLPreTrainingLoop(pretrainer, train_loader, ...)
        loop.train(num_epochs=50, temperature_schedule='cosine')
    """
    
    def __init__(
        self,
        ssl_module: SSLPreTrainer,
        train_loader,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        checkpoint_dir: Optional[str] = None,
    ):
        self.ssl_module = ssl_module.to(device)
        self.train_loader = train_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        # Separate parameter groups for projector and graph encoder
        param_groups = [
            {"params": ssl_module.graph_encoder.parameters(), "lr": learning_rate},
            {"params": ssl_module.projector.parameters(), "lr": learning_rate * 2},
            {"params": ssl_module.deviation_loss.parameters(), "lr": learning_rate},
            {"params": ssl_module.reconstruction_loss.parameters(), "lr": learning_rate},
        ]
        
        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=weight_decay,
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100,
        )
        
        self.best_loss = float('inf')
    
    def train_epoch(self, epoch: int, num_epochs: int, temperature_schedule: str = "cosine") -> Dict[str, float]:
        """Train for one epoch with temperature scheduling."""
        self.ssl_module.train()
        
        # Update temperature based on schedule
        self.ssl_module.set_temperature(epoch, num_epochs, temperature_schedule)
        
        total_losses = {
            "ssl_total": 0.0,
            "ssl_intra_contrastive": 0.0,
            "ssl_cross_patient": 0.0,
            "ssl_deviation": 0.0,
            "ssl_reconstruction": 0.0,
            "ssl_contrastive_acc": 0.0,
        }
        num_batches = 0
        
        # Add progress bar
        from tqdm import tqdm
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=True)
        
        for batch in pbar:
            # Process each patient in batch
            for i in range(len(batch["features"])):
                features = batch["features"][i].to(self.device)
                metadata = batch["metadata"][i].to(self.device)
                positions = batch["positions"][i].to(self.device)
                edge_index = batch["edge_index"][i].to(self.device)
                
                # Compute patient-level metadata score for hard negative mining
                # Use mean of absolute metadata values as simple patient descriptor
                patient_metadata_score = metadata.abs().mean().unsqueeze(0)
                
                self.optimizer.zero_grad()
                
                losses = self.ssl_module(
                    features, metadata, positions, edge_index,
                    patient_metadata_score=patient_metadata_score
                )
                
                losses["ssl_total"].backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.ssl_module.parameters(), 1.0)
                
                self.optimizer.step()
                
                for k, v in losses.items():
                    if k in total_losses:
                        total_losses[k] += v.item() if isinstance(v, torch.Tensor) else v
                num_batches += 1
                
                # Update progress bar
                if num_batches % 10 == 0:
                    pbar.set_postfix({
                        "loss": f"{total_losses['ssl_total']/num_batches:.4f}",
                        "acc": f"{total_losses['ssl_contrastive_acc']/num_batches:.2%}",
                    })
        
        self.scheduler.step()
        
        avg_losses = {k: v / max(num_batches, 1) for k, v in total_losses.items()}
        avg_losses["temperature"] = self.ssl_module.current_temperature
        avg_losses["lr"] = self.optimizer.param_groups[0]["lr"]
        
        return avg_losses
    
    def train(
        self,
        num_epochs: int = 50,
        temperature_schedule: str = "cosine",
        log_every: int = 5,
    ) -> List[Dict[str, float]]:
        """
        Full pre-training loop with temperature annealing.
        
        Args:
            num_epochs: Number of training epochs
            temperature_schedule: 'cosine', 'linear', or 'constant'
            log_every: Print progress every N epochs
            
        Returns:
            List of per-epoch loss dictionaries
        """
        history = []
        
        print(f"\n{'='*60}")
        print(f"SSL Pre-Training with {temperature_schedule} temperature schedule")
        print(f"Memory bank size: {self.ssl_module.cross_patient_loss.memory_size}")
        print(f"{'='*60}\n")
        
        for epoch in range(num_epochs):
            losses = self.train_epoch(epoch, num_epochs, temperature_schedule)
            history.append(losses)
            
            # Save best checkpoint
            if losses["ssl_total"] < self.best_loss:
                self.best_loss = losses["ssl_total"]
                if self.checkpoint_dir:
                    self._save_checkpoint(epoch, losses)
            
            if (epoch + 1) % log_every == 0:
                print(f"Epoch {epoch+1}/{num_epochs} | "
                      f"Total: {losses['ssl_total']:.4f} | "
                      f"Cross-Patient: {losses['ssl_cross_patient']:.4f} | "
                      f"Intra: {losses['ssl_intra_contrastive']:.4f} | "
                      f"Acc: {losses['ssl_contrastive_acc']:.3f} | "
                      f"τ: {losses['temperature']:.3f}")
        
        print(f"\n{'='*60}")
        print(f"SSL Pre-Training Complete | Best Loss: {self.best_loss:.4f}")
        print(f"{'='*60}\n")
        
        return history
    
    def _save_checkpoint(self, epoch: int, losses: Dict[str, float]):
        """Save best model checkpoint."""
        import os
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.ssl_module.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "losses": losses,
            "best_loss": self.best_loss,
        }
        
        path = os.path.join(self.checkpoint_dir, "ssl_best.pt")
        torch.save(checkpoint, path)
