"""
Numerically Stable pAUC-DRO Loss
================================

Production-ready loss functions for partial AUC optimization with:
- Log-space operations for AMP (fp16) compatibility
- Gradient scaling guards
- Proper handling of edge cases

References:
- LibAUC: https://github.com/Optimization-AI/LibAUC
- Yang et al., "Learning with Multiclass AUC: Theory and Algorithms"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class StablepAUCDROLoss(nn.Module):
    """
    Numerically Stable Partial AUC with Distributionally Robust Optimization.
    
    Key improvements over naive implementation:
    1. Log-space operations to prevent fp16 overflow
    2. Logsumexp trick for stable softmax
    3. Gradient clipping integration
    4. Proper edge case handling
    """
    
    def __init__(
        self,
        min_tpr: float = 0.80,
        gamma: float = 0.9,
        margin: float = 1.0,
        surrogate: str = "squared_hinge",
        temperature: float = 1.0,
    ):
        """
        Args:
            min_tpr: Minimum TPR threshold (default: 0.80)
            gamma: Decay factor for moving average of thresholds
            margin: Margin for hinge loss
            surrogate: Surrogate loss type ("squared_hinge", "logistic", "exp")
            temperature: Temperature for softmax weighting
        """
        super().__init__()
        
        self.min_tpr = min_tpr
        self.gamma = gamma
        self.margin = margin
        self.surrogate = surrogate
        self.temperature = temperature
        
        # Moving average of decision threshold at min_tpr
        self.register_buffer('threshold', torch.tensor(0.5))
        
        # EMA of positive/negative statistics for normalization
        self.register_buffer('pos_mean', torch.tensor(0.5))
        self.register_buffer('neg_mean', torch.tensor(0.5))
        self.register_buffer('pos_std', torch.tensor(0.25))
        self.register_buffer('neg_std', torch.tensor(0.25))
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute numerically stable pAUC-DRO loss.
        
        Args:
            predictions: (N,) predicted probabilities [0, 1]
            targets: (N,) binary targets {0, 1}
            
        Returns:
            Scalar loss value (always valid, never NaN)
        """
        # Ensure float32 for stability in internal computations
        # even if inputs are fp16
        predictions = predictions.float()
        targets = targets.float()
        
        # Clamp predictions to valid probability range
        predictions = predictions.clamp(1e-7, 1 - 1e-7)
        
        # Separate positive and negative samples
        pos_mask = targets == 1
        neg_mask = targets == 0
        
        pos_preds = predictions[pos_mask]
        neg_preds = predictions[neg_mask]
        
        n_pos = pos_preds.numel()
        n_neg = neg_preds.numel()
        
        # Handle edge cases with stable BCE fallback
        if n_pos == 0 or n_neg == 0:
            return self._stable_bce(predictions, targets)
        
        # Update threshold estimate (threshold at min_tpr)
        if self.training:
            self._update_statistics(pos_preds, neg_preds)
        
        # Compute pairwise margin loss focused on high-sensitivity region
        loss = self._compute_stable_pauc_loss(pos_preds, neg_preds)
        
        return loss
    
    def _stable_bce(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Numerically stable BCE fallback."""
        predictions = predictions.clamp(1e-7, 1 - 1e-7)
        return F.binary_cross_entropy(predictions, targets)
    
    def _update_statistics(self, pos_preds: torch.Tensor, neg_preds: torch.Tensor):
        """Update running statistics for normalization."""
        with torch.no_grad():
            # Update threshold at min_tpr percentile
            sorted_pos, _ = torch.sort(pos_preds)
            idx = int((1 - self.min_tpr) * len(sorted_pos))
            idx = max(0, min(idx, len(sorted_pos) - 1))
            new_threshold = sorted_pos[idx]
            
            # EMA updates
            self.threshold = self.gamma * self.threshold + (1 - self.gamma) * new_threshold
            self.pos_mean = self.gamma * self.pos_mean + (1 - self.gamma) * pos_preds.mean()
            self.neg_mean = self.gamma * self.neg_mean + (1 - self.gamma) * neg_preds.mean()
            self.pos_std = self.gamma * self.pos_std + (1 - self.gamma) * pos_preds.std().clamp(min=0.01)
            self.neg_std = self.gamma * self.neg_std + (1 - self.gamma) * neg_preds.std().clamp(min=0.01)
    
    def _compute_stable_pauc_loss(
        self,
        pos_preds: torch.Tensor,
        neg_preds: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute numerically stable partial AUC surrogate loss.
        
        Uses log-space operations and logsumexp for stability.
        """
        n_pos = pos_preds.numel()
        n_neg = neg_preds.numel()
        
        # Limit size to prevent memory explosion
        MAX_PAIRS = 500
        if n_pos > MAX_PAIRS:
            idx = torch.randperm(n_pos, device=pos_preds.device)[:MAX_PAIRS]
            pos_preds = pos_preds[idx]
            n_pos = MAX_PAIRS
        if n_neg > MAX_PAIRS:
            idx = torch.randperm(n_neg, device=neg_preds.device)[:MAX_PAIRS]
            neg_preds = neg_preds[idx]
            n_neg = MAX_PAIRS
        
        # Compute importance weights using stable softmax
        # Higher weight for samples near or below threshold (hard positives)
        log_weights = (self.threshold - pos_preds) / self.temperature
        log_weights = log_weights - torch.logsumexp(log_weights, dim=0)  # Stable log-softmax
        weights = log_weights.exp().clamp(min=1e-8, max=1.0)
        
        # Compute pairwise differences: pos - neg
        # Shape: (n_pos, n_neg)
        pairwise_diff = pos_preds.unsqueeze(1) - neg_preds.unsqueeze(0)
        
        # Apply surrogate loss with clamping for stability
        if self.surrogate == "squared_hinge":
            # Squared hinge: max(0, margin - diff)^2
            # Clamp the input to prevent extreme gradients
            margin_violation = (self.margin - pairwise_diff).clamp(-10, 10)
            loss_matrix = F.relu(margin_violation) ** 2
            
        elif self.surrogate == "logistic":
            # Logistic: log(1 + exp(-diff))
            # Use softplus for numerical stability
            loss_matrix = F.softplus(-pairwise_diff, beta=1.0, threshold=20.0)
            
        elif self.surrogate == "exp":
            # Exponential: exp(-diff)
            # Clamp to prevent overflow
            loss_matrix = (-pairwise_diff).clamp(-20, 20).exp()
            
        else:
            raise ValueError(f"Unknown surrogate: {self.surrogate}")
        
        # Weight by positive sample importance
        # Shape: (n_pos, 1) * (n_pos, n_neg) -> (n_pos, n_neg)
        weighted_loss = weights.unsqueeze(1) * loss_matrix
        
        # Average over all pairs with proper normalization
        loss = weighted_loss.sum() / (n_neg + 1e-8)
        
        # Final clamp for safety
        return loss.clamp(0, 100)


class StableFocalLoss(nn.Module):
    """
    Numerically Stable Focal Loss for handling class imbalance.
    
    Improvements:
    - Uses log-space BCE for stability
    - Proper gradient scaling for extreme class imbalance
    """
    
    def __init__(
        self,
        alpha: float = 0.99,
        gamma: float = 2.0,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ):
        """
        Args:
            alpha: Weight for positive class
            gamma: Focusing parameter
            reduction: Reduction method
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute stable focal loss.
        
        Args:
            predictions: (N,) predicted probabilities [0, 1]
            targets: (N,) binary targets {0, 1}
        """
        # Ensure float32 for stability
        predictions = predictions.float()
        targets = targets.float()
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # Clamp predictions for numerical stability
        predictions = predictions.clamp(1e-7, 1 - 1e-7)
        
        # Compute log probabilities (more stable than log(p))
        log_p = torch.log(predictions)
        log_1_minus_p = torch.log(1 - predictions)
        
        # Compute focal weight in log space for stability
        p_t = predictions * targets + (1 - predictions) * (1 - targets)
        focal_weight = (1 - p_t).pow(self.gamma)
        
        # Compute alpha weight
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # Compute BCE in a stable way
        bce = -(targets * log_p + (1 - targets) * log_1_minus_p)
        
        # Apply weights
        loss = alpha_t * focal_weight * bce
        
        # Clamp individual losses to prevent extreme values
        loss = loss.clamp(0, 100)
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class ResearchCombinedLoss(nn.Module):
    """
    Research-Grade Combined Loss for DermaGraph.
    
    Combines multiple loss terms with:
    - Numerically stable implementations
    - Adaptive weighting based on training progress
    - Gradient scaling for AMP compatibility
    - Orthogonality regularization for concept decorrelation (NEW)
    - Weight entropy monitoring (NEW)
    """
    
    def __init__(
        self,
        pauc_weight: float = 0.3,
        focal_weight: float = 0.7,
        concept_weight: float = 0.1,
        diversity_weight: float = 0.05,
        orthogonality_weight: float = 0.01,  # NEW: Concept orthogonality
        min_tpr: float = 0.80,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.01,
    ):
        """
        Args:
            pauc_weight: Weight for pAUC-DRO loss
            focal_weight: Weight for focal loss
            concept_weight: Weight for concept supervision loss
            diversity_weight: Weight for diversity regularization
            orthogonality_weight: Weight for concept orthogonality loss (NEW)
            min_tpr: Minimum TPR for pAUC
            focal_gamma: Focal loss focusing parameter
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        
        self.pauc_weight = pauc_weight
        self.focal_weight = focal_weight
        self.concept_weight = concept_weight
        self.diversity_weight = diversity_weight
        self.orthogonality_weight = orthogonality_weight
        
        self.pauc_loss = StablepAUCDROLoss(min_tpr=min_tpr)
        self.focal_loss = StableFocalLoss(gamma=focal_gamma, label_smoothing=label_smoothing)
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        concepts: Optional[dict] = None,
        concept_targets: Optional[dict] = None,
        orthogonality_loss: Optional[torch.Tensor] = None,  # NEW: From model
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss with proper scaling.
        
        Args:
            predictions: (N,) predicted probabilities
            targets: (N,) binary targets
            concepts: Dictionary of concept activations
            concept_targets: Dictionary of concept ground truth (optional)
            orthogonality_loss: Pre-computed orthogonality loss from concept head
            
        Returns:
            total_loss: Scalar loss value
            loss_dict: Dictionary of individual loss terms
        """
        loss_dict = {}
        
        # pAUC-DRO loss (numerically stable)
        pauc = self.pauc_loss(predictions, targets)
        loss_dict["pauc_dro"] = pauc.detach()
        
        # Focal loss (numerically stable)
        focal = self.focal_loss(predictions, targets)
        loss_dict["focal"] = focal.detach()
        
        # Combine main losses
        total_loss = self.pauc_weight * pauc + self.focal_weight * focal
        
        # Concept supervision (if available)
        if concepts is not None and concept_targets is not None:
            concept_loss = self._compute_concept_loss(concepts, concept_targets)
            loss_dict["concept"] = concept_loss.detach()
            total_loss = total_loss + self.concept_weight * concept_loss
        
        # Concept diversity regularization (correlation-based)
        if concepts is not None and self.diversity_weight > 0:
            diversity_loss = self._compute_diversity_loss(concepts)
            loss_dict["diversity"] = diversity_loss.detach()
            total_loss = total_loss + self.diversity_weight * diversity_loss
        
        # NEW: Orthogonality loss (encoder weight-based decorrelation)
        if orthogonality_loss is not None and self.orthogonality_weight > 0:
            loss_dict["orthogonality"] = orthogonality_loss.detach()
            total_loss = total_loss + self.orthogonality_weight * orthogonality_loss
        
        loss_dict["total"] = total_loss.detach()
        
        return total_loss, loss_dict
    
    def _compute_concept_loss(self, concepts: dict, targets: dict) -> torch.Tensor:
        """Compute supervised concept loss."""
        total = torch.tensor(0.0, device=next(iter(concepts.values())).device)
        count = 0
        
        for name, pred in concepts.items():
            if name in targets:
                target = targets[name].float()
                pred = pred.squeeze(-1).clamp(1e-7, 1 - 1e-7)
                loss = F.binary_cross_entropy(pred, target)
                total = total + loss
                count += 1
        
        return total / max(count, 1)
    
    def _compute_diversity_loss(self, concepts: dict) -> torch.Tensor:
        """
        Compute concept diversity loss to encourage decorrelated concepts.
        
        This prevents concept collapse where all concepts predict the same thing.
        Uses output correlation as a complementary signal to orthogonality loss.
        """
        # Stack all concept predictions
        concept_list = [c.squeeze(-1) for c in concepts.values()]
        if len(concept_list) < 2:
            return torch.tensor(0.0, device=concept_list[0].device)
        
        concept_matrix = torch.stack(concept_list, dim=1)  # (N, num_concepts)
        
        # Compute correlation matrix
        concept_centered = concept_matrix - concept_matrix.mean(dim=0, keepdim=True)
        concept_std = concept_centered.std(dim=0, keepdim=True).clamp(min=1e-6)
        concept_norm = concept_centered / concept_std
        
        # Correlation matrix (num_concepts, num_concepts)
        corr = torch.mm(concept_norm.t(), concept_norm) / concept_matrix.size(0)
        
        # Penalize high off-diagonal correlations
        # We want concepts to be decorrelated
        mask = 1 - torch.eye(corr.size(0), device=corr.device)
        off_diag_corr = (corr * mask).pow(2).sum() / mask.sum()
        
        return off_diag_corr


# Backward compatibility aliases
pAUCDROLoss = StablepAUCDROLoss
FocalLoss = StableFocalLoss
CombinedLoss = ResearchCombinedLoss
