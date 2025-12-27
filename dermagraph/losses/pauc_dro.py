"""
pAUC-DRO Loss
=============

Distributionally Robust Optimization loss for partial AUC maximization.
Directly optimizes partial AUC in the high-sensitivity region (TPR >= 80%).

Based on concepts from LibAUC library and DRO formulations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class pAUCDROLoss(nn.Module):
    """
    Partial AUC with Distributionally Robust Optimization.
    
    Maximizes the partial AUC above a minimum TPR threshold by
    focusing gradients on the "hardest" positive samples near
    the decision boundary.
    
    The key insight: standard BCE treats all samples equally,
    but pAUC only cares about the high-sensitivity region.
    This loss re-weights samples to focus learning there.
    
    References:
    - LibAUC: https://github.com/Optimization-AI/LibAUC
    - Yang et al., "Learning with Multiclass AUC: Theory and Algorithms"
    """
    
    def __init__(
        self,
        min_tpr: float = 0.80,
        gamma: float = 0.9,
        margin: float = 1.0,
        surrogate: str = "squared_hinge",
    ):
        """
        Args:
            min_tpr: Minimum TPR threshold (default: 0.80)
            gamma: Decay factor for moving average of thresholds
            margin: Margin for hinge loss
            surrogate: Surrogate loss type ("squared_hinge", "logistic")
        """
        super().__init__()
        
        self.min_tpr = min_tpr
        self.gamma = gamma
        self.margin = margin
        self.surrogate = surrogate
        
        # Moving average of decision threshold at min_tpr
        self.register_buffer('threshold', torch.tensor(0.5))
        
        # Moving average of positive/negative score statistics
        self.register_buffer('pos_mean', torch.tensor(0.5))
        self.register_buffer('neg_mean', torch.tensor(0.5))
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute pAUC-DRO loss.
        
        Args:
            predictions: (N,) predicted probabilities [0, 1]
            targets: (N,) binary targets {0, 1}
            
        Returns:
            Scalar loss value
        """
        # Separate positive and negative samples
        pos_mask = targets == 1
        neg_mask = targets == 0
        
        pos_preds = predictions[pos_mask]
        neg_preds = predictions[neg_mask]
        
        n_pos = pos_preds.numel()
        n_neg = neg_preds.numel()
        
        # Handle edge cases
        if n_pos == 0 or n_neg == 0:
            # AMP-safe BCE fallback
            preds_clamped = predictions.clamp(1e-7, 1 - 1e-7)
            return -(targets * torch.log(preds_clamped) + (1 - targets) * torch.log(1 - preds_clamped)).mean()
        
        # Update threshold estimate (threshold at min_tpr)
        if self.training:
            self._update_threshold(pos_preds)
        
        # Compute pairwise margin loss focused on high-sensitivity region
        loss = self._compute_pauc_loss(pos_preds, neg_preds)
        
        return loss
    
    def _update_threshold(self, pos_preds: torch.Tensor):
        """Update the decision threshold estimate at min_tpr."""
        with torch.no_grad():
            # Sort positive predictions
            sorted_pos, _ = torch.sort(pos_preds)
            
            # Find threshold at min_tpr percentile
            # (sorting in ascending order, min_tpr=0.8 means we want 20th percentile)
            idx = int((1 - self.min_tpr) * len(sorted_pos))
            idx = max(0, min(idx, len(sorted_pos) - 1))
            
            new_threshold = sorted_pos[idx]
            
            # Exponential moving average
            self.threshold = self.gamma * self.threshold + (1 - self.gamma) * new_threshold
    
    def _compute_pauc_loss(
        self,
        pos_preds: torch.Tensor,
        neg_preds: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute partial AUC surrogate loss.
        
        Focus on positive samples near the threshold (hard positives).
        """
        n_pos = pos_preds.numel()
        n_neg = neg_preds.numel()
        
        # Limit size to prevent memory explosion
        MAX_PAIRS = 1000
        if n_pos > MAX_PAIRS:
            idx = torch.randperm(n_pos)[:MAX_PAIRS]
            pos_preds = pos_preds[idx]
            n_pos = MAX_PAIRS
        if n_neg > MAX_PAIRS:
            idx = torch.randperm(n_neg)[:MAX_PAIRS]
            neg_preds = neg_preds[idx]
            n_neg = MAX_PAIRS
        
        # Weight positive samples by how close they are to threshold
        # (higher weight for samples near or below threshold)
        pos_weights = torch.sigmoid(5.0 * (self.threshold - pos_preds))
        pos_weights = pos_weights / (pos_weights.sum() + 1e-8)
        
        # Compute pairwise differences: pos - neg
        # Shape: (n_pos, n_neg)
        pairwise_diff = pos_preds.unsqueeze(1) - neg_preds.unsqueeze(0)
        
        # Apply surrogate loss
        if self.surrogate == "squared_hinge":
            # Squared hinge: max(0, margin - diff)^2
            loss_matrix = F.relu(self.margin - pairwise_diff) ** 2
        elif self.surrogate == "logistic":
            # Logistic: log(1 + exp(-diff))
            loss_matrix = F.softplus(-pairwise_diff)
        else:
            raise ValueError(f"Unknown surrogate: {self.surrogate}")
        
        # Weight by positive sample importance
        weighted_loss = pos_weights.unsqueeze(1) * loss_matrix
        
        # Average over all pairs
        loss = weighted_loss.sum() / (n_neg + 1e-8)
        
        # NaN fallback
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.5, device=pos_preds.device, requires_grad=True)
        
        return loss.clamp(0, 10)  # Prevent extreme values


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    Down-weights well-classified samples, focusing learning on hard examples.
    Useful for extreme class imbalance in skin cancer detection.
    """
    
    def __init__(
        self,
        alpha: float = 0.99,  # CRITICAL: High alpha for rare positive class (0.1% positives)
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        """
        Args:
            alpha: Weight for positive class (0.99 = focus on rare positives)
            gamma: Focusing parameter (higher = more focus on hard examples)
            reduction: Reduction method ("mean", "sum", "none")
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            predictions: (N,) predicted probabilities [0, 1]
            targets: (N,) binary targets {0, 1}
        """
        # Clamp predictions for numerical stability
        predictions = predictions.clamp(1e-7, 1 - 1e-7)
        
        # Compute focal weight
        p_t = predictions * targets + (1 - predictions) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        
        # Compute alpha weight
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # Compute cross entropy manually (AMP-safe)
        ce_loss = -(targets * torch.log(predictions) + (1 - targets) * torch.log(1 - predictions))
        
        # Apply weights
        loss = alpha_t * focal_weight * ce_loss
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss function for DermaGraph.
    
    Combines multiple loss terms:
    1. pAUC-DRO for metric-aligned optimization
    2. Focal loss for class imbalance
    3. Optional concept supervision loss
    """
    
    def __init__(
        self,
        pauc_weight: float = 0.3,   # Reduced for stability
        focal_weight: float = 0.7,  # Increased for stability
        concept_weight: float = 0.1,
        min_tpr: float = 0.80,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        
        self.pauc_weight = pauc_weight
        self.focal_weight = focal_weight
        self.concept_weight = concept_weight
        
        self.pauc_loss = pAUCDROLoss(min_tpr=min_tpr)
        self.focal_loss = FocalLoss(gamma=focal_gamma)
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        concepts: Optional[dict] = None,
        concept_labels: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss.
        
        Args:
            predictions: (N,) predicted probabilities
            targets: (N,) binary targets
            concepts: Dictionary of concept activations
            concept_labels: Dictionary of concept ground truth (optional)
            
        Returns:
            total_loss: Scalar loss value
            loss_dict: Dictionary of individual loss terms
        """
        loss_dict = {}
        
        # pAUC-DRO loss
        pauc = self.pauc_loss(predictions, targets)
        loss_dict["pauc_dro"] = pauc
        
        # Focal loss
        focal = self.focal_loss(predictions, targets)
        loss_dict["focal"] = focal
        
        # Combine
        total_loss = self.pauc_weight * pauc + self.focal_weight * focal
        
        # Optional concept supervision
        if concepts is not None and concept_labels is not None:
            concept_loss = 0.0
            for name, pred in concepts.items():
                if name in concept_labels:
                    label = concept_labels[name]
                    pred_clamped = pred.squeeze(-1).clamp(1e-7, 1 - 1e-7)
                    concept_loss += -(label.float() * torch.log(pred_clamped) + (1 - label.float()) * torch.log(1 - pred_clamped)).mean()
            
            if concept_loss > 0:
                loss_dict["concept"] = concept_loss
                total_loss += self.concept_weight * concept_loss
        
        loss_dict["total"] = total_loss
        
        return total_loss, loss_dict
