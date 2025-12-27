"""
Validation and Metrics
======================

Validation loop with partial AUC (pAUC) computation for high-sensitivity classification.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, Any
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve, auc
from torch.amp import autocast

from dermagraph.config.config import DermaGraphConfig


def compute_pauc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_tpr: float = 0.80,
) -> float:
    """
    Compute partial AUC above min_tpr threshold.
    
    Measures classifier performance in the high-sensitivity region.
    
    Args:
        y_true: Binary ground truth labels
        y_pred: Predicted probabilities
        min_tpr: Minimum TPR threshold (default: 0.80)
        
    Returns:
        Partial AUC score
    """
    max_fpr = 1 - min_tpr
    
    # Invert labels and predictions (sklearn uses max_fpr, not min_tpr)
    v_gt = np.abs(y_true - 1)
    v_pred = -1.0 * y_pred
    
    # Compute ROC curve
    fpr, tpr, _ = roc_curve(v_gt, v_pred)
    
    if max_fpr is None or max_fpr >= 1:
        return auc(fpr, tpr)
    
    if max_fpr <= 0:
        raise ValueError(f"Invalid min_tpr: {min_tpr}")
    
    # Interpolate to exact max_fpr point
    stop = np.searchsorted(fpr, max_fpr, "right")
    x_interp = [fpr[stop - 1], fpr[stop]]
    y_interp = [tpr[stop - 1], tpr[stop]]
    tpr_interp = np.interp(max_fpr, x_interp, y_interp)
    
    # Truncate curve
    tpr_trunc = np.append(tpr[:stop], tpr_interp)
    fpr_trunc = np.append(fpr[:stop], max_fpr)
    
    # Compute partial AUC
    partial_auc = auc(fpr_trunc, tpr_trunc)
    
    return partial_auc


def compute_pauc_scaled(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_tpr: float = 0.80,
) -> float:
    """
    Compute scaled partial AUC (as used in some sklearn versions).
    """
    max_fpr = 1 - min_tpr
    
    v_gt = np.abs(y_true - 1)
    v_pred = np.array([1.0 - x for x in y_pred])
    
    partial_auc_scaled = roc_auc_score(v_gt, v_pred, max_fpr=max_fpr)
    
    # Unscale
    partial_auc = (
        0.5 * max_fpr**2 + 
        (max_fpr - 0.5 * max_fpr**2) / (1.0 - 0.5) * (partial_auc_scaled - 0.5)
    )
    
    return partial_auc


class Validator:
    """
    Validator for DermaGraph model.
    
    Computes validation metrics including pAUC.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        val_loader: DataLoader,
        device: torch.device,
        config: DermaGraphConfig,
        use_cached: bool = False,
    ):
        """
        Args:
            model: DermaGraph model
            val_loader: Validation dataloader
            device: Target device
            config: Configuration
            use_cached: Use cached features mode for fast validation
        """
        self.model = model
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.use_amp = config.training.use_amp
        self.min_tpr = config.training.min_tpr
        self.use_cached = use_cached
    
    def validate(self) -> Dict[str, float]:
        """
        Run validation and compute metrics.
        
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validating")
            
            for batch in pbar:
                with autocast('cuda', enabled=self.use_amp):
                    # Use cached or regular forward
                    if self.use_cached:
                        outputs = self.model.forward_batch_cached(batch, self.device)
                    else:
                        outputs = self.model.forward_batch(batch, self.device)
                
                predictions = outputs["predictions"]
                targets = outputs["targets"]
                
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                
                num_batches += 1
        
        # Aggregate
        y_pred = np.concatenate(all_predictions)
        y_true = np.concatenate(all_targets)
        
        # Handle NaN predictions (replace with 0.5)
        if np.isnan(y_pred).any():
            print(f"Warning: {np.isnan(y_pred).sum()} NaN predictions, replacing with 0.5")
            y_pred = np.nan_to_num(y_pred, nan=0.5)
        
        # Compute metrics
        pauc = compute_pauc(y_true, y_pred, self.min_tpr)
        
        try:
            full_auc = roc_auc_score(y_true, y_pred)
        except ValueError:
            full_auc = 0.0
        
        # Diagnostic: print prediction distribution
        print(f"\n[Diagnostic] Predictions: min={y_pred.min():.4f}, max={y_pred.max():.4f}, mean={y_pred.mean():.4f}, std={y_pred.std():.4f}")
        print(f"[Diagnostic] Targets: {int(y_true.sum())} positives, {int(len(y_true) - y_true.sum())} negatives")
        
        metrics = {
            "pauc": pauc,
            "auc": full_auc,
            "loss": 0.0,  # Placeholder
            "num_samples": len(y_true),
            "num_positives": int(y_true.sum()),
        }
        
        return metrics
    
    def predict(self) -> Dict[str, np.ndarray]:
        """
        Generate predictions for all validation samples.
        
        Returns:
            Dictionary with predictions, targets, and isic_ids
        """
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_isic_ids = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Predicting"):
                with autocast(enabled=self.use_amp):
                    outputs = self.model.forward_batch(batch, self.device)
                
                all_predictions.append(outputs["predictions"].cpu().numpy())
                all_targets.append(outputs["targets"].cpu().numpy())
                
                # Collect isic_ids
                for isic_id_list in batch["isic_ids"]:
                    all_isic_ids.extend(isic_id_list)
        
        return {
            "predictions": np.concatenate(all_predictions),
            "targets": np.concatenate(all_targets),
            "isic_ids": all_isic_ids,
        }
