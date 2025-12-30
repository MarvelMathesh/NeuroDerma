"""
Test-Time Augmentation (TTA) for DermaGraph
===========================================

Research-grade TTA with:
- Multi-scale inference
- Geometric augmentations (flip, rotate)
- Prediction aggregation strategies
- Uncertainty-aware weighting
- Confidence calibration integration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Callable
import numpy as np


class TTATransforms:
    """
    Test-time augmentation transforms for lesion images.
    
    Includes geometric transforms that are reasonable for dermoscopy:
    - Horizontal/vertical flips
    - 90° rotations
    - Multi-scale (not too aggressive, dermoscopy is standardized)
    """
    
    @staticmethod
    def identity(x: torch.Tensor) -> torch.Tensor:
        """No transformation."""
        return x
    
    @staticmethod
    def hflip(x: torch.Tensor) -> torch.Tensor:
        """Horizontal flip."""
        return x.flip(-1)
    
    @staticmethod
    def vflip(x: torch.Tensor) -> torch.Tensor:
        """Vertical flip."""
        return x.flip(-2)
    
    @staticmethod
    def rotate90(x: torch.Tensor) -> torch.Tensor:
        """Rotate 90 degrees clockwise."""
        return x.transpose(-2, -1).flip(-1)
    
    @staticmethod
    def rotate180(x: torch.Tensor) -> torch.Tensor:
        """Rotate 180 degrees."""
        return x.flip(-1).flip(-2)
    
    @staticmethod
    def rotate270(x: torch.Tensor) -> torch.Tensor:
        """Rotate 270 degrees (90 counter-clockwise)."""
        return x.transpose(-2, -1).flip(-2)
    
    @staticmethod
    def scale_up(x: torch.Tensor, factor: float = 1.1) -> torch.Tensor:
        """Scale up (center crop after scaling)."""
        _, _, h, w = x.shape
        new_h, new_w = int(h * factor), int(w * factor)
        scaled = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
        # Center crop back to original size
        start_h, start_w = (new_h - h) // 2, (new_w - w) // 2
        return scaled[:, :, start_h:start_h+h, start_w:start_w+w]
    
    @staticmethod
    def scale_down(x: torch.Tensor, factor: float = 0.9) -> torch.Tensor:
        """Scale down (pad to original size)."""
        _, _, h, w = x.shape
        new_h, new_w = int(h * factor), int(w * factor)
        scaled = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
        # Pad back to original size
        pad_h, pad_w = (h - new_h) // 2, (w - new_w) // 2
        return F.pad(scaled, (pad_w, w - new_w - pad_w, pad_h, h - new_h - pad_h))
    
    @classmethod
    def get_transforms(cls, level: str = "medium") -> List[Callable]:
        """
        Get list of transforms based on augmentation level.
        
        Args:
            level: "light" (flips only), "medium" (+ rotations), "heavy" (+ scale)
            
        Returns:
            List of transform functions
        """
        transforms = [cls.identity]
        
        if level in ("light", "medium", "heavy"):
            transforms.extend([cls.hflip, cls.vflip])
        
        if level in ("medium", "heavy"):
            transforms.extend([cls.rotate90, cls.rotate180, cls.rotate270])
        
        if level == "heavy":
            transforms.extend([cls.scale_up, cls.scale_down])
        
        return transforms


class TTAPredictor(nn.Module):
    """
    Test-Time Augmentation predictor for DermaGraph.
    
    Features:
    - Configurable augmentation strategies
    - Multiple aggregation methods
    - Uncertainty-aware weighting
    - Memory-efficient batch processing
    """
    
    def __init__(
        self,
        model: nn.Module,
        tta_level: str = "medium",
        aggregation: str = "mean",
        use_uncertainty_weighting: bool = False,
        temperature: float = 1.0,
    ):
        """
        Args:
            model: DermaGraph model
            tta_level: "light", "medium", or "heavy"
            aggregation: "mean", "median", "max", or "weighted"
            use_uncertainty_weighting: Weight predictions by inverse uncertainty
            temperature: Temperature for calibration
        """
        super().__init__()
        self.model = model
        self.transforms = TTATransforms.get_transforms(tta_level)
        self.aggregation = aggregation
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.temperature = temperature
        
        # Learnable aggregation weights (for "weighted" mode)
        self.n_transforms = len(self.transforms)
        if aggregation == "weighted":
            self.transform_weights = nn.Parameter(
                torch.ones(self.n_transforms) / self.n_transforms
            )
    
    def forward(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with TTA.
        
        Note: TTA only applies to images, not to graph structure.
        """
        self.model.eval()
        
        all_predictions = []
        all_concepts = {name: [] for name in self.model.concept_head.CONCEPT_NAMES}
        
        with torch.no_grad():
            for transform in self.transforms:
                # Apply transform to images
                aug_images = transform(images)
                
                # Forward pass (model handles backbone internally)
                outputs = self.model.forward(
                    aug_images, metadata, positions, edge_index
                )
                
                all_predictions.append(outputs["predictions"])
                
                for name, value in outputs["concepts"].items():
                    all_concepts[name].append(value)
        
        # Stack predictions: (n_transforms, N)
        predictions_stack = torch.stack(all_predictions, dim=0)
        
        # Aggregate predictions
        if self.aggregation == "mean":
            predictions = predictions_stack.mean(dim=0)
        elif self.aggregation == "median":
            predictions = predictions_stack.median(dim=0).values
        elif self.aggregation == "max":
            predictions = predictions_stack.max(dim=0).values
        elif self.aggregation == "weighted":
            weights = F.softmax(self.transform_weights, dim=0)
            predictions = (predictions_stack * weights.view(-1, 1)).sum(dim=0)
        else:
            predictions = predictions_stack.mean(dim=0)
        
        # Compute uncertainty from TTA
        tta_uncertainty = predictions_stack.std(dim=0)
        
        # Apply temperature calibration
        predictions = torch.sigmoid(
            torch.logit(predictions.clamp(1e-7, 1-1e-7)) / self.temperature
        )
        
        # Aggregate concepts (simple mean)
        concepts = {}
        for name, values in all_concepts.items():
            concepts[name] = torch.stack(values, dim=0).mean(dim=0)
        
        return {
            "predictions": predictions,
            "concepts": concepts,
            "tta_uncertainty": tta_uncertainty,
            "n_augmentations": self.n_transforms,
        }
    
    def forward_cached(
        self,
        features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with cached features.
        
        Note: Since features are pre-computed, TTA cannot be applied to images.
        Instead, we use MC-Dropout or feature perturbation for uncertainty.
        """
        self.model.eval()
        
        # For cached features, fall back to single forward pass
        # (TTA requires raw images)
        outputs = self.model.forward_cached(
            features, metadata, positions, edge_index
        )
        
        return {
            "predictions": outputs["predictions"],
            "concepts": outputs["concepts"],
            "tta_uncertainty": torch.zeros_like(outputs["predictions"]),
            "n_augmentations": 1,
        }
    
    def forward_with_mc_dropout(
        self,
        features: torch.Tensor,
        metadata: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        n_samples: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with MC-Dropout for uncertainty estimation.
        
        This is useful when using cached features where TTA cannot be applied.
        """
        # Use model's built-in MC-Dropout if available
        if hasattr(self.model, 'forward_with_uncertainty'):
            return self.model.forward_with_uncertainty(
                features, metadata, positions, edge_index, n_samples
            )
        
        # Fallback: manual MC-Dropout
        self.model.train()  # Enable dropout
        
        all_predictions = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                outputs = self.model.forward_cached(
                    features, metadata, positions, edge_index
                )
                all_predictions.append(outputs["predictions"])
        
        self.model.eval()
        
        predictions_stack = torch.stack(all_predictions, dim=0)
        
        return {
            "predictions": predictions_stack.mean(dim=0),
            "predictions_std": predictions_stack.std(dim=0),
            "uncertainty": predictions_stack.std(dim=0),
            "n_samples": n_samples,
        }


class ConfidenceCalibrator(nn.Module):
    """
    Post-hoc confidence calibration using temperature scaling.
    
    Fits on validation set after training to improve calibration.
    """
    
    def __init__(self, initial_temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(initial_temperature))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling."""
        return torch.sigmoid(logits / self.temperature)
    
    def fit(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        max_iter: int = 100,
        lr: float = 0.01,
    ) -> float:
        """
        Fit temperature on validation set.
        
        Args:
            predictions: Uncalibrated predictions (probabilities)
            targets: Ground truth labels
            max_iter: Maximum optimization iterations
            lr: Learning rate for optimization
            
        Returns:
            Optimal temperature value
        """
        # Convert predictions to logits
        logits = torch.logit(predictions.clamp(1e-7, 1-1e-7))
        
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        
        def closure():
            optimizer.zero_grad()
            calibrated = self.forward(logits)
            loss = F.binary_cross_entropy(calibrated, targets.float())
            loss.backward()
            return loss
        
        optimizer.step(closure)
        
        return self.temperature.item()
    
    def get_ece(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        n_bins: int = 15,
    ) -> float:
        """
        Compute Expected Calibration Error.
        
        Args:
            predictions: Calibrated predictions
            targets: Ground truth labels
            n_bins: Number of bins for calibration
            
        Returns:
            ECE score (lower is better)
        """
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = torch.tensor(0.0)
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (predictions > bin_lower) & (predictions <= bin_upper)
            prop_in_bin = in_bin.float().mean()
            
            if prop_in_bin > 0:
                avg_confidence = predictions[in_bin].mean()
                avg_accuracy = targets[in_bin].float().mean()
                ece += torch.abs(avg_confidence - avg_accuracy) * prop_in_bin
        
        return ece.item()


def ensemble_tta_predictions(
    predictions_list: List[torch.Tensor],
    uncertainties_list: Optional[List[torch.Tensor]] = None,
    method: str = "mean",
) -> Dict[str, torch.Tensor]:
    """
    Ensemble multiple TTA prediction sets.
    
    Args:
        predictions_list: List of prediction tensors from different runs
        uncertainties_list: Optional list of uncertainty tensors
        method: "mean", "weighted_by_uncertainty", or "rank_average"
        
    Returns:
        Ensembled predictions and uncertainty
    """
    predictions_stack = torch.stack(predictions_list, dim=0)
    
    if method == "mean":
        final_predictions = predictions_stack.mean(dim=0)
        
    elif method == "weighted_by_uncertainty" and uncertainties_list is not None:
        uncertainties = torch.stack(uncertainties_list, dim=0)
        # Weight by inverse uncertainty (more certain = higher weight)
        weights = 1.0 / (uncertainties + 1e-6)
        weights = weights / weights.sum(dim=0, keepdim=True)
        final_predictions = (predictions_stack * weights).sum(dim=0)
        
    elif method == "rank_average":
        # Rank-average: convert to ranks, average, convert back
        n_samples = predictions_stack.size(1)
        ranks = torch.zeros_like(predictions_stack)
        
        for i in range(predictions_stack.size(0)):
            _, idx = predictions_stack[i].sort()
            ranks[i, idx] = torch.arange(n_samples, dtype=torch.float)
        
        avg_ranks = ranks.mean(dim=0)
        final_predictions = avg_ranks / n_samples
        
    else:
        final_predictions = predictions_stack.mean(dim=0)
    
    # Ensemble uncertainty (std across models)
    ensemble_uncertainty = predictions_stack.std(dim=0)
    
    return {
        "predictions": final_predictions,
        "ensemble_uncertainty": ensemble_uncertainty,
        "n_models": len(predictions_list),
    }
