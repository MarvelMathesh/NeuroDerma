"""
Test Time Augmentation (TTA) Module
====================================

Applies multiple augmentations at inference time and averages predictions.
Typically provides +0.01-0.02 pAUC improvement.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Any, Callable


class TTAWrapper:
    """
    Test Time Augmentation wrapper for DermaGraph.
    
    Applies geometric transforms at inference and averages predictions.
    """
    
    # Available TTA transforms
    TRANSFORMS = {
        'original': lambda x: x,
        'hflip': lambda x: torch.flip(x, dims=[-1]),  # Horizontal flip
        'vflip': lambda x: torch.flip(x, dims=[-2]),  # Vertical flip
        'hvflip': lambda x: torch.flip(x, dims=[-1, -2]),  # Both flips
        'transpose': lambda x: x.transpose(-1, -2),  # 90° rotation
        'transpose_hflip': lambda x: torch.flip(x.transpose(-1, -2), dims=[-1]),
    }
    
    def __init__(
        self,
        model: nn.Module,
        transforms: List[str] = None,
        use_cached: bool = False,
    ):
        """
        Args:
            model: DermaGraph model
            transforms: List of transform names to apply
            use_cached: Whether to use cached features mode
        """
        self.model = model
        self.use_cached = use_cached
        
        if transforms is None:
            # Default: original + 3 basic flips (4 predictions averaged)
            transforms = ['original', 'hflip', 'vflip', 'hvflip']
        
        self.transforms = transforms
        self.transform_fns = [self.TRANSFORMS[t] for t in transforms]
        
        print(f"[TTA] Using {len(transforms)} augmentations: {transforms}")
    
    @torch.no_grad()
    def predict_batch(
        self,
        batch: Dict[str, Any],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Predict with TTA for a single batch.
        
        For cached features mode, TTA doesn't apply image transforms
        since features are pre-computed. Instead, we only use the original.
        
        For full mode, applies geometric transforms to images.
        """
        self.model.eval()
        
        if self.use_cached:
            # With cached features, TTA on images isn't possible
            # Just return single prediction
            outputs = self.model.forward_batch_cached(batch, device)
            return outputs["predictions"]
        
        # Full mode: apply TTA on images
        all_predictions = []
        
        for transform_fn in self.transform_fns:
            # Apply transform to images
            augmented_batch = self._augment_batch(batch, transform_fn)
            
            # Get predictions
            outputs = self.model.forward_batch(augmented_batch, device)
            all_predictions.append(outputs["predictions"])
        
        # Average predictions
        stacked = torch.stack(all_predictions, dim=0)
        averaged = stacked.mean(dim=0)
        
        return averaged
    
    def _augment_batch(
        self,
        batch: Dict[str, Any],
        transform_fn: Callable,
    ) -> Dict[str, Any]:
        """Apply transform to images in batch."""
        augmented = batch.copy()
        
        # Transform each patient's images
        augmented_images = []
        for images in batch["images"]:
            # images: (N, C, H, W) for one patient
            augmented_images.append(transform_fn(images))
        
        augmented["images"] = augmented_images
        return augmented


class TTAPredictor:
    """
    Full TTA prediction pipeline for validation/test sets.
    """
    
    def __init__(
        self,
        model: nn.Module,
        dataloader,
        device: torch.device,
        transforms: List[str] = None,
        use_cached: bool = False,
    ):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.use_cached = use_cached
        self.tta = TTAWrapper(model, transforms, use_cached)
    
    @torch.no_grad()
    def predict(self) -> Dict[str, np.ndarray]:
        """
        Generate TTA predictions for all samples.
        
        Returns:
            Dictionary with predictions, targets, isic_ids
        """
        from tqdm import tqdm
        
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_isic_ids = []
        
        for batch in tqdm(self.dataloader, desc="TTA Predicting"):
            predictions = self.tta.predict_batch(batch, self.device)
            
            all_predictions.append(predictions.cpu().numpy())
            
            # Get targets
            if self.use_cached:
                targets = torch.cat([t for t in batch["targets"]]).cpu().numpy()
            else:
                targets = torch.cat([t.to(self.device) for t in batch["targets"]]).cpu().numpy()
            all_targets.append(targets)
            
            # Collect isic_ids
            for isic_id_list in batch["isic_ids"]:
                all_isic_ids.extend(isic_id_list)
        
        return {
            "predictions": np.concatenate(all_predictions),
            "targets": np.concatenate(all_targets),
            "isic_ids": all_isic_ids,
        }
