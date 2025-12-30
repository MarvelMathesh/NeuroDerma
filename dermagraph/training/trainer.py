"""
DermaGraph Trainer - Production Grade
======================================

Unified training loop with:
- Mixed precision training (AMP)
- Gradient accumulation
- Learning rate scheduling with warmup
- Early stopping with pAUC monitoring
- Stochastic Weight Averaging (SWA)
- Orthogonality regularization
- Cached feature support
"""

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, LambdaLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from typing import Dict, Optional, Any
from pathlib import Path
import json
from tqdm import tqdm
import time
import math

from dermagraph.config.config import DermaGraphConfig, TrainingConfig
from dermagraph.models.dermagraph import DermaGraph
from dermagraph.losses.pauc_dro import ResearchCombinedLoss
from dermagraph.training.validation import Validator, compute_pauc


class Trainer:
    """
    Production-Grade Trainer for DermaGraph.
    
    Features:
    - Automatic cached vs regular forward detection
    - Mixed precision training (AMP)
    - Gradient accumulation
    - Cosine annealing with warmup
    - Stochastic Weight Averaging (SWA)
    - Orthogonality regularization
    - Early stopping with pAUC monitoring
    """
    
    def __init__(
        self,
        model: DermaGraph,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: DermaGraphConfig,
        fold: int = 0,
        criterion: Optional[nn.Module] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.training_config = config.training
        self.fold = fold
        
        # Auto-detect cached features
        sample_batch = next(iter(train_loader))
        self.use_cached = "features" in sample_batch and "images" not in sample_batch
        
        # Device setup
        if config.device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(config.device)
        
        self.model.to(self.device)
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Scheduler (created after optimizer)
        self.scheduler = self._create_scheduler()
        
        # Loss function
        if criterion is not None:
            self.criterion = criterion
        else:
            self.criterion = ResearchCombinedLoss(
                pauc_weight=self.training_config.pauc_weight,
                focal_weight=self.training_config.focal_weight,
                min_tpr=self.training_config.min_tpr,
                focal_gamma=self.training_config.focal_gamma,
                label_smoothing=self.training_config.label_smoothing,
                diversity_weight=config.concept.diversity_weight,
                orthogonality_weight=getattr(config.concept, 'orthogonality_weight', 0.01),
            )
        
        # Mixed precision
        use_amp = self.training_config.use_amp and self.device.type == "cuda"
        self.scaler = GradScaler('cuda') if use_amp else None
        self.use_amp = use_amp
        
        # SWA configuration (delay scheduler creation until needed)
        self.use_swa = getattr(self.training_config, 'use_swa', True)
        self.swa_start_epoch = getattr(self.training_config, 'swa_start_epoch', None)
        if self.swa_start_epoch is None:
            self.swa_start_epoch = int(self.training_config.max_epochs * 0.75)
        
        self.swa_lr = getattr(self.training_config, 'swa_lr', None)
        if self.swa_lr is None:
            self.swa_lr = self.training_config.learning_rate * 0.1
        
        # Initialize SWA model but delay scheduler
        self.swa_model = AveragedModel(self.model) if self.use_swa else None
        self.swa_scheduler = None  # Created when SWA phase starts
        self.swa_n = 0
        
        # Validation
        self.validator = Validator(
            self.model, self.val_loader, self.device, config,
            use_cached=self.use_cached
        )
        
        # Tracking
        self.best_pauc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = {
            "train_loss": [], "val_loss": [], "val_pauc": [], "val_auc": [],
            "orthogonality_loss": [], "weight_entropy": [], "learning_rate": [],
        }
        
        # Checkpointing
        self.checkpoint_dir = Path(self.training_config.checkpoint_dir) / f"fold_{fold}"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.global_step = 0
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with layer-wise learning rate decay."""
        params = []
        
        # Backbone with lower learning rate (10x lower)
        backbone_lr = self.training_config.learning_rate * 0.1
        params.append({
            "params": self.model.backbone.parameters(),
            "lr": backbone_lr,
            "weight_decay": self.training_config.weight_decay,
        })
        
        # Graph encoder
        params.append({
            "params": self.model.graph_encoder.parameters(),
            "lr": self.training_config.learning_rate,
            "weight_decay": self.training_config.weight_decay,
        })
        
        # Concept head with slightly higher LR (1.5x)
        params.append({
            "params": self.model.concept_head.parameters(),
            "lr": self.training_config.learning_rate * 1.5,
            "weight_decay": self.training_config.weight_decay * 0.1,
        })
        
        return AdamW(params, betas=(0.9, 0.999), eps=1e-8)
    
    def _create_scheduler(self):
        """Create learning rate scheduler with warmup."""
        total_steps = len(self.train_loader) * self.training_config.max_epochs
        warmup_steps = int(total_steps * self.training_config.warmup_ratio)
        
        if self.training_config.scheduler == "cosine":
            # Cosine annealing with warmup
            def lr_lambda(step):
                if step < warmup_steps:
                    return float(step) / float(max(1, warmup_steps))
                progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return max(
                    self.training_config.min_lr / self.training_config.learning_rate,
                    0.5 * (1.0 + math.cos(math.pi * progress))
                )
            return LambdaLR(self.optimizer, lr_lambda)
            
        elif self.training_config.scheduler == "onecycle":
            return OneCycleLR(
                self.optimizer,
                max_lr=self.training_config.learning_rate,
                total_steps=total_steps,
                pct_start=self.training_config.warmup_ratio,
            )
        return None
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_ortho_loss = 0.0
        num_batches = 0
        
        # Update concept temperature schedule
        if hasattr(self.model, 'concept_head') and hasattr(self.model.concept_head, 'update_temperature_schedule'):
            self.model.concept_head.update_temperature_schedule(
                epoch=epoch,
                total_epochs=self.training_config.max_epochs,
                warmup_ratio=getattr(self.config.concept, 'temperature_warmup_ratio', 0.1),
            )
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} Training")
        
        for batch_idx, batch in enumerate(pbar):
            with autocast('cuda', enabled=self.use_amp):
                # Forward pass (auto-detect cached vs regular)
                if self.use_cached:
                    outputs = self.model.forward_batch_cached(
                        batch, self.device, return_orthogonality_loss=True
                    )
                else:
                    outputs = self.model.forward_batch(
                        batch, self.device, return_orthogonality_loss=True
                    )
                
                predictions = outputs["predictions"]
                ortho_loss = outputs.get("orthogonality_loss")
                
                # Skip NaN predictions
                if torch.isnan(predictions).any() or torch.isinf(predictions).any():
                    self.optimizer.zero_grad()
                    continue
                
                # Compute loss
                loss, loss_dict = self.criterion(
                    predictions,
                    outputs["targets"],
                    outputs.get("concepts"),
                    orthogonality_loss=ortho_loss,
                )
                
                # Skip NaN loss
                if torch.isnan(loss) or torch.isinf(loss):
                    self.optimizer.zero_grad()
                    continue
                
                # Scale for gradient accumulation
                loss = loss / self.training_config.accumulation_steps
            
            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient accumulation step
            if (batch_idx + 1) % self.training_config.accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Learning rate scheduling (skip in SWA phase)
                in_swa_phase = self.use_swa and epoch >= self.swa_start_epoch
                if not in_swa_phase and self.scheduler is not None:
                    self.scheduler.step()
                
                self.global_step += 1
            
            total_loss += loss.item() * self.training_config.accumulation_steps
            if ortho_loss is not None:
                total_ortho_loss += ortho_loss.item()
            num_batches += 1
            
            pbar.set_postfix({
                "loss": f"{total_loss / num_batches:.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
            })
        
        # SWA update
        if self.use_swa and epoch >= self.swa_start_epoch:
            self.swa_model.update_parameters(self.model)
            # Create SWA scheduler on first use
            if self.swa_scheduler is None:
                self.swa_scheduler = SWALR(self.optimizer, swa_lr=self.swa_lr)
            self.swa_scheduler.step()
            self.swa_n += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        avg_ortho = total_ortho_loss / max(num_batches, 1)
        
        self.history["train_loss"].append(avg_loss)
        self.history["orthogonality_loss"].append(avg_ortho)
        self.history["learning_rate"].append(self.optimizer.param_groups[0]['lr'])
        
        # Track weight entropy
        weight_entropy = 0.0
        if hasattr(self.model.concept_head, 'logic_layer'):
            logic_layer = self.model.concept_head.logic_layer
            if hasattr(logic_layer, 'get_weight_entropy'):
                weight_entropy = logic_layer.get_weight_entropy().item()
        self.history["weight_entropy"].append(weight_entropy)
        
        return {"loss": avg_loss, "orthogonality": avg_ortho, "weight_entropy": weight_entropy}
    
    def train(self) -> Dict[str, Any]:
        """Full training loop with temperature scheduling and SWA."""
        print(f"\n{'='*60}")
        print(f"Training DermaGraph (Research Grade) - Fold {self.fold}")
        print(f"{'='*60}")
        self.model.print_model_summary()
        print(f"AMP Enabled: {self.use_amp}")
        print(f"Concept Diversity Weight: {self.config.concept.diversity_weight}")
        print(f"Orthogonality Weight: {getattr(self.config.concept, 'orthogonality_weight', 0.01)}")
        print(f"Temperature Schedule: {self.config.concept.temperature_schedule}")
        print(f"SWA Enabled: {self.use_swa} (start epoch: {self.swa_start_epoch})")
        
        start_time = time.time()
        
        for epoch in range(self.training_config.max_epochs):
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validator.validate()
            val_pauc = val_metrics["pauc"]
            
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_pauc"].append(val_pauc)
            self.history["val_auc"].append(val_metrics["auc"])
            
            # Get current concept temperatures for logging
            concept_temps = {}
            if hasattr(self.model, 'concept_head') and hasattr(self.model.concept_head, 'get_temperatures'):
                concept_temps = self.model.concept_head.get_temperatures()
            
            print(f"\nEpoch {epoch+1}/{self.training_config.max_epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | Ortho: {train_metrics['orthogonality']:.4f}")
            print(f"  Weight Entropy: {train_metrics['weight_entropy']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Val pAUC: {val_pauc:.5f}")
            print(f"  Val AUC: {val_metrics['auc']:.5f}")
            
            if self.use_swa and epoch >= self.swa_start_epoch:
                print(f"  SWA Updates: {self.swa_n}")
            
            # Check improvement
            if val_pauc > self.best_pauc + self.training_config.min_delta:
                self.best_pauc = val_pauc
                self.best_epoch = epoch
                self.patience_counter = 0
                
                self._save_checkpoint(epoch, val_pauc, is_best=True)
                print(f"  ✓ New best pAUC: {val_pauc:.5f}")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.training_config.patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
            
            if (epoch + 1) % 5 == 0:
                self._save_checkpoint(epoch, val_pauc, is_best=False)
        
        # Finalize SWA: update batch norm statistics
        if self.use_swa and self.swa_n > 0:
            print("\nUpdating SWA batch norm statistics...")
            update_bn(self.train_loader, self.swa_model, device=self.device)
            
            # Validate SWA model
            self.validator.model = self.swa_model
            swa_metrics = self.validator.validate()
            print(f"SWA Model - pAUC: {swa_metrics['pauc']:.5f}, AUC: {swa_metrics['auc']:.5f}")
            
            self._save_swa_checkpoint(swa_metrics["pauc"])
            self.validator.model = self.model  # Reset
        
        elapsed = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training Complete")
        print(f"Best pAUC: {self.best_pauc:.5f} (epoch {self.best_epoch+1})")
        print(f"Total time: {elapsed/60:.1f} minutes")
        print(f"{'='*60}\n")
        
        self._save_history()
        
        return self.history
    
    def _save_checkpoint(self, epoch: int, pauc: float, is_best: bool):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "pauc": pauc,
            "config": self.config,
            "best_pauc": self.best_pauc,
        }
        
        if is_best:
            path = self.checkpoint_dir / "best_model.pt"
        else:
            path = self.checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"
        
        torch.save(checkpoint, path)
    
    def _save_swa_checkpoint(self, pauc: float):
        """Save SWA model checkpoint."""
        if self.swa_model is None:
            return
        
        checkpoint = {
            "model_state_dict": self.swa_model.state_dict(),
            "pauc": pauc,
            "config": self.config,
            "swa_updates": self.swa_n,
        }
        
        path = self.checkpoint_dir / "swa_model.pt"
        torch.save(checkpoint, path)
        print(f"Saved SWA checkpoint to {path}")
    
    def _save_history(self):
        """Save training history."""
        path = self.checkpoint_dir / "history.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']+1}")
        print(f"pAUC: {checkpoint['pauc']:.5f}")
