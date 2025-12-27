"""
DermaGraph Trainer
==================

Full training loop with mixed precision, gradient accumulation,
learning rate scheduling, and comprehensive logging.
"""

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from typing import Dict, Optional, Any
from pathlib import Path
import json
from tqdm import tqdm
import time

from dermagraph.config.config import DermaGraphConfig, TrainingConfig
from dermagraph.models.dermagraph import DermaGraph
from dermagraph.losses.pauc_dro import CombinedLoss
from dermagraph.training.validation import Validator, compute_pauc


class Trainer:
    """
    Trainer for DermaGraph model.
    
    Features:
    - Mixed precision training (AMP)
    - Gradient accumulation for effective larger batch sizes
    - Learning rate warmup and cosine annealing
    - Early stopping with pAUC monitoring
    - Model checkpointing
    - Comprehensive logging
    """
    
    def __init__(
        self,
        model: DermaGraph,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: DermaGraphConfig,
        fold: int = 0,
    ):
        """
        Args:
            model: DermaGraph model
            train_loader: Training dataloader
            val_loader: Validation dataloader
            config: Full configuration
            fold: Fold number for cross-validation
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.training_config = config.training
        self.fold = fold
        
        # Device - auto-detect if CUDA is available
        if config.device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(config.device)
        
        self.model.to(self.device)
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Scheduler
        self.scheduler = self._create_scheduler()
        
        # Loss function - use stable weights fo training
        self.criterion = CombinedLoss(
            pauc_weight=0.3,   # Lower for stability
            focal_weight=0.7,  # Higher for stability
            min_tpr=self.training_config.min_tpr,
            focal_gamma=self.training_config.focal_gamma,
        )
        
        # Mixed precision (only on CUDA)
        use_amp = self.training_config.use_amp and self.device.type == "cuda"
        self.scaler = GradScaler('cuda') if use_amp else None
        self.use_amp = use_amp
        
        # Validation
        self.validator = Validator(self.model, self.val_loader, self.device, config)
        
        # Tracking
        self.best_pauc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = {"train_loss": [], "val_loss": [], "val_pauc": []}
        
        # Checkpointing
        self.checkpoint_dir = Path(self.training_config.checkpoint_dir) / f"fold_{fold}"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Global step counter
        self.global_step = 0
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with layer-wise learning rate decay."""
        params = []
        
        # Backbone with lower learning rate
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
        
        # Concept head
        params.append({
            "params": self.model.concept_head.parameters(),
            "lr": self.training_config.learning_rate,
            "weight_decay": self.training_config.weight_decay,
        })
        
        return AdamW(params)
    
    def _create_scheduler(self):
        """Create learning rate scheduler."""
        total_steps = len(self.train_loader) * self.training_config.max_epochs
        warmup_steps = int(total_steps * self.training_config.warmup_ratio)
        
        if self.training_config.scheduler == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps - warmup_steps,
                eta_min=self.training_config.min_lr,
            )
        elif self.training_config.scheduler == "onecycle":
            return OneCycleLR(
                self.optimizer,
                max_lr=self.training_config.learning_rate,
                total_steps=total_steps,
                pct_start=self.training_config.warmup_ratio,
            )
        else:
            return None
    
    def train_epoch(self, epoch: int) -> float:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} Training")
        
        for batch_idx, batch in enumerate(pbar):
            # Forward pass
            with autocast('cuda', enabled=self.use_amp):
                outputs = self.model.forward_batch(batch, self.device)
                
                # CRITICAL: Check for NaN in predictions BEFORE loss computation
                # This prevents corrupted gradients from being computed
                predictions = outputs["predictions"]
                if torch.isnan(predictions).any() or torch.isinf(predictions).any():
                    print(f"\nWarning: NaN/Inf in predictions at batch {batch_idx}, skipping...")
                    self.optimizer.zero_grad()
                    continue
                
                loss, loss_dict = self.criterion(
                    predictions,
                    outputs["targets"],
                    outputs.get("concepts"),
                )
                
                # Skip if loss is NaN (additional safety check)
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"\nWarning: NaN/Inf loss at batch {batch_idx}, skipping...")
                    self.optimizer.zero_grad()
                    continue
                
                # Scale loss for gradient accumulation
                loss = loss / self.training_config.accumulation_steps
            
            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Check for NaN gradients and skip if found
            has_nan_grad = False
            for param in self.model.parameters():
                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    has_nan_grad = True
                    break
            
            if has_nan_grad:
                print(f"\nWarning: NaN gradients at batch {batch_idx}, zeroing grads...")
                self.optimizer.zero_grad()
                continue
            
            # Gradient accumulation
            if (batch_idx + 1) % self.training_config.accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                
                # Gradient clipping to prevent explosion
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                if self.scheduler is not None:
                    self.scheduler.step()
                
                self.global_step += 1
            
            # Tracking
            total_loss += loss.item() * self.training_config.accumulation_steps
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{total_loss / num_batches:.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
            })
        
        avg_loss = total_loss / num_batches
        self.history["train_loss"].append(avg_loss)
        
        return avg_loss
    
    def train(self) -> Dict[str, Any]:
        """
        Full training loop.
        
        Returns:
            Training history dictionary
        """
        print(f"\n{'='*50}")
        print(f"Training DermaGraph - Fold {self.fold}")
        print(f"{'='*50}")
        self.model.print_model_summary()
        
        start_time = time.time()
        
        for epoch in range(self.training_config.max_epochs):
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validator.validate()
            val_pauc = val_metrics["pauc"]
            
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_pauc"].append(val_pauc)
            
            # Print metrics
            print(f"\nEpoch {epoch+1}/{self.training_config.max_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Val pAUC: {val_pauc:.5f}")
            
            # Check for improvement
            if val_pauc > self.best_pauc + self.training_config.min_delta:
                self.best_pauc = val_pauc
                self.best_epoch = epoch
                self.patience_counter = 0
                
                # Save best model
                self._save_checkpoint(epoch, val_pauc, is_best=True)
                print(f"  ✓ New best pAUC: {val_pauc:.5f}")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.training_config.patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
            
            # Periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self._save_checkpoint(epoch, val_pauc, is_best=False)
        
        # Training complete
        elapsed = time.time() - start_time
        print(f"\n{'='*50}")
        print(f"Training Complete")
        print(f"Best pAUC: {self.best_pauc:.5f} (epoch {self.best_epoch+1})")
        print(f"Total time: {elapsed/60:.1f} minutes")
        print(f"{'='*50}\n")
        
        # Save history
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
        }
        
        if is_best:
            path = self.checkpoint_dir / "best_model.pt"
        else:
            path = self.checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"
        
        torch.save(checkpoint, path)
    
    def _save_history(self):
        """Save training history."""
        path = self.checkpoint_dir / "history.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']+1}")
        print(f"pAUC: {checkpoint['pauc']:.5f}")
