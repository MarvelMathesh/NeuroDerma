"""
Fast Training Script with Cached Features
==========================================

This script trains the model using pre-extracted backbone features,
which is 10-20x faster than training with raw images.

Usage:
    1. First extract features:
       python scripts/extract_features.py --data_dir ../isic-2024-challenge
    
    2. Then train:
       python scripts/train_fast.py --data_dir ../isic-2024-challenge
"""

import argparse
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dermagraph.config.config import DermaGraphConfig
from dermagraph.data.cached_dataset import create_cached_dataloaders
from dermagraph.models.dermagraph import DermaGraph
from dermagraph.training.trainer import Trainer
from dermagraph.losses.pauc_dro import CombinedLoss


from dermagraph.training.validation import Validator


class CachedTrainer(Trainer):
    """Trainer that uses cached features for faster training."""
    
    def __init__(self, *args, use_cached: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_cached = use_cached
        
        # Override validator to use cached features
        if use_cached:
            self.validator = Validator(
                self.model,
                self.val_loader,
                self.device,
                self.config,
                use_cached=True,
            )
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch using cached features."""
        from tqdm import tqdm
        
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} Training")
        
        for batch_idx, batch in enumerate(pbar):
            # Forward pass - use cached or regular
            if self.use_cached:
                outputs = self.model.forward_batch_cached(batch, self.device)
            else:
                outputs = self.model.forward_batch(batch, self.device)
            
            # Check for NaN in predictions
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
            
            # Skip if loss is NaN
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\nWarning: NaN/Inf loss at batch {batch_idx}, skipping...")
                self.optimizer.zero_grad()
                continue
            
            # Scale loss for gradient accumulation
            loss = loss / self.training_config.accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Check for NaN gradients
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
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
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
        
        return total_loss / num_batches if num_batches > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Fast training with cached features")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to ISIC data")
    parser.add_argument("--features_file", type=str, default=None, help="Path to features HDF5")
    parser.add_argument("--debug", action="store_true", help="Debug mode (2 epochs)")
    parser.add_argument("--fold", type=int, default=None, help="Train specific fold only")
    
    args = parser.parse_args()
    
    # Setup
    data_dir = Path(args.data_dir)
    config = DermaGraphConfig()
    
    if args.debug:
        config.debug = True
        config.training.max_epochs = 2
    
    # Features path
    features_path = Path(args.features_file) if args.features_file else data_dir / "train-features.hdf5"
    
    if not features_path.exists():
        print(f"ERROR: Features file not found: {features_path}")
        print("Please run: python scripts/extract_features.py --data_dir <path>")
        sys.exit(1)
    
    print(f"Using cached features from: {features_path}")
    
    # Load metadata
    metadata_path = data_dir / config.data.train_csv
    print(f"Loading metadata from {metadata_path}...")
    df = pd.read_csv(metadata_path, low_memory=False)
    
    # Setup cross-validation
    sgkf = StratifiedGroupKFold(n_splits=config.data.n_folds, shuffle=True, random_state=config.data.fold_seed)
    
    folds_to_train = [args.fold] if args.fold is not None else range(config.data.n_folds)
    
    for fold in folds_to_train:
        print(f"\n{'='*60}")
        print(f"Training Fold {fold+1}/{config.data.n_folds}")
        print(f"{'='*60}")
        
        # Get fold splits
        for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(df, df["target"], df["patient_id"])):
            if fold_idx == fold:
                break
        
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        
        print(f"Train samples: {len(train_df):,}")
        print(f"Val samples: {len(val_df):,}")
        print(f"Train positives: {train_df['target'].sum()}")
        print(f"Val positives: {val_df['target'].sum()}")
        
        # Create dataloaders with cached features
        train_loader, val_loader = create_cached_dataloaders(
            config.data,
            train_df,
            val_df,
            features_path,
        )
        
        print(f"Metadata feature dimension: {train_loader.dataset.feature_cols.__len__()}")
        
        # Create model
        model = DermaGraph(config)
        
        # Freeze backbone (not used anyway with cached features)
        model.freeze_backbone()
        
        print(f"\n{'='*50}")
        print(f"Training DermaGraph (Fast Mode) - Fold {fold}")
        print(f"{'='*50}")
        model.print_model_summary()
        
        # Create trainer
        trainer = CachedTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            fold=fold,
            use_cached=True,
        )
        
        # Train
        trainer.train()
        
        # Cleanup
        train_loader.dataset.close()
        val_loader.dataset.close()
        
        # Only train first fold in debug mode
        if config.debug:
            break
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
