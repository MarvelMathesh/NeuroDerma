"""
NeuroDerma Training Script
==========================

Training script for the publication-ready architecture.
"""

import argparse
import sys
from pathlib import Path
import random
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold

from dermagraph.config.neuroderma_config import NeuroDermaFullConfig, ModelConfig
from dermagraph.models.neuroderma import NeuroDerma, NeuroDermaConfig
from dermagraph.data.cached_dataset import CachedFeatureDataset, cached_collate_fn
from dermagraph.training.validation import compute_pauc


def seed_everything(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def create_loss_fn(config):
    """Create loss function based on config."""
    if config.training.loss_type == "bce":
        return nn.BCELoss()
    elif config.training.loss_type == "focal":
        from dermagraph.losses.pauc_dro import FocalLoss
        return FocalLoss(
            alpha=config.training.focal_alpha,
            gamma=config.training.focal_gamma,
        )
    elif config.training.loss_type == "pauc_dro":
        from dermagraph.losses.pauc_dro import CombinedLoss
        return CombinedLoss(min_tpr=config.training.min_tpr)
    else:
        raise ValueError(f"Unknown loss: {config.training.loss_type}")


def train_epoch(model, loader, criterion, optimizer, scaler, device, config):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(loader, desc="Training")
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(pbar):
        with autocast(device_type='cuda', enabled=config.training.use_amp):
            outputs = model.forward_batch(batch, device)
            
            predictions = outputs["predictions"]
            targets = outputs["targets"]
            
            if torch.isnan(predictions).any():
                continue
            
            loss = criterion(predictions, targets)
            loss = loss / config.training.accumulation_steps
        
        scaler.scale(loss).backward()
        
        if (batch_idx + 1) % config.training.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += loss.item() * config.training.accumulation_steps
        num_batches += 1
        
        pbar.set_postfix({"loss": total_loss / num_batches})
    
    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(model, loader, device, min_tpr=0.80):
    """Validate and compute pAUC."""
    model.eval()
    all_preds, all_targets = [], []
    
    for batch in tqdm(loader, desc="Validating", leave=False):
        outputs = model.forward_batch(batch, device)
        all_preds.append(outputs["predictions"].cpu().numpy())
        all_targets.append(outputs["targets"].cpu().numpy())
    
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    
    pauc = compute_pauc(targets, preds, min_tpr)
    return pauc, preds, targets


def train_fold(config, df, fold, features_path, device):
    """Train single fold."""
    print(f"\n{'='*60}")
    print(f"Training Fold {fold}")
    print(f"{'='*60}")
    
    # Split data
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    val_df = df[df["fold"] == fold].reset_index(drop=True)
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Create datasets
    train_dataset = CachedFeatureDataset(
        features_path, train_df, config.data, is_train=True
    )
    val_dataset = CachedFeatureDataset(
        features_path, val_df, config.data, is_train=False
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.training.batch_size,
        shuffle=False, num_workers=0, collate_fn=cached_collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=0, collate_fn=cached_collate_fn
    )
    
    # Create model
    model_config = NeuroDermaConfig(
        backbone_name=config.model.backbone_name,
        embed_dim=config.model.expected_embed_dim,
        aggregator=config.model.aggregator,
        hidden_dim=config.model.hidden_dim,
        num_heads=config.model.num_heads,
        dropout=config.model.dropout,
    )
    model = NeuroDerma(model_config).to(device)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.training.max_epochs, eta_min=config.training.min_lr
    )
    
    criterion = create_loss_fn(config)
    scaler = GradScaler(enabled=config.training.use_amp)
    
    # Training loop
    best_pauc = 0.0
    best_epoch = 0
    patience_counter = 0
    history = {"train_loss": [], "val_pauc": []}
    
    checkpoint_dir = Path(config.training.checkpoint_dir) / f"fold_{fold}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(config.training.max_epochs):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, config
        )
        
        val_pauc, _, _ = validate(model, val_loader, device, config.training.min_tpr)
        
        scheduler.step()
        
        history["train_loss"].append(train_loss)
        history["val_pauc"].append(val_pauc)
        
        print(f"Epoch {epoch+1}: loss={train_loss:.4f}, pAUC={val_pauc:.5f}")
        
        if val_pauc > best_pauc + config.training.min_delta:
            best_pauc = val_pauc
            best_epoch = epoch
            patience_counter = 0
            
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": model_config,
                "epoch": epoch,
                "pauc": val_pauc,
            }, checkpoint_dir / "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= config.training.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Save history
    with open(checkpoint_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    
    train_dataset.close()
    val_dataset.close()
    
    return {"fold": fold, "best_pauc": best_pauc, "best_epoch": best_epoch}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--features_file", type=str, default=None)
    parser.add_argument("--aggregator", type=str, default="abmil",
                       choices=["mean", "abmil", "transmil", "clam"])
    parser.add_argument("--backbone", type=str, default="eva02_large",
                       choices=["eva02_small", "eva02_large", "efficientnet_b4", "resnet50"])
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--loss", type=str, default="focal",
                       choices=["bce", "focal", "pauc_dro"])
    args = parser.parse_args()
    
    # Load config
    config = NeuroDermaFullConfig()
    config.data.data_dir = args.data_dir
    config.model.aggregator = args.aggregator
    config.model.backbone = args.backbone
    config.training.loss_type = args.loss
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model: {args.backbone} + {args.aggregator}")
    print(f"Loss: {args.loss}")
    
    seed_everything(config.seed)
    
    # Load data
    data_dir = Path(args.data_dir)
    df = pd.read_csv(data_dir / config.data.train_csv, low_memory=False)
    
    features_path = args.features_file or data_dir / config.data.features_file
    
    # Create folds
    sgkf = StratifiedGroupKFold(
        n_splits=config.data.n_folds, shuffle=True, random_state=config.data.fold_seed
    )
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df["target"], df["patient_id"])):
        df.loc[val_idx, "fold"] = fold
    
    # Train folds
    folds = [int(f) for f in args.folds.split(",")]
    results = []
    
    for fold in folds:
        result = train_fold(config, df, fold, features_path, device)
        results.append(result)
    
    # Summary
    print("\n" + "="*60)
    print("Results Summary")
    print("="*60)
    
    paucs = [r["best_pauc"] for r in results]
    for r in results:
        print(f"Fold {r['fold']}: pAUC={r['best_pauc']:.5f} (epoch {r['best_epoch']+1})")
    
    print(f"\nMean pAUC: {np.mean(paucs):.5f} ± {np.std(paucs):.5f}")


if __name__ == "__main__":
    main()
