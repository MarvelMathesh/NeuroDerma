"""
DermaGraph Training Script
==========================

Clean training script with proper config loading and unified trainer.

Usage:
    python scripts/train.py --data_dir ./isic-2024-challenge --fold 0
    python scripts/train.py --config configs/default.yaml --fold 0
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
from dermagraph.training.validation import Validator


def main():
    parser = argparse.ArgumentParser(description="Train DermaGraph model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to ISIC data")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--features_file", type=str, default=None, help="Path to features HDF5")
    parser.add_argument("--debug", action="store_true", help="Debug mode (2 epochs)")
    parser.add_argument("--fold", type=int, default=None, help="Train specific fold only")
    
    args = parser.parse_args()
    
    # Load configuration from YAML
    config_path = Path(args.config)
    if config_path.exists():
        print(f"Loading config from: {config_path}")
        config = DermaGraphConfig.from_yaml(str(config_path))
    else:
        print(f"Config file not found: {config_path}, using defaults")
        config = DermaGraphConfig()
    
    # Override data_dir from command line
    config.data.data_dir = args.data_dir
    data_dir = Path(args.data_dir)
    
    if args.debug:
        config.debug = True
        config.training.max_epochs = 2
        print("Debug mode enabled: 2 epochs only")
    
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
        
        # Get metadata dimension from dataset
        metadata_dim = len(train_loader.dataset.feature_cols)
        print(f"Metadata feature dimension: {metadata_dim}")
        
        # Create model with correct metadata dimension
        model = DermaGraph(config, metadata_dim=metadata_dim)
        
        # Freeze backbone (not used with cached features)
        model.freeze_backbone()
        
        print(f"\n{'='*50}")
        print(f"Training DermaGraph - Fold {fold}")
        print(f"{'='*50}")
        model.print_model_summary()
        
        # Create trainer (uses cached features automatically)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            fold=fold,
        )
        
        # Override validator to use cached features
        trainer.validator = Validator(
            model,
            val_loader,
            trainer.device,
            config,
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
