"""
Unified Prediction Script
=========================

Single entry point for all inference modes:
- Neural model only
- Neural + GBDT ensemble  
- Single fold or multi-fold

Usage:
    # Single fold neural
    python scripts/predict.py --data_dir ../isic-2024-challenge --fold 0
    
    # All folds neural ensemble
    python scripts/predict.py --data_dir ../isic-2024-challenge --ensemble
    
    # Neural + GBDT ensemble
    python scripts/predict.py --data_dir ../isic-2024-challenge --ensemble --gbdt
"""

import argparse
import sys
from pathlib import Path
import pickle

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import rankdata

from dermagraph.config.config import DermaGraphConfig
from dermagraph.data.cached_dataset import CachedFeatureDataset, cached_collate_fn
from dermagraph.models.dermagraph import DermaGraph
from dermagraph.training.validation import compute_pauc


def load_model(checkpoint_path: Path, config: DermaGraphConfig, device: torch.device) -> DermaGraph:
    """Load trained neural model."""
    model = DermaGraph(config)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def predict_neural(model: DermaGraph, dataloader, device: torch.device) -> np.ndarray:
    """Generate predictions from neural model."""
    model.eval()
    all_predictions = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Neural", leave=False):
            outputs = model.forward_batch_cached(batch, device)
            all_predictions.append(outputs["predictions"].cpu().numpy())
    
    return np.concatenate(all_predictions)


def predict_gbdt(model, X: np.ndarray, model_type: str) -> np.ndarray:
    """Generate predictions from GBDT model."""
    if model_type == "xgboost":
        import xgboost as xgb
        dmat = xgb.DMatrix(X)
        return model.predict(dmat)
    elif model_type == "catboost":
        return model.predict_proba(X)[:, 1]
    else:  # lightgbm
        return model.predict(X)


def extract_features(model: DermaGraph, dataloader, device: torch.device) -> tuple:
    """Extract embeddings for GBDT."""
    model.eval()
    all_emb, all_dev, all_meta = [], [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting", leave=False):
            for i in range(len(batch["features"])):
                features = batch["features"][i].to(device)
                metadata = batch["metadata"][i].to(device)
                positions = batch["positions"][i].to(device)
                edge_index = batch["edge_index"][i].to(device)
                
                outputs = model.forward_cached(features, metadata, positions, edge_index)
                
                all_emb.append(outputs["embeddings"].cpu().numpy())
                all_dev.append(outputs["deviation"].cpu().numpy())
                all_meta.append(batch["metadata"][i].numpy())
    
    return np.vstack(all_emb), np.vstack(all_dev), np.vstack(all_meta)


def rank_average(predictions_list: list) -> np.ndarray:
    """Rank-average predictions."""
    n_samples = len(predictions_list[0])
    ranks = np.array([rankdata(p, method='average') for p in predictions_list])
    avg_ranks = ranks.mean(axis=0)
    return (avg_ranks - 1) / (n_samples - 1)


def main():
    parser = argparse.ArgumentParser(description="DermaGraph Prediction")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--gbdt_dir", type=str, default="gbdt_models")
    parser.add_argument("--features_file", type=str, default=None)
    parser.add_argument("--fold", type=int, default=None, help="Single fold (default: all)")
    parser.add_argument("--ensemble", action="store_true", help="Ensemble all folds")
    parser.add_argument("--gbdt", action="store_true", help="Include GBDT models")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    gbdt_dir = Path(args.gbdt_dir)
    config = DermaGraphConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    features_path = Path(args.features_file) if args.features_file else data_dir / "train-features.hdf5"
    
    print(f"Device: {device}")
    print(f"Features: {features_path}")
    print(f"Mode: {'Ensemble' if args.ensemble else f'Fold {args.fold}'}")
    print(f"GBDT: {args.gbdt}")
    
    # Load metadata
    df = pd.read_csv(data_dir / config.data.train_csv, low_memory=False)
    
    # Setup CV
    sgkf = StratifiedGroupKFold(n_splits=config.data.n_folds, shuffle=True, random_state=config.data.fold_seed)
    
    folds = range(config.data.n_folds) if args.ensemble else [args.fold or 0]
    
    all_predictions = []
    all_targets = None
    
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(df, df["target"], df["patient_id"])):
        if fold not in folds:
            continue
            
        model_path = checkpoint_dir / f"fold_{fold}" / "best_model.pt"
        if not model_path.exists():
            print(f"Fold {fold}: No checkpoint, skipping")
            continue
        
        print(f"\nFold {fold}:")
        
        # Load data
        val_df = df.iloc[val_idx].reset_index(drop=True)
        from torch.utils.data import DataLoader
        val_dataset = CachedFeatureDataset(features_path, val_df, config.data, is_train=False)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=cached_collate_fn)
        
        # Load model
        model = load_model(model_path, config, device)
        
        # Neural predictions
        neural_pred = predict_neural(model, val_loader, device)
        fold_preds = [neural_pred]
        
        # GBDT predictions
        if args.gbdt:
            emb, dev, meta = extract_features(model, val_loader, device)
            X = np.hstack([emb, dev, meta])
            
            for gbdt_type in ["lightgbm", "catboost", "xgboost"]:
                gbdt_path = gbdt_dir / f"{gbdt_type}_fold{fold}.pkl"
                if gbdt_path.exists():
                    with open(gbdt_path, "rb") as f:
                        gbdt_model = pickle.load(f)
                    gbdt_pred = predict_gbdt(gbdt_model, X, gbdt_type)
                    fold_preds.append(gbdt_pred)
                    print(f"  + {gbdt_type}")
        
        # Combine fold predictions
        if len(fold_preds) > 1:
            fold_ensemble = rank_average(fold_preds)
        else:
            fold_ensemble = neural_pred
        
        all_predictions.append(fold_ensemble)
        
        # Get targets
        if all_targets is None:
            all_targets = []
            for batch in val_loader:
                for t in batch["targets"]:
                    all_targets.extend(t.numpy().tolist())
            all_targets = np.array(all_targets)
        
        # Fold pAUC
        pauc = compute_pauc(all_targets, fold_ensemble, config.training.min_tpr)
        print(f"  pAUC: {pauc:.5f}")
        
        val_dataset.close()
        del model
        torch.cuda.empty_cache()
    
    # Final ensemble
    if len(all_predictions) > 1:
        final_pred = rank_average(all_predictions)
        final_pauc = compute_pauc(all_targets, final_pred, config.training.min_tpr)
        print(f"\n{'='*50}")
        print(f"Final Ensemble pAUC: {final_pauc:.5f}")
        print(f"{'='*50}")
    
    # Save output
    if args.output:
        output_df = pd.DataFrame({"prediction": all_predictions[-1] if len(all_predictions) == 1 else final_pred})
        output_df.to_csv(args.output, index=False)
        print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
