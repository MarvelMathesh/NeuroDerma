"""
GBDT Ensemble Training
======================

Trains LightGBM, CatBoost, and XGBoost on extracted embeddings + metadata.

Usage:
    python scripts/train_gbdt.py --data_dir ../isic-2024-challenge --checkpoint_dir checkpoints
"""

import argparse
import sys
from pathlib import Path
import pickle
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import rankdata

# GBDT libraries
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("Warning: LightGBM not installed. Run: pip install lightgbm")

try:
    from catboost import CatBoostClassifier
    HAS_CB = True
except ImportError:
    HAS_CB = False
    print("Warning: CatBoost not installed. Run: pip install catboost")

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("Warning: XGBoost not installed. Run: pip install xgboost")

from dermagraph.config.config import DermaGraphConfig
from dermagraph.data.cached_dataset import CachedFeatureDataset, cached_collate_fn
from dermagraph.models.dermagraph import DermaGraph
from dermagraph.training.validation import compute_pauc


def extract_features_from_model(
    model: DermaGraph,
    dataloader,
    device: torch.device,
) -> tuple:
    """
    Extract embeddings and deviation vectors from trained model.
    
    Returns:
        embeddings: (N, embed_dim) neural network embeddings
        deviations: (N, deviation_dim) deviation vectors
        targets: (N,) binary labels
        metadata: (N, meta_dim) tabular features
    """
    model.eval()
    
    all_embeddings = []
    all_deviations = []
    all_targets = []
    all_metadata = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            # Process each patient
            for i in range(len(batch["features"])):
                features = batch["features"][i].to(device)
                metadata = batch["metadata"][i].to(device)
                positions = batch["positions"][i].to(device)
                edge_index = batch["edge_index"][i].to(device)
                targets = batch["targets"][i]
                
                # Forward through model to get embeddings
                outputs = model.forward_cached(features, metadata, positions, edge_index)
                
                all_embeddings.append(outputs["embeddings"].cpu().numpy())
                all_deviations.append(outputs["deviation"].cpu().numpy())
                all_targets.append(targets.numpy())
                all_metadata.append(batch["metadata"][i].numpy())
    
    return (
        np.vstack(all_embeddings),
        np.vstack(all_deviations),
        np.concatenate(all_targets),
        np.vstack(all_metadata),
    )


def train_lightgbm(X_train, y_train, X_val, y_val, params: dict):
    """Train LightGBM model."""
    if not HAS_LGB:
        return None, None
    
    print("\nTraining LightGBM...")
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    
    val_pred = model.predict(X_val)
    pauc = compute_pauc(y_val, val_pred, min_tpr=0.80)
    print(f"  LightGBM pAUC: {pauc:.5f}")
    
    return model, val_pred


def train_catboost(X_train, y_train, X_val, y_val, params: dict):
    """Train CatBoost model."""
    if not HAS_CB:
        return None, None
    
    print("\nTraining CatBoost...")
    
    model = CatBoostClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False,
    )
    
    val_pred = model.predict_proba(X_val)[:, 1]
    pauc = compute_pauc(y_val, val_pred, min_tpr=0.80)
    print(f"  CatBoost pAUC: {pauc:.5f}")
    
    return model, val_pred


def train_xgboost(X_train, y_train, X_val, y_val, params: dict):
    """Train XGBoost model."""
    if not HAS_XGB:
        return None, None
    
    print("\nTraining XGBoost...")
    
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    params["objective"] = "binary:logistic"
    params["eval_metric"] = "auc"
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=200,
        evals=[(dval, "val")],
        early_stopping_rounds=50,
        verbose_eval=False,
    )
    
    val_pred = model.predict(dval)
    pauc = compute_pauc(y_val, val_pred, min_tpr=0.80)
    print(f"  XGBoost pAUC: {pauc:.5f}")
    
    return model, val_pred


def rank_average(predictions_list: list) -> np.ndarray:
    """Rank-average predictions."""
    n_samples = len(predictions_list[0])
    n_models = len(predictions_list)
    
    ranks = np.zeros((n_models, n_samples))
    for i, preds in enumerate(predictions_list):
        ranks[i] = rankdata(preds, method='average')
    
    avg_ranks = ranks.mean(axis=0)
    normalized = (avg_ranks - 1) / (n_samples - 1)
    return normalized


def main():
    parser = argparse.ArgumentParser(description="Train GBDT ensemble")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--features_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="gbdt_models")
    parser.add_argument("--fold", type=int, default=0, help="Which neural fold to use")
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    config = DermaGraphConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    features_path = Path(args.features_file) if args.features_file else data_dir / "train-features.hdf5"
    
    print(f"Using device: {device}")
    print(f"Neural model from: fold_{args.fold}")
    print(f"Features file: {features_path}")
    print(f"Output dir: {output_dir}")
    
    # Load metadata
    df = pd.read_csv(data_dir / config.data.train_csv, low_memory=False)
    
    # Setup CV splits
    sgkf = StratifiedGroupKFold(n_splits=config.data.n_folds, shuffle=True, random_state=config.data.fold_seed)
    
    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(df, df["target"], df["patient_id"])):
        if fold_idx == args.fold:
            break
    
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    
    print(f"\nTrain: {len(train_df):,} samples, {train_df['target'].sum()} positives")
    print(f"Val: {len(val_df):,} samples, {val_df['target'].sum()} positives")
    
    # Load neural model
    model_path = checkpoint_dir / f"fold_{args.fold}" / "best_model.pt"
    print(f"\nLoading neural model from {model_path}...")
    
    model = DermaGraph(config)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    neural_pauc = checkpoint.get("pauc", 0)
    print(f"Neural model pAUC: {neural_pauc:.5f}")
    
    # Create dataloaders
    from torch.utils.data import DataLoader
    
    train_dataset = CachedFeatureDataset(features_path, train_df, config.data, is_train=False)
    val_dataset = CachedFeatureDataset(features_path, val_df, config.data, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=cached_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=cached_collate_fn)
    
    # Extract features
    print("\n" + "="*50)
    print("Extracting features from neural model")
    print("="*50)
    
    train_emb, train_dev, train_y, train_meta = extract_features_from_model(model, train_loader, device)
    val_emb, val_dev, val_y, val_meta = extract_features_from_model(model, val_loader, device)
    
    # Combine features: embeddings + deviations + metadata
    X_train = np.hstack([train_emb, train_dev, train_meta])
    X_val = np.hstack([val_emb, val_dev, val_meta])
    
    print(f"\nFeature dimensions:")
    print(f"  Embeddings: {train_emb.shape[1]}")
    print(f"  Deviations: {train_dev.shape[1]}")
    print(f"  Metadata: {train_meta.shape[1]}")
    print(f"  Total: {X_train.shape[1]}")
    
    # Train GBDT models
    print("\n" + "="*50)
    print("Training GBDT Models")
    print("="*50)
    
    models = {}
    predictions = []
    
    # LightGBM
    if config.ensemble.use_lightgbm and HAS_LGB:
        lgb_model, lgb_pred = train_lightgbm(X_train, train_y, X_val, val_y, config.ensemble.lgb_params)
        if lgb_model:
            models["lightgbm"] = lgb_model
            predictions.append(lgb_pred)
    
    # CatBoost
    if config.ensemble.use_catboost and HAS_CB:
        cb_model, cb_pred = train_catboost(X_train, train_y, X_val, val_y, config.ensemble.cb_params)
        if cb_model:
            models["catboost"] = cb_model
            predictions.append(cb_pred)
    
    # XGBoost
    if config.ensemble.use_xgboost and HAS_XGB:
        xgb_model, xgb_pred = train_xgboost(X_train, train_y, X_val, val_y, config.ensemble.xgb_params)
        if xgb_model:
            models["xgboost"] = xgb_model
            predictions.append(xgb_pred)
    
    # Get neural predictions
    print("\nGetting neural model predictions...")
    neural_preds = []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Neural predictions"):
            outputs = model.forward_batch_cached(batch, device)
            neural_preds.append(outputs["predictions"].cpu().numpy())
    neural_pred = np.concatenate(neural_preds)
    neural_pauc_eval = compute_pauc(val_y, neural_pred, min_tpr=0.80)
    print(f"  Neural pAUC: {neural_pauc_eval:.5f}")
    predictions.append(neural_pred)
    
    # Ensemble
    print("\n" + "="*50)
    print("Ensemble Results")
    print("="*50)
    
    if len(predictions) > 1:
        ensemble_pred = rank_average(predictions)
        ensemble_pauc = compute_pauc(val_y, ensemble_pred, min_tpr=0.80)
        print(f"\nFinal Ensemble pAUC: {ensemble_pauc:.5f}")
        print(f"Improvement over neural: +{(ensemble_pauc - neural_pauc_eval)*100:.2f}%")
    
    # Save models
    print("\nSaving GBDT models...")
    for name, model in models.items():
        save_path = output_dir / f"{name}_fold{args.fold}.pkl"
        with open(save_path, "wb") as f:
            pickle.dump(model, f)
        print(f"  Saved: {save_path}")
    
    # Cleanup
    train_dataset.close()
    val_dataset.close()
    
    print("\nDone!")


if __name__ == "__main__":
    main()
