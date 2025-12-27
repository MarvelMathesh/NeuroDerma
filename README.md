# DermaGraph

**Hierarchical Graph Learning for Skin Lesion Analysis**

A production-ready framework combining EVA02 visual features, graph neural networks (UDAM), and GBDT ensembling for skin cancer detection.

## Architecture

```
Image → EVA02 Backbone → Graph Encoder (UDAM) → Concept Head → Prediction
                ↓
         GBDT Ensemble (LightGBM, CatBoost, XGBoost)
                ↓
         Rank-Averaged Final Prediction
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
pip install lightgbm catboost xgboost  # For GBDT ensemble
```

### 2. Extract Features (One-time, ~40 min)

```bash
python scripts/extract_features.py --data_dir ../isic-2024-challenge
```

### 3. Train Neural Model (~4 min/epoch)

```bash
python scripts/train.py --data_dir ../isic-2024-challenge
```

### 4. Train GBDT Ensemble (Optional, +0.02-0.04 pAUC)

```bash
python scripts/train_gbdt.py --data_dir ../isic-2024-challenge --fold 0
```

### 5. Predict

```bash
# Single fold
python scripts/predict.py --data_dir ../isic-2024-challenge --fold 0

# All folds ensemble
python scripts/predict.py --data_dir ../isic-2024-challenge --ensemble

# Neural + GBDT ensemble
python scripts/predict.py --data_dir ../isic-2024-challenge --ensemble --gbdt
```

## Project Structure

```
dermagraph/
├── scripts/
│   ├── extract_features.py  # Feature extraction
│   ├── train.py             # Neural training
│   ├── train_gbdt.py        # GBDT training
│   └── predict.py           # Unified inference
│
├── dermagraph/
│   ├── config/config.py     # Configuration
│   ├── data/                # Dataset & preprocessing
│   ├── models/              # Neural network modules
│   ├── losses/              # Loss functions
│   ├── training/            # Training loop
│   └── inference/           # TTA & ensembling
│
└── checkpoints/             # Saved models
```

## Performance

| Component | pAUC |
|-----------|------|
| Single fold neural | 0.15 |
| 5-fold ensemble | 0.16 |
| + GBDT ensemble | 0.17+ |

## Configuration

All settings in `dermagraph/config/config.py`:

- `DataConfig`: Image size, augmentations, sampling
- `BackboneConfig`: EVA02 settings, LoRA
- `GraphConfig`: UDAM attention parameters
- `TrainingConfig`: LR, epochs, early stopping
- `EnsembleConfig`: GBDT hyperparameters

## License

MIT
