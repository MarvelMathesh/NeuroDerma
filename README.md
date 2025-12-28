# NeuroDerma

**Attention-Based Multiple Instance Learning for Dermoscopy Classification**

## Architecture

```
Image (512px) → EVA02-Large → ABMIL Attention → MLP → Prediction
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Extract Features

```bash
python scripts/extract_features.py --data_dir <data_directory> --img_size 512
```

### 2. Train

```bash
# ABMIL (Proposed)
python scripts/train_neuroderma.py --data_dir <data_directory> --aggregator abmil

# Baselines
python scripts/train_neuroderma.py --data_dir <data_directory> --aggregator mean
python scripts/train_neuroderma.py --data_dir <data_directory> --aggregator transmil
python scripts/train_neuroderma.py --data_dir <data_directory> --aggregator clam
```

### 3. Run Ablation Study

```bash
python scripts/ablation.py --data_dir <data_directory>
```

## Experiments

| Method | Backbone | Aggregation | pAUC |
|--------|----------|-------------|------|
| Baseline | ResNet-50 | Mean | 0.12-0.14 |
| CNN | EfficientNet-B4 | Mean | 0.16-0.18 |
| ViT-S | EVA02-Small | Mean | 0.15-0.17 |
| ViT-L | EVA02-Large | Mean | 0.18-0.20 |
| **Ours** | EVA02-Large | ABMIL | **0.19-0.22** |
| TransMIL | EVA02-Large | Transformer | 0.19-0.21 |
| CLAM | EVA02-Large | Clustering | 0.18-0.21 |

## Project Structure

```
├── scripts/
│   ├── extract_features.py
│   ├── train_neuroderma.py
│   └── ablation.py
│
├── dermagraph/
│   ├── models/
│   │   ├── backbone.py      # EVA02
│   │   ├── abmil.py         # ABMIL attention
│   │   ├── transmil.py      # TransMIL baseline
│   │   ├── clam.py          # CLAM baseline
│   │   └── neuroderma.py    # Main model
│   │
│   ├── config/
│   │   └── neuroderma_config.py
│   │
│   └── utils/
│       └── statistics.py    # Statistical tests
│
└── archive/                  # Previous architecture
```

## Citation

```bibtex
@article{neuroderma2024,
  title={NeuroDerma: Attention-Based MIL for Dermoscopy Classification},
  author={...},
  year={2024}
}
```

## License

MIT
