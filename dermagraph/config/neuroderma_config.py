"""
NeuroDerma Configuration
========================

Configuration for the simplified publication-ready architecture.
"""

from dataclasses import dataclass, field
from typing import List, Literal, Tuple
from pathlib import Path
import yaml


@dataclass
class DataConfig:
    """Data loading configuration."""
    
    # Paths
    data_dir: str = "./data"
    train_hdf5: str = "train-image.hdf5"
    train_csv: str = "train-metadata.csv"
    features_file: str = "train-features.hdf5"
    
    # Image settings (increased for better detail capture)
    img_size: int = 512
    normalize_mean: Tuple[float, float, float] = (0.4815, 0.4578, 0.4082)
    normalize_std: Tuple[float, float, float] = (0.2686, 0.2613, 0.2758)
    
    # Data loading
    num_workers: int = 4
    prefetch_factor: int = 2
    cache_in_memory: bool = True
    
    # Cross-validation
    n_folds: int = 5
    fold_seed: int = 42
    
    # Sampling
    oversample_factor: int = 10


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    
    # Backbone
    backbone: Literal["eva02_small", "eva02_large", "efficientnet_b4", "resnet50"] = "eva02_large"
    pretrained: bool = True
    use_lora: bool = True
    lora_rank: int = 16
    
    # Embedding dimension (depends on backbone)
    embed_dim: int = 1024  # EVA02-Large
    
    # Aggregation method
    aggregator: Literal["mean", "abmil", "transmil", "clam"] = "abmil"
    hidden_dim: int = 256
    num_heads: int = 4
    dropout: float = 0.2
    
    # Classifier
    classifier_hidden: int = 256
    classifier_dropout: float = 0.3
    
    @property
    def backbone_name(self) -> str:
        """Get timm model name."""
        backbones = {
            "eva02_small": "eva02_small_patch14_336.mim_in22k_ft_in1k",
            "eva02_large": "eva02_large_patch14_448.mim_in22k_ft_in22k_in1k",
            "efficientnet_b4": "efficientnet_b4",
            "resnet50": "resnet50",
        }
        return backbones[self.backbone]
    
    @property
    def expected_embed_dim(self) -> int:
        """Get expected embedding dimension for backbone."""
        dims = {
            "eva02_small": 384,
            "eva02_large": 1024,
            "efficientnet_b4": 1792,
            "resnet50": 2048,
        }
        return dims[self.backbone]


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    max_epochs: int = 30
    batch_size: int = 4
    accumulation_steps: int = 4
    
    # Scheduler
    scheduler: Literal["cosine", "onecycle"] = "cosine"
    min_lr: float = 1e-6
    
    # Loss function
    loss_type: Literal["bce", "focal", "pauc_dro", "aucm"] = "focal"
    focal_gamma: float = 2.0
    focal_alpha: float = 0.75
    min_tpr: float = 0.80
    
    # Mixed precision (enabled with proper gradient scaling)
    use_amp: bool = True
    
    # Early stopping
    patience: int = 7
    min_delta: float = 0.001
    
    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_top_k: int = 1


@dataclass
class NeuroDermaFullConfig:
    """Complete configuration."""
    
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    seed: int = 42
    debug: bool = False
    
    @classmethod
    def from_yaml(cls, path: str) -> "NeuroDermaFullConfig":
        """Load config from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        
        return cls(
            data=DataConfig(**data.get("data", {})),
            model=ModelConfig(**data.get("model", {})),
            training=TrainingConfig(**data.get("training", {})),
            seed=data.get("seed", 42),
            debug=data.get("debug", False),
        )
    
    def to_yaml(self, path: str):
        """Save config to YAML file."""
        import dataclasses
        
        data = {
            "data": dataclasses.asdict(self.data),
            "model": dataclasses.asdict(self.model),
            "training": dataclasses.asdict(self.training),
            "seed": self.seed,
            "debug": self.debug,
        }
        
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
