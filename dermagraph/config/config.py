"""
DermaGraph Configuration
========================

Dataclass-based configuration for all model, training, and data parameters.
Supports YAML loading and command-line overrides.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from pathlib import Path
import yaml


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""
    
    # Paths
    data_dir: str = "./isic-2024-challenge"
    train_hdf5: str = "train-image.hdf5"
    train_csv: str = "train-metadata.csv"
    test_hdf5: str = "test-image.hdf5"
    test_csv: str = "test-metadata.csv"
    
    # Image settings
    img_size: int = 336
    normalize_mean: Tuple[float, float, float] = (0.4815, 0.4578, 0.4082)
    normalize_std: Tuple[float, float, float] = (0.2686, 0.2613, 0.2758)
    
    # Preprocessing
    num_workers: int = 4
    prefetch_factor: int = 2
    
    # Cross-validation
    n_folds: int = 5
    fold_seed: int = 42
    
    # Sampling
    pos_neg_ratio: float = 1.0  # 1:1 balanced
    oversample_factor: int = 10  # Aggressive oversampling for 1:1000 imbalance


@dataclass
class BackboneConfig:
    """Visual backbone configuration."""
    
    # Model architecture
    model_name: str = "eva02_small_patch14_336.mim_in22k_ft_in1k"
    pretrained: bool = True
    
    # LoRA settings
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(default_factory=lambda: ["qkv"])
    
    # Pooling
    pooling: str = "gem"  # "avg", "gem", "max"
    gem_p: float = 3.0
    
    # Output
    embed_dim: int = 384
    
    # Multi-dropout ensemble
    use_multi_dropout: bool = True
    num_dropouts: int = 5
    dropout_rate: float = 0.5


@dataclass
class GraphConfig:
    """Graph construction and attention configuration."""
    
    # Node features
    node_dim: int = 512  # Fused visual + metadata
    hidden_dim: int = 256
    
    # Graph construction
    spatial_k: int = 5  # k-NN in 3D space
    semantic_k: int = 5  # k-NN in feature space
    use_heterogeneous: bool = True
    
    # Positional encoding
    pos_encoding_dim: int = 64
    pos_encoding_type: str = "fourier"  # "fourier", "learnable"
    fourier_scales: int = 10
    
    # Attention mechanism (UDAM)
    num_heads: int = 4
    attention_dropout: float = 0.1
    num_layers: int = 2
    
    # Contrastive deviation
    use_deviation_head: bool = True
    deviation_dim: int = 128


@dataclass
class ConceptConfig:
    """Neuro-symbolic concept bottleneck configuration."""
    
    # Concept dimensions
    num_concepts: int = 5  # Asymmetry, Border, Color, Diameter, Ugliness
    concept_names: List[str] = field(
        default_factory=lambda: ["asymmetry", "border", "color", "diameter", "ugliness"]
    )
    
    # Logic layer
    logic_type: str = "product_tnorm"  # "product_tnorm", "godel_tnorm", "mlp"
    
    # Supervision (optional concept labels)
    use_concept_supervision: bool = False
    concept_loss_weight: float = 0.1


@dataclass
class TrainingConfig:
    """Training loop configuration."""
    
    # Optimization
    learning_rate: float = 3e-5  # Reduced from 1e-4 for pretrained models
    weight_decay: float = 1e-3
    warmup_ratio: float = 0.05
    max_epochs: int = 30
    batch_size: int = 1  # Patients per batch (each has N lesions)
    accumulation_steps: int = 8  # Effective batch = 8 patients (more stable)
    
    # Scheduler
    scheduler: str = "cosine"  # "cosine", "onecycle", "reduce_on_plateau"
    min_lr: float = 1e-6
    
    # Loss function
    loss_type: str = "pauc_dro"  # "bce", "focal", "pauc_dro"
    focal_gamma: float = 2.0
    pauc_margin: float = 1.0
    pauc_gamma: float = 0.9
    min_tpr: float = 0.80
    
    # Mixed precision and memory optimization
    use_amp: bool = False  # Disabled - causes NaN gradients with pAUC loss
    gradient_checkpointing: bool = True
    
    # Early stopping
    patience: int = 5  # Reduced from 10 to prevent overfitting (Fold 2 issue)
    min_delta: float = 0.0001
    
    # Logging
    log_every_n_steps: int = 50
    val_check_interval: float = 0.5  # Validate 2x per epoch
    
    # Checkpointing
    save_top_k: int = 3
    checkpoint_dir: str = "./checkpoints"


@dataclass
class EnsembleConfig:
    """GBDT ensemble configuration."""
    
    # Models to use
    use_lightgbm: bool = True
    use_catboost: bool = True
    use_xgboost: bool = True
    
    # LightGBM params
    lgb_params: dict = field(default_factory=lambda: {
        "objective": "binary",
        "verbosity": -1,
        "n_estimators": 200,
        "learning_rate": 0.03,
        "max_depth": 4,
        "num_leaves": 103,
        "colsample_bytree": 0.83,
        "bagging_fraction": 0.77,
        "bagging_freq": 4,
        "min_data_in_leaf": 85,
        "scale_pos_weight": 2.8,
    })
    
    # CatBoost params
    cb_params: dict = field(default_factory=lambda: {
        "loss_function": "Logloss",
        "iterations": 200,
        "verbose": False,
        "max_depth": 7,
        "learning_rate": 0.07,
        "scale_pos_weight": 2.6,
        "l2_leaf_reg": 6.2,
        "subsample": 0.62,
        "min_data_in_leaf": 24,
    })
    
    # XGBoost params
    xgb_params: dict = field(default_factory=lambda: {
        "enable_categorical": True,
        "tree_method": "hist",
        "learning_rate": 0.085,
        "reg_lambda": 8.9,
        "reg_alpha": 0.68,
        "max_depth": 6,
        "subsample": 0.60,
        "colsample_bytree": 0.84,
        "scale_pos_weight": 3.3,
    })
    
    # Ensemble strategy
    ensemble_method: str = "rank_average"  # "rank_average", "weighted", "stacking"
    weight_tuning_trials: int = 100


@dataclass
class DermaGraphConfig:
    """Master configuration for DermaGraph."""
    
    # Sub-configs
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    concept: ConceptConfig = field(default_factory=ConceptConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    
    # Global settings
    seed: int = 42
    device: str = "cuda"
    debug: bool = False
    
    @classmethod
    def from_yaml(cls, path: str) -> "DermaGraphConfig":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "DermaGraphConfig":
        """Create configuration from dictionary."""
        data = DataConfig(**config_dict.get("data", {}))
        backbone = BackboneConfig(**config_dict.get("backbone", {}))
        graph = GraphConfig(**config_dict.get("graph", {}))
        concept = ConceptConfig(**config_dict.get("concept", {}))
        training = TrainingConfig(**config_dict.get("training", {}))
        ensemble = EnsembleConfig(**config_dict.get("ensemble", {}))
        
        return cls(
            data=data,
            backbone=backbone,
            graph=graph,
            concept=concept,
            training=training,
            ensemble=ensemble,
            seed=config_dict.get("seed", 42),
            device=config_dict.get("device", "cuda"),
            debug=config_dict.get("debug", False),
        )
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        import dataclasses
        
        def to_dict(obj):
            if dataclasses.is_dataclass(obj):
                return {k: to_dict(v) for k, v in dataclasses.asdict(obj).items()}
            return obj
        
        with open(path, "w") as f:
            yaml.dump(to_dict(self), f, default_flow_style=False)
