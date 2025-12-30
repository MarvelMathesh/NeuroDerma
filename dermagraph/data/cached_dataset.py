"""
Cached Feature Dataset
======================

Dataset that loads pre-computed backbone features instead of images.
This enables 10-20x faster training by skipping the backbone forward pass.

Research-grade optimizations:
- Pre-computed edge indices for graph construction (NEW)
- In-memory feature caching
- Balanced patient sampling

Usage:
    1. First run: python scripts/extract_features.py --data_dir <data_directory>
    2. Then train: python scripts/train.py --data_dir <data_directory>
"""

import h5py
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from torch.utils.data import Dataset, DataLoader

from dermagraph.data.preprocessing import FeatureEngineering
from dermagraph.data.graph_builder import PatientGraphBuilder
from dermagraph.config.config import DataConfig


class CachedFeatureDataset(Dataset):
    """
    Dataset that loads pre-computed backbone features instead of images.
    
    This is 10-20x faster than loading images and running backbone forward pass.
    
    NEW: Also caches graph edge indices to avoid runtime computation.
    """
    
    def __init__(
        self,
        features_hdf5_path: Path,
        metadata_df: pd.DataFrame,
        config: DataConfig,
        is_train: bool = True,
        max_lesions_per_patient: int = 100,
        cache_in_memory: bool = True,
        cache_edges: bool = True,  # NEW: Pre-compute and cache edge indices
    ):
        """
        Args:
            features_hdf5_path: Path to pre-computed features HDF5
            metadata_df: DataFrame with all lesion metadata
            config: Data configuration
            is_train: Training mode flag
            max_lesions_per_patient: Limit lesions per patient
            cache_in_memory: Load all features into RAM for faster access
            cache_edges: Pre-compute and cache graph edge indices
        """
        self.features_path = features_hdf5_path
        self._features_file = None
        self._features_cache = None
        self.cache_in_memory = cache_in_memory
        self.cache_edges = cache_edges
        self._edge_cache = {}  # NEW: Cache for pre-computed edges
        self.config = config
        self.is_train = is_train
        self.max_lesions = max_lesions_per_patient
        
        # Feature engineering for metadata
        self.feature_engineer = FeatureEngineering()
        self.metadata_df = self.feature_engineer.transform(metadata_df)
        
        # Graph builder
        self.graph_builder = PatientGraphBuilder(
            spatial_k=5,
            semantic_k=5,
        )
        
        # Group by patient
        self.patient_groups = self.metadata_df.groupby("patient_id").indices
        self.patient_ids = list(self.patient_groups.keys())
        
        # Feature columns
        self.feature_cols = self.feature_engineer.feature_cols
        
        # Balanced sampling for training
        if is_train:
            self._setup_balanced_sampling()
        
        # Pre-compute edge indices for all patients (NEW)
        if cache_edges:
            self._precompute_edges()
    
    def _precompute_edges(self):
        """Pre-compute graph edge indices for all patients."""
        print(f"[Cached Dataset] Pre-computing graph edges...")
        
        for patient_id in self.patient_ids:
            patient_indices = list(self.patient_groups[patient_id])
            patient_data = self.metadata_df.iloc[patient_indices]
            
            # Extract positions and metadata
            positions = torch.tensor(
                patient_data[["tbp_lv_x", "tbp_lv_y", "tbp_lv_z"]].values.astype(np.float32),
                dtype=torch.float32
            )
            positions = torch.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
            
            metadata = torch.tensor(
                patient_data[self.feature_cols].values.astype(np.float32),
                dtype=torch.float32
            )
            metadata = torch.nan_to_num(metadata, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Build and cache edges
            edge_index = self.graph_builder.build_edges(positions, metadata)
            self._edge_cache[patient_id] = edge_index
        
        print(f"[Cached Dataset] Pre-computed edges for {len(self._edge_cache)} patients")
    
    def _setup_balanced_sampling(self):
        """Setup balanced patient sampling based on positive lesion count."""
        patient_has_positive = {}
        for pid, indices in self.patient_groups.items():
            patient_data = self.metadata_df.iloc[indices]
            patient_has_positive[pid] = patient_data["target"].sum() > 0
        
        # Separate positive and negative patients
        positive_patients = [p for p, has_pos in patient_has_positive.items() if has_pos]
        negative_patients = [p for p, has_pos in patient_has_positive.items() if not has_pos]
        
        print(f"[Cached Dataset] Positive patients: {len(positive_patients)}, Negative patients: {len(negative_patients)}")
        
        # Oversample positive patients
        oversampled_positives = positive_patients * self.config.oversample_factor
        
        # Combine
        self.sampled_patients = oversampled_positives + negative_patients
        
        # Shuffle
        import random
        random.shuffle(self.sampled_patients)
        
        print(f"[Cached Dataset] Total samples after balancing: {len(self.sampled_patients)}")
    
    def _load_features_to_memory(self):
        """Load all features into RAM for faster access."""
        if self._features_cache is not None:
            return
        
        print(f"[Cached Dataset] Loading features into memory...")
        self._features_cache = {}
        with h5py.File(self.features_path, "r") as f:
            for key in f.keys():
                self._features_cache[key] = f[key][()].astype(np.float32)
        print(f"[Cached Dataset] Loaded {len(self._features_cache)} features into RAM")
    
    @property
    def features_file(self):
        if self._features_file is None:
            self._features_file = h5py.File(self.features_path, "r")
        return self._features_file
    
    def get_feature(self, isic_id: str) -> np.ndarray:
        """Get feature vector, from cache or file."""
        if self.cache_in_memory:
            if self._features_cache is None:
                self._load_features_to_memory()
            return self._features_cache.get(isic_id)
        else:
            return self.features_file[isic_id][()]
    
    def get_edges(self, patient_id: str, positions: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        """Get edge indices, from cache or compute."""
        if self.cache_edges and patient_id in self._edge_cache:
            cached = self._edge_cache[patient_id]
            # Validate cached edges still match node count
            if cached.max() < positions.size(0):
                return cached
        
        # Fallback: compute edges (handles subsampled patients)
        return self.graph_builder.build_edges(positions, metadata)
    
    def __len__(self) -> int:
        if self.is_train and hasattr(self, 'sampled_patients'):
            return len(self.sampled_patients)
        return len(self.patient_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Use balanced sampling for training
        if self.is_train and hasattr(self, 'sampled_patients'):
            patient_id = self.sampled_patients[idx]
        else:
            patient_id = self.patient_ids[idx]
        
        patient_indices = list(self.patient_groups[patient_id])
        patient_data = self.metadata_df.iloc[patient_indices]
        
        # Limit lesions per patient
        num_lesions = len(patient_indices)
        subsampled = False
        if num_lesions > self.max_lesions:
            pos_mask = patient_data["target"].values == 1
            pos_indices = [patient_indices[i] for i, p in enumerate(pos_mask) if p]
            neg_indices = [patient_indices[i] for i, p in enumerate(pos_mask) if not p]
            
            n_neg_to_keep = max(0, self.max_lesions - len(pos_indices))
            if len(neg_indices) > n_neg_to_keep:
                np.random.shuffle(neg_indices)
                neg_indices = neg_indices[:n_neg_to_keep]
            
            patient_indices = pos_indices + neg_indices
            patient_data = self.metadata_df.iloc[patient_indices]
            subsampled = True
        
        # Load pre-computed features (FAST with in-memory cache!)
        features = []
        for isic_id in patient_data["isic_id"].values:
            feat = self.get_feature(isic_id)
            if feat is not None:
                features.append(torch.from_numpy(feat.astype(np.float32)))
            else:
                features.append(torch.zeros(384, dtype=torch.float32))
        
        features = torch.stack(features)  # (N, embed_dim)
        
        # Extract metadata features
        metadata = torch.tensor(
            patient_data[self.feature_cols].values.astype(np.float32),
            dtype=torch.float32
        )
        metadata = torch.nan_to_num(metadata, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Extract 3D positions
        positions = torch.tensor(
            patient_data[["tbp_lv_x", "tbp_lv_y", "tbp_lv_z"]].values.astype(np.float32),
            dtype=torch.float32
        )
        positions = torch.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Get graph edges (from cache or compute)
        if subsampled:
            # Recompute edges for subsampled patients
            edge_index = self.graph_builder.build_edges(positions, metadata)
        else:
            edge_index = self.get_edges(patient_id, positions, metadata)
        
        # Targets
        targets = torch.tensor(
            patient_data["target"].values.astype(np.float32),
            dtype=torch.float32
        )
        
        return {
            "features": features,  # Pre-computed backbone features
            "metadata": metadata,
            "positions": positions,
            "edge_index": edge_index,
            "targets": targets,
            "patient_id": patient_id,
            "isic_ids": patient_data["isic_id"].values.tolist(),
            "num_lesions": len(patient_data),
        }
    
    def close(self):
        if self._features_file is not None:
            self._features_file.close()
            self._features_file = None


def cached_collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Collate function for cached feature dataset."""
    return {
        "features": [item["features"] for item in batch],
        "metadata": [item["metadata"] for item in batch],
        "positions": [item["positions"] for item in batch],
        "edge_index": [item["edge_index"] for item in batch],
        "targets": [item["targets"] for item in batch],
        "patient_ids": [item["patient_id"] for item in batch],
        "isic_ids": [item["isic_ids"] for item in batch],
        "num_lesions": [item["num_lesions"] for item in batch],
    }


def create_cached_dataloaders(
    config: DataConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    features_path: Path,
) -> Tuple[DataLoader, DataLoader]:
    """Create dataloaders using cached features."""
    import platform
    
    train_dataset = CachedFeatureDataset(
        features_hdf5_path=features_path,
        metadata_df=train_df,
        config=config,
        is_train=True,
    )
    
    val_dataset = CachedFeatureDataset(
        features_hdf5_path=features_path,
        metadata_df=val_df,
        config=config,
        is_train=False,
    )
    
    # Enable multi-worker on Windows (works with in-memory cache)
    num_workers = 4 if train_dataset.cache_in_memory else 0
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,  # 1 patient per batch (variable lesion count)
        shuffle=False,  # Already shuffled in balanced sampling
        num_workers=num_workers,
        collate_fn=cached_collate_fn,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=cached_collate_fn,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    
    return train_loader, val_loader
