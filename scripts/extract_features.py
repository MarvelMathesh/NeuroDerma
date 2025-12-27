"""
Feature Extraction Script
=========================

Pre-extracts backbone features for all images and saves them to HDF5.
This is a one-time cost that enables 10-20x faster training.

Usage:
    python scripts/extract_features.py --data_dir ../isic-2024-challenge
"""

import argparse
import h5py
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from PIL import Image
import io
import albumentations as A
from albumentations.pytorch import ToTensorV2

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from dermagraph.models.backbone import DermaBackbone
from dermagraph.config.config import DermaGraphConfig


def get_extraction_transform(img_size: int = 336):
    """Simple transform for feature extraction (no augmentation)."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=(0.4815, 0.4578, 0.4082),
            std=(0.2686, 0.2613, 0.2758),
        ),
        ToTensorV2(),
    ])


def extract_features(
    data_dir: str,
    output_path: str = None,
    batch_size: int = 32,
    device: str = "cuda",
):
    """
    Extract backbone features for all images.
    
    Args:
        data_dir: Path to ISIC data directory
        output_path: Path to save extracted features (HDF5)
        batch_size: Batch size for extraction
        device: Device to use
    """
    data_dir = Path(data_dir)
    
    if output_path is None:
        output_path = data_dir / "train-features.hdf5"
    else:
        output_path = Path(output_path)
    
    # Load config
    config = DermaGraphConfig()
    
    # Load backbone
    print("Loading backbone...")
    backbone = DermaBackbone(
        model_name=config.backbone.model_name,
        pretrained=True,
        use_lora=False,  # No LoRA for extraction - use full pretrained
        embed_dim=config.backbone.embed_dim,
        pooling=config.backbone.pooling,
        gem_p=config.backbone.gem_p,
        use_multi_dropout=False,  # No dropout for extraction
    )
    backbone = backbone.to(device)
    backbone.eval()
    
    # Get transforms
    transform = get_extraction_transform(config.data.img_size)
    
    # Load metadata to get all ISIC IDs
    metadata_path = data_dir / config.data.train_csv
    print(f"Loading metadata from {metadata_path}...")
    df = pd.read_csv(metadata_path)
    isic_ids = df["isic_id"].values
    
    print(f"Found {len(isic_ids)} images to process")
    
    # Open source HDF5
    source_hdf5_path = data_dir / config.data.train_hdf5
    print(f"Loading images from {source_hdf5_path}...")
    
    # Create output HDF5
    print(f"Saving features to {output_path}...")
    
    embed_dim = config.backbone.embed_dim
    
    with h5py.File(source_hdf5_path, "r") as source_h5:
        with h5py.File(output_path, "w") as target_h5:
            # Process in batches
            num_batches = (len(isic_ids) + batch_size - 1) // batch_size
            
            for batch_idx in tqdm(range(num_batches), desc="Extracting features"):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(isic_ids))
                batch_ids = isic_ids[start_idx:end_idx]
                
                # Load and transform images
                batch_images = []
                valid_ids = []
                
                for isic_id in batch_ids:
                    try:
                        img_bytes = source_h5[isic_id][()]
                        img = Image.open(io.BytesIO(img_bytes))
                        img = np.array(img)
                        
                        # Apply transform
                        transformed = transform(image=img)
                        img_tensor = transformed["image"]
                        batch_images.append(img_tensor)
                        valid_ids.append(isic_id)
                    except Exception as e:
                        print(f"Error processing {isic_id}: {e}")
                        continue
                
                if len(batch_images) == 0:
                    continue
                
                # Stack and move to device
                batch_tensor = torch.stack(batch_images).to(device)
                
                # Extract features
                with torch.no_grad():
                    with torch.cuda.amp.autocast():
                        features = backbone(batch_tensor)
                    features = features.cpu().numpy().astype(np.float16)  # Save as float16 to save space
                
                # Save each feature vector
                for i, isic_id in enumerate(valid_ids):
                    target_h5.create_dataset(
                        isic_id,
                        data=features[i],
                        dtype=np.float16,
                        compression="gzip",
                        compression_opts=4,
                    )
            
            # Add metadata
            target_h5.attrs["embed_dim"] = embed_dim
            target_h5.attrs["model_name"] = config.backbone.model_name
            target_h5.attrs["img_size"] = config.data.img_size
            target_h5.attrs["num_features"] = len(target_h5.keys())
    
    print(f"\nExtraction complete!")
    print(f"  - Saved {len(isic_ids)} feature vectors")
    print(f"  - Feature dimension: {embed_dim}")
    print(f"  - Output file: {output_path}")
    print(f"  - File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract backbone features")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to ISIC data")
    parser.add_argument("--output", type=str, default=None, help="Output HDF5 path")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    
    args = parser.parse_args()
    
    extract_features(
        data_dir=args.data_dir,
        output_path=args.output,
        batch_size=args.batch_size,
        device=args.device,
    )
