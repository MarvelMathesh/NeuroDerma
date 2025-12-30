"""
SSL Pre-Training Script
=======================

Run self-supervised pre-training on the graph encoder before supervised fine-tuning.

Usage:
    python scripts/ssl_pretrain.py --data_dir isic-2024-challenge --ssl_epochs 50
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
import pandas as pd

from dermagraph.config.config import DermaGraphConfig
from dermagraph.data.cached_dataset import CachedFeatureDataset, cached_collate_fn
from dermagraph.models.graph_attention import GraphEncoder
from dermagraph.training.ssl_pretraining import SSLPreTrainer, SSLPreTrainingLoop


def main():
    parser = argparse.ArgumentParser(description="SSL Pre-Training for DermaGraph")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to data directory")
    parser.add_argument("--features_file", type=str, default=None, help="Path to features HDF5")
    parser.add_argument("--ssl_epochs", type=int, default=50, help="Number of SSL epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="checkpoints/ssl", help="Output directory")
    
    args = parser.parse_args()
    
    # Setup
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config = DermaGraphConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Device: {device}")
    print(f"SSL Epochs: {args.ssl_epochs}")
    
    # Load data
    features_path = Path(args.features_file) if args.features_file else data_dir / "train-features.hdf5"
    
    if not features_path.exists():
        print(f"ERROR: Features file not found at {features_path}")
        print("Please run: python scripts/extract_features.py --data_dir isic-2024-challenge")
        return
    
    df = pd.read_csv(data_dir / config.data.train_csv, low_memory=False)
    print(f"Loaded {len(df):,} samples")
    
    # Create dataset
    dataset = CachedFeatureDataset(features_path, df, config.data, is_train=True)
    
    # Get actual metadata dimension from dataset
    sample_batch = dataset[0]
    raw_metadata_dim = sample_batch["metadata"].shape[1]
    print(f"Raw metadata dimension: {raw_metadata_dim}")
    
    loader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=True, 
        num_workers=0, 
        collate_fn=cached_collate_fn
    )
    
    print(f"Created dataloader with {len(loader)} batches")
    
    # Create graph encoder (now self-contained with internal metadata projection!)
    # No wrapper needed - GraphEncoder handles raw metadata internally
    graph_encoder = GraphEncoder(
        visual_dim=config.backbone.embed_dim,
        raw_metadata_dim=raw_metadata_dim,  # Pass raw dimension directly
        pos_dim=3,
        pos_embed_dim=config.graph.pos_encoding_dim,
        hidden_dim=config.graph.hidden_dim,
        out_dim=config.graph.deviation_dim,
        num_heads=config.graph.num_heads,
        num_layers=config.graph.num_layers,
        dropout=config.graph.attention_dropout,
        edge_dropout=config.graph.edge_dropout,
    )
    
    # Create SSL pre-trainer (no wrapper needed!)
    ssl_pretrainer = SSLPreTrainer(
        graph_encoder=graph_encoder,
        hidden_dim=config.graph.hidden_dim,
        out_dim=config.graph.deviation_dim,
        feature_dim=config.backbone.embed_dim + raw_metadata_dim,
        contrastive_weight=config.ssl.contrastive_weight,
        deviation_weight=config.ssl.deviation_weight,
        reconstruction_weight=config.ssl.reconstruction_weight,
        mask_prob=config.ssl.mask_prob,
        temperature=config.ssl.temperature,
    )
    
    print(f"\nSSL Pre-Trainer Parameters: {sum(p.numel() for p in ssl_pretrainer.parameters()):,}")
    
    # Training loop
    training_loop = SSLPreTrainingLoop(
        ssl_module=ssl_pretrainer,
        train_loader=loader,
        device=device,
        learning_rate=args.lr,
        weight_decay=1e-4,
    )
    
    print(f"\n{'='*60}")
    print("Starting SSL Pre-Training")
    print(f"{'='*60}\n")
    
    history = training_loop.train(num_epochs=args.ssl_epochs)
    
    # Save pre-trained encoder
    save_path = output_dir / "ssl_pretrained_encoder.pt"
    torch.save({
        "graph_encoder_state_dict": graph_encoder.state_dict(),
        "ssl_history": history,
        "config": config,
        "raw_metadata_dim": raw_metadata_dim,
    }, save_path)
    
    print(f"\n✓ Saved pre-trained encoder to {save_path}")
    print("\nNext step: Run supervised training with:")
    print(f"  python scripts/train.py --data_dir {args.data_dir} --ssl_checkpoint {save_path}")
    
    # Cleanup
    dataset.close()


if __name__ == "__main__":
    main()
