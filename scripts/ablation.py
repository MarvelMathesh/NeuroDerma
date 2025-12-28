"""
Ablation Study Runner
=====================

Runs complete ablation experiments for publication.
"""

import argparse
import subprocess
import json
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from dermagraph.utils.statistics import (
    compute_experiment_stats,
    compare_experiments,
    wilcoxon_test,
    bonferroni_correction,
)


EXPERIMENTS = [
    # Baseline experiments
    {"name": "ResNet50_Mean", "backbone": "resnet50", "aggregator": "mean"},
    {"name": "EffNet_Mean", "backbone": "efficientnet_b4", "aggregator": "mean"},
    {"name": "EVA02S_Mean", "backbone": "eva02_small", "aggregator": "mean"},
    {"name": "EVA02L_Mean", "backbone": "eva02_large", "aggregator": "mean"},
    
    # Aggregation experiments
    {"name": "EVA02L_ABMIL", "backbone": "eva02_large", "aggregator": "abmil"},
    {"name": "EVA02L_TransMIL", "backbone": "eva02_large", "aggregator": "transmil"},
    {"name": "EVA02L_CLAM", "backbone": "eva02_large", "aggregator": "clam"},
]

LOSS_EXPERIMENTS = [
    {"name": "BCE", "backbone": "eva02_large", "aggregator": "abmil", "loss": "bce"},
    {"name": "Focal", "backbone": "eva02_large", "aggregator": "abmil", "loss": "focal"},
    {"name": "pAUC_DRO", "backbone": "eva02_large", "aggregator": "abmil", "loss": "pauc_dro"},
]


def run_experiment(data_dir: str, exp: dict, folds: str = "0,1,2,3,4"):
    """Run single experiment."""
    cmd = [
        "python", "scripts/train_neuroderma.py",
        "--data_dir", data_dir,
        "--backbone", exp["backbone"],
        "--aggregator", exp["aggregator"],
        "--loss", exp.get("loss", "focal"),
        "--folds", folds,
    ]
    
    print(f"\n{'='*60}")
    print(f"Running: {exp['name']}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def collect_results(checkpoint_dir: str, exp_name: str, n_folds: int = 5):
    """Collect results from checkpoints."""
    results = []
    checkpoint_path = Path(checkpoint_dir)
    
    for fold in range(n_folds):
        history_file = checkpoint_path / f"fold_{fold}" / "history.json"
        if history_file.exists():
            with open(history_file) as f:
                history = json.load(f)
                best_pauc = max(history.get("val_pauc", [0]))
                results.append(best_pauc)
    
    return results


def run_ablation_study(args):
    """Run complete ablation study."""
    results_dir = Path(args.output_dir)
    results_dir.mkdir(exist_ok=True)
    
    all_results = {}
    
    # Run main experiments
    if not args.skip_training:
        for exp in EXPERIMENTS:
            success = run_experiment(args.data_dir, exp, args.folds)
            if success:
                fold_results = collect_results(args.checkpoint_dir, exp["name"])
                all_results[exp["name"]] = fold_results
    
    # Run loss ablation if requested
    if args.include_loss_ablation and not args.skip_training:
        for exp in LOSS_EXPERIMENTS:
            success = run_experiment(args.data_dir, exp, args.folds)
            if success:
                fold_results = collect_results(args.checkpoint_dir, exp["name"])
                all_results[f"Loss_{exp['name']}"] = fold_results
    
    # Collect results if skipped training
    if args.skip_training:
        for exp in EXPERIMENTS:
            fold_results = collect_results(args.checkpoint_dir, exp["name"])
            if fold_results:
                all_results[exp["name"]] = fold_results
    
    # Compute statistics
    print("\n" + "="*60)
    print("ABLATION RESULTS")
    print("="*60)
    
    experiment_stats = []
    for name, fold_results in all_results.items():
        if fold_results:
            stats = compute_experiment_stats(name, fold_results)
            experiment_stats.append(stats)
            print(f"{name}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    # Comparisons
    baseline_name = "EVA02L_Mean"
    method_name = "EVA02L_ABMIL"
    
    if baseline_name in all_results and method_name in all_results:
        comparison = compare_experiments(
            all_results[baseline_name],
            all_results[method_name],
            baseline_name,
            method_name,
        )
        
        print(f"\n{method_name} vs {baseline_name}:")
        print(f"  Improvement: {comparison['improvement']:+.4f} ({comparison['improvement_percent']:+.1f}%)")
        print(f"  p-value: {comparison['p_value']:.4f}")
        print(f"  Effect size: {comparison['effect_size']:.2f} ({comparison['effect_interpretation']})")
    
    # Save results
    output_file = results_dir / f"ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, "w") as f:
        json.dump({
            "experiments": experiment_stats,
            "raw_results": all_results,
        }, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--skip_training", action="store_true")
    parser.add_argument("--include_loss_ablation", action="store_true")
    
    args = parser.parse_args()
    run_ablation_study(args)


if __name__ == "__main__":
    main()
