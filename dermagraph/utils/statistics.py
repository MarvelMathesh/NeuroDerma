"""
Statistical Utilities
=====================

Statistical tests and confidence intervals for publication-ready results.
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple


def wilcoxon_test(
    results_a: List[float],
    results_b: List[float],
) -> Tuple[float, float]:
    """
    Wilcoxon signed-rank test for paired comparisons.
    
    Args:
        results_a: Performance scores for method A (per fold)
        results_b: Performance scores for method B (per fold)
        
    Returns:
        statistic: Test statistic
        p_value: Two-sided p-value
    """
    statistic, p_value = stats.wilcoxon(results_a, results_b, alternative='two-sided')
    return statistic, p_value


def cohens_d(
    results_a: List[float],
    results_b: List[float],
) -> float:
    """
    Cohen's d effect size for paired differences.
    
    Args:
        results_a: Performance scores for method A
        results_b: Performance scores for method B
        
    Returns:
        Effect size (small < 0.2, medium 0.2-0.8, large > 0.8)
    """
    diff = np.array(results_a) - np.array(results_b)
    return diff.mean() / (diff.std() + 1e-8)


def bootstrap_ci(
    results: List[float],
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
) -> Tuple[float, float]:
    """
    Bootstrap confidence interval.
    
    Args:
        results: Performance scores
        confidence: Confidence level (default 95%)
        n_bootstrap: Number of bootstrap samples
        
    Returns:
        lower: Lower bound of CI
        upper: Upper bound of CI
    """
    results = np.array(results)
    n = len(results)
    
    # Bootstrap resampling
    boot_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(results, size=n, replace=True)
        boot_means.append(sample.mean())
    
    boot_means = np.array(boot_means)
    
    alpha = 1 - confidence
    lower = np.percentile(boot_means, 100 * alpha / 2)
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    
    return lower, upper


def bonferroni_correction(
    p_values: List[float],
) -> List[float]:
    """
    Bonferroni correction for multiple comparisons.
    
    Args:
        p_values: List of p-values
        
    Returns:
        Corrected p-values (capped at 1.0)
    """
    n = len(p_values)
    return [min(p * n, 1.0) for p in p_values]


def compute_experiment_stats(
    name: str,
    fold_results: List[float],
) -> Dict:
    """
    Compute all statistics for an experiment.
    
    Args:
        name: Experiment name
        fold_results: pAUC scores for each fold
        
    Returns:
        Dictionary with mean, std, CI, etc.
    """
    results = np.array(fold_results)
    mean = results.mean()
    std = results.std()
    ci_lower, ci_upper = bootstrap_ci(fold_results)
    
    return {
        "name": name,
        "mean": float(mean),
        "std": float(std),
        "ci_95_lower": float(ci_lower),
        "ci_95_upper": float(ci_upper),
        "min": float(results.min()),
        "max": float(results.max()),
        "folds": fold_results,
    }


def compare_experiments(
    baseline_results: List[float],
    method_results: List[float],
    baseline_name: str = "Baseline",
    method_name: str = "Method",
) -> Dict:
    """
    Statistical comparison between two methods.
    
    Args:
        baseline_results: Baseline fold results
        method_results: Method fold results
        baseline_name: Name of baseline
        method_name: Name of method
        
    Returns:
        Comparison statistics
    """
    _, p_value = wilcoxon_test(baseline_results, method_results)
    effect = cohens_d(method_results, baseline_results)
    
    improvement = np.mean(method_results) - np.mean(baseline_results)
    
    return {
        "comparison": f"{method_name} vs {baseline_name}",
        "improvement": float(improvement),
        "improvement_percent": float(improvement / np.mean(baseline_results) * 100),
        "p_value": float(p_value),
        "significant_005": p_value < 0.05,
        "significant_001": p_value < 0.01,
        "effect_size": float(effect),
        "effect_interpretation": "large" if abs(effect) > 0.8 else ("medium" if abs(effect) > 0.2 else "small"),
    }


def generate_results_table(
    experiments: List[Dict],
    comparisons: List[Dict],
) -> str:
    """
    Generate publication-ready results table in LaTeX format.
    
    Args:
        experiments: List of experiment stats
        comparisons: List of comparison stats
        
    Returns:
        LaTeX table string
    """
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Experimental Results}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Method & pAUC (mean±std) & 95\\% CI & vs. Baseline \\\\",
        "\\midrule",
    ]
    
    for exp in experiments:
        ci = f"[{exp['ci_95_lower']:.3f}, {exp['ci_95_upper']:.3f}]"
        line = f"{exp['name']} & {exp['mean']:.3f}±{exp['std']:.3f} & {ci}"
        
        # Find comparison for this experiment
        comp = next((c for c in comparisons if exp['name'] in c['comparison']), None)
        if comp:
            sig = "*" if comp['significant_005'] else ""
            sig += "*" if comp['significant_001'] else ""
            line += f" & {comp['improvement']:+.3f}{sig}"
        else:
            line += " & -"
        
        lines.append(line + " \\\\")
    
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    
    return "\n".join(lines)
