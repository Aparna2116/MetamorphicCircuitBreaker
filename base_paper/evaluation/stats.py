"""
Statistical Significance Testing
==================================
Implements the Wilcoxon signed-rank test used in the paper
to validate CUI-MTP improvements (p < 0.01).

Paper reference: Section 3 — "statistically significant improvements (p < 0.01)"

Also provides multi-run experiment utilities and effect size calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class StatTestResult:
    """Result of a pairwise statistical comparison.

    Attributes:
        method_a: Name of the first method (typically CUI-MTP).
        method_b: Name of the baseline being compared.
        metric: Metric name (e.g. 'APFD', 'RAUC').
        statistic: Wilcoxon test statistic.
        p_value: Two-sided p-value.
        significant: True if p_value < alpha.
        alpha: Significance threshold (default 0.01).
        effect_size: Cliff's delta effect size.
        mean_diff: Mean score(A) - mean score(B).
        interpretation: Human-readable interpretation.
    """
    method_a: str
    method_b: str
    metric: str
    statistic: float
    p_value: float
    significant: bool
    alpha: float
    effect_size: float
    mean_diff: float
    interpretation: str


def wilcoxon_test(
    scores_a: List[float],
    scores_b: List[float],
    method_a: str = "CUI-MTP",
    method_b: str = "Baseline",
    metric: str = "APFD",
    alpha: float = 0.01,
) -> StatTestResult:
    """Perform a Wilcoxon signed-rank test between two paired score distributions.

    Tests whether method_a significantly outperforms method_b.

    Args:
        scores_a: Scores from method A across N runs.
        scores_b: Scores from method B across N runs (paired with A).
        method_a: Name of method A.
        method_b: Name of method B.
        metric: Metric name (for reporting).
        alpha: Significance level.

    Returns:
        StatTestResult with all test details.

    Raises:
        ValueError: If arrays have different lengths or fewer than 2 elements.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"Score arrays must have equal length: "
            f"len(a)={len(scores_a)}, len(b)={len(scores_b)}"
        )
    if len(scores_a) < 2:
        raise ValueError("At least 2 observations required for Wilcoxon test.")

    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    # Wilcoxon signed-rank test (two-sided by default)
    try:
        stat, p_val = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    except ValueError as e:
        # If all differences are zero
        stat, p_val = 0.0, 1.0

    mean_diff = float(a.mean() - b.mean())
    effect = _cliffs_delta(a, b)
    interp = _interpret_result(p_val, alpha, mean_diff, effect)

    return StatTestResult(
        method_a=method_a,
        method_b=method_b,
        metric=metric,
        statistic=float(stat),
        p_value=float(p_val),
        significant=p_val < alpha,
        alpha=alpha,
        effect_size=effect,
        mean_diff=mean_diff,
        interpretation=interp,
    )


def compare_all_baselines(
    cui_mtp_scores: List[float],
    baseline_scores: Dict[str, List[float]],
    metric: str = "APFD",
    alpha: float = 0.01,
) -> List[StatTestResult]:
    """Compare CUI-MTP against all baselines with Wilcoxon tests.

    Args:
        cui_mtp_scores: Scores from CUI-MTP across N runs.
        baseline_scores: Dict mapping baseline name → score list (N runs each).
        metric: Metric name.
        alpha: Significance level.

    Returns:
        List of StatTestResult, one per baseline.
    """
    results = []
    for baseline_name, scores in baseline_scores.items():
        result = wilcoxon_test(
            scores_a=cui_mtp_scores,
            scores_b=scores,
            method_a="CUI-MTP",
            method_b=baseline_name,
            metric=metric,
            alpha=alpha,
        )
        results.append(result)
    return results


def print_significance_table(results: List[StatTestResult]) -> None:
    """Print a formatted significance comparison table."""
    print("\n" + "=" * 75)
    print(f"  Statistical Significance Table (Wilcoxon Signed-Rank Test)")
    print("=" * 75)
    print(f"  {'Baseline':<15} {'Mean Δ':>8} {'Statistic':>12} {'p-value':>10} {'Sig?':>6} {'Effect':>8}")
    print("-" * 75)
    for r in results:
        sig_str = "✓ YES" if r.significant else "✗ NO"
        print(
            f"  {r.method_b:<15} {r.mean_diff:>+8.4f} {r.statistic:>12.2f} "
            f"{r.p_value:>10.4f} {sig_str:>6} {r.effect_size:>8.4f}"
        )
    print("=" * 75)
    print(f"  α = {results[0].alpha if results else 'N/A'}   Effect size: Cliff's δ\n")


def multi_run_summary(
    scores_by_method: Dict[str, List[float]],
    metric: str = "APFD",
) -> Dict[str, Dict[str, float]]:
    """Compute summary statistics across multiple independent runs.

    Args:
        scores_by_method: Dict mapping method name → list of scores.
        metric: Metric name (for display).

    Returns:
        Dict mapping method name → {'mean', 'std', 'min', 'max', 'median'}.
    """
    summary = {}
    for method, scores in scores_by_method.items():
        arr = np.asarray(scores, dtype=float)
        summary[method] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "median": float(np.median(arr)),
        }
    return summary


def print_multi_run_summary(
    summary: Dict[str, Dict[str, float]],
    metric: str = "APFD",
) -> None:
    """Print multi-run summary statistics table."""
    print("\n" + "=" * 65)
    print(f"  Multi-Run Results — {metric}")
    print("=" * 65)
    print(f"  {'Method':<20} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print("-" * 65)
    for method, stats_dict in sorted(summary.items(), key=lambda x: -x[1]["mean"]):
        print(
            f"  {method:<20} {stats_dict['mean']:>8.4f} "
            f"{stats_dict['std']:>8.4f} {stats_dict['min']:>8.4f} "
            f"{stats_dict['max']:>8.4f}"
        )
    print("=" * 65)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cliff's delta effect size.

    Returns a value in [-1, 1]:
      > 0  : A tends to be larger
      = 0  : No difference
      < 0  : B tends to be larger
    """
    n_a, n_b = len(a), len(b)
    more = sum(1 for x in a for y in b if x > y)
    less = sum(1 for x in a for y in b if x < y)
    return (more - less) / (n_a * n_b)


def _interpret_result(p_val: float, alpha: float, mean_diff: float, effect: float) -> str:
    """Return a human-readable interpretation of the test result."""
    sig = "significantly" if p_val < alpha else "not significantly"
    direction = "better than" if mean_diff > 0 else "worse than"
    magnitude = (
        "large" if abs(effect) >= 0.474
        else "medium" if abs(effect) >= 0.33
        else "small" if abs(effect) >= 0.147
        else "negligible"
    )
    return (
        f"CUI-MTP is {sig} {direction} the baseline "
        f"(p={p_val:.4f}, {magnitude} effect Cliff's δ={effect:.3f})"
    )
