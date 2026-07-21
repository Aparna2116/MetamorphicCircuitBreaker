"""
Statistical Tests for Method Comparison
=========================================
Wilcoxon signed-rank test for pairwise comparison of prioritization methods.
Used to determine if UI-SumRank differences are statistically significant.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


def wilcoxon_test(
    scores_a: List[float],
    scores_b: List[float],
    alternative: str = "two-sided",
) -> Tuple[float, float, bool]:
    """Wilcoxon signed-rank test between two sets of scores.

    Args:
        scores_a: Scores from method A (e.g., UI-SumRank APFD scores).
        scores_b: Scores from method B (e.g., DeepGini APFD scores).
        alternative: Hypothesis type: 'two-sided', 'greater', or 'less'.

    Returns:
        Tuple of (statistic, p_value, is_significant_at_0.05).
    """
    stat, p_value = stats.wilcoxon(scores_a, scores_b, alternative=alternative)
    return float(stat), float(p_value), p_value < 0.05


def compare_methods(
    results: Dict[str, List[float]],
    reference_method: str = "UI-SumRank",
    alpha: float = 0.05,
) -> Dict[str, Dict]:
    """Compare all methods against a reference using Wilcoxon tests.

    Args:
        results: Dict mapping method_name → list of APFD scores across runs.
        reference_method: Name of the method to compare against.
        alpha: Significance level (default 0.05).

    Returns:
        Dict mapping method_name → {'statistic', 'p_value', 'significant', 'effect'}.
    """
    if reference_method not in results:
        raise KeyError(f"Reference method '{reference_method}' not found in results.")

    ref_scores = np.array(results[reference_method])
    comparison = {}

    for method, scores in results.items():
        if method == reference_method:
            continue
        scores_arr = np.array(scores)
        stat, p_val, sig = wilcoxon_test(ref_scores.tolist(), scores_arr.tolist())
        effect = float(np.mean(ref_scores) - np.mean(scores_arr))
        comparison[method] = {
            "statistic": stat,
            "p_value": p_val,
            "significant": sig,
            "mean_diff": effect,
            "ref_mean": float(np.mean(ref_scores)),
            "method_mean": float(np.mean(scores_arr)),
        }

    return comparison
