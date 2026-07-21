"""Evaluation metrics module."""
from base_paper.evaluation.metrics import compute_apfd, compute_rauc, EvaluationResult
from base_paper.evaluation.statistical_tests import wilcoxon_test, compare_methods
from base_paper.evaluation.visualizer import Visualizer

__all__ = [
    "compute_apfd", "compute_rauc", "EvaluationResult",
    "wilcoxon_test", "compare_methods", "Visualizer"
]
