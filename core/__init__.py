"""
Core Package
=============
Provides the high-level prioritization, uncertainty scoring, interpretability
drift, and transformation utilities used by the experiment scripts and
the circuit breaker runtime.
"""

from core.transformations import (
    TransformPipeline,
    build_mr_from_config,
    get_all_mrs,
    get_default_registry,
    get_fast_mrs,
)
from core.uncertainty import CUIUncertaintyScorer, compute_uncertainty_score, jsd
from core.interpretability import (
    CUIInterpretabilityScorer,
    compute_interpretability_drift,
    cosine_dissimilarity,
)
from core.prioritization import CUIMTPPrioritizer, ScoredTestCase
from core.mr_pool import ClassConditionedMRPool, MRPoolEntry
from core.bayesian_optimizer import BayesianOptimizer, OptimizationParams, ParetoSolution

__all__ = [
    # Transformations
    "TransformPipeline",
    "build_mr_from_config",
    "get_all_mrs",
    "get_fast_mrs",
    "get_default_registry",
    # Uncertainty
    "CUIUncertaintyScorer",
    "compute_uncertainty_score",
    "jsd",
    # Interpretability
    "CUIInterpretabilityScorer",
    "compute_interpretability_drift",
    "cosine_dissimilarity",
    # Prioritization
    "CUIMTPPrioritizer",
    "ScoredTestCase",
    # MR Pool (class-conditioned)
    "ClassConditionedMRPool",
    "MRPoolEntry",
    # Bayesian Optimizer
    "BayesianOptimizer",
    "OptimizationParams",
    "ParetoSolution",
]
