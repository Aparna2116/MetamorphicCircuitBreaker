"""
Multi-Objective Bayesian Optimizer (GP + EHVI)
================================================
Implements the core optimization engine from Section 2.5 of the paper:
"Gaussian-process-based Bayesian optimization with Expected Hypervolume
Improvement (EHVI) to iteratively learn Pareto-optimal and budget-aware
prioritization policies."

This module finds the Pareto-optimal fusion parameters α (per class) and
MR arm weights by treating prioritization effectiveness as a multi-objective
problem: maximize APFD over different Top-N budget points simultaneously.

Dependencies:
    Primary:  botorch (preferred, GPU-capable, full EHVI)
    Fallback: scikit-optimize (CPU-only, surrogate-based BO)
    Fallback2: scipy (pure random/grid search if neither available)

Usage:
    >>> optimizer = BayesianOptimizer(num_classes=10, n_mrs=8)
    >>> for iteration in range(optimizer.n_iterations):
    ...     params = optimizer.suggest()          # suggest α & arm weights
    ...     objectives = evaluate(params)          # APFD at multiple budgets
    ...     optimizer.observe(params, objectives)  # feed back to GP
    >>> best = optimizer.pareto_front()
"""

import logging
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------

def _detect_backend() -> str:
    """Detect available BO backend (botorch > skopt > scipy)."""
    try:
        import botorch  # noqa: F401
        import torch    # noqa: F401
        return "botorch"
    except ImportError:
        pass
    try:
        import skopt  # noqa: F401
        return "skopt"
    except ImportError:
        pass
    logger.warning(
        "Neither botorch nor scikit-optimize found. "
        "Falling back to quasi-random Sobol search. "
        "Install botorch for full EHVI: pip install botorch"
    )
    return "sobol"


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class OptimizationParams:
    """Parameters suggested by the optimizer for one evaluation.

    Attributes:
        alpha_per_class: Per-class fusion weights α ∈ [0, 1].
            alpha[c] controls U vs I balance for class c.
        arm_weights_per_class: Per-class MR arm weights.
            arm_weights[c][mr_name] = relative weight of that MR for class c.
        iteration: Which optimization iteration this belongs to.
    """
    alpha_per_class: Dict[int, float]
    arm_weights_per_class: Dict[int, Dict[str, float]]
    iteration: int = 0

    def global_alpha(self) -> float:
        """Mean α across all classes (useful for uncertainty-only runs)."""
        return float(np.mean(list(self.alpha_per_class.values())))


@dataclass
class ObservationRecord:
    """A single observed (params, objectives) pair."""
    params: OptimizationParams
    objectives: np.ndarray  # shape (n_budget_points,) — APFD at each Top-N


@dataclass
class ParetoSolution:
    """A Pareto-optimal solution found by the optimizer."""
    params: OptimizationParams
    objectives: np.ndarray
    hypervolume_contribution: float = 0.0


# ---------------------------------------------------------------------------
# Bayesian Optimizer
# ---------------------------------------------------------------------------

class BayesianOptimizer:
    """Multi-objective Bayesian optimizer for CUI-MTP fusion parameters.

    Learns per-class α (U vs I weight) and MR arm weights by maximizing
    APFD across multiple Top-N budget points simultaneously using a GP
    surrogate model and EHVI acquisition function.

    Paper reference: Section 2.5
        "We adopt multi-objective Bayesian optimization with Gaussian-process
         surrogate modelling and Expected Hypervolume Improvement (EHVI) to
         iteratively learn Pareto-optimal and budget-aware prioritization
         policies."

    Args:
        num_classes: Number of output classes.
        mr_names: List of MR names (defines arm weight dimensions).
        n_budget_points: Number of Top-N budget levels to optimize over.
            E.g. 5 → evaluates APFD at Top-10%, 25%, 50%, 75%, 100%.
        n_iterations: Number of BO iterations.
        n_initial_random: Number of random initialization evaluations.
        reference_point: Hypervolume reference point (worst possible objectives).

    Example:
        >>> from base_paper.metamorphic_relations.registry import MRRegistry
        >>> registry = MRRegistry(use_defaults=True)
        >>> mr_names = [mr.name for mr in registry.get_all()]
        >>> opt = BayesianOptimizer(num_classes=10, mr_names=mr_names)
        >>> params = opt.suggest()
        >>> # ... run scoring with params ...
        >>> opt.observe(params, objectives=np.array([0.7, 0.75, 0.8, 0.78, 0.76]))
        >>> pareto = opt.pareto_front()
    """

    def __init__(
        self,
        num_classes: int,
        mr_names: List[str],
        n_budget_points: int = 5,
        n_iterations: int = 30,
        n_initial_random: int = 5,
        reference_point: Optional[np.ndarray] = None,
    ) -> None:
        self.num_classes = num_classes
        self.mr_names = mr_names
        self.n_mrs = len(mr_names)
        self.n_budget_points = n_budget_points
        self.n_iterations = n_iterations
        self.n_initial_random = n_initial_random
        self.reference_point = reference_point if reference_point is not None \
            else np.zeros(n_budget_points)

        # Dimension of parameter space:
        #   num_classes alphas + num_classes * n_mrs arm weights
        self._n_alpha_dims = num_classes
        self._n_arm_dims = num_classes * self.n_mrs
        self._total_dims = self._n_alpha_dims + self._n_arm_dims

        self._backend = _detect_backend()
        self._observations: List[ObservationRecord] = []
        self._current_iteration = 0
        self._pareto_solutions: List[ParetoSolution] = []
        self._rng = np.random.default_rng(seed=42)

        # Fix 2: Pre-generate the full Sobol sequence once at construction so
        # that _sobol_sample() draws from a single coherent low-discrepancy
        # sequence rather than reconstructing a new sampler (with a different
        # seed drawn from self._rng) on every call.  This eliminates the
        # per-call RNG consumption that caused cross-run non-determinism.
        self._sobol_samples = self._generate_sobol_samples(n_initial_random)
        self._sobol_idx = 0  # index into the pre-generated array

        logger.info(
            f"BayesianOptimizer initialized: backend={self._backend}, "
            f"dims={self._total_dims}, objectives={n_budget_points}, "
            f"iterations={n_iterations}"
        )

    def _generate_sobol_samples(self, n_samples: int) -> np.ndarray:
        """Pre-generate ``n_samples`` quasi-random Sobol points.

        Uses a single Sobol sampler seeded at construction so all random-phase
        BO iterations draw from one deterministic low-discrepancy sequence.

        Args:
            n_samples: Number of points to pre-generate.

        Returns:
            Array of shape (n_samples, total_dims) in [0, 1].
        """
        try:
            from scipy.stats.qmc import Sobol
            # Use a fixed seed — NOT drawn from self._rng — so the sequence
            # is identical regardless of any prior RNG consumption.
            sampler = Sobol(d=self._total_dims, scramble=True, seed=42)
            return sampler.random(n_samples)
        except Exception:
            # Fallback: uniform random (still deterministic via self._rng)
            return self._rng.uniform(0, 1, (n_samples, self._total_dims))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def suggest(self) -> OptimizationParams:
        """Suggest the next set of parameters to evaluate.

        During the initial random phase, uses quasi-random Sobol sequences.
        After that, uses the GP surrogate + EHVI acquisition function.

        Returns:
            OptimizationParams with suggested α values and arm weights.
        """
        if self._current_iteration < self.n_initial_random or len(self._observations) < self.n_initial_random:
            x = self._sobol_sample()
        else:
            x = self._bo_suggest()

        params = self._vector_to_params(x, self._current_iteration)
        self._current_iteration += 1
        return params

    def observe(
        self,
        params: OptimizationParams,
        objectives: np.ndarray,
    ) -> None:
        """Record an observed (params, objectives) pair.

        Args:
            params: Parameters that were evaluated.
            objectives: APFD scores at each budget point, shape (n_budget_points,).
        """
        objectives = np.asarray(objectives, dtype=np.float64)
        if len(objectives) != self.n_budget_points:
            raise ValueError(
                f"Expected {self.n_budget_points} objective values, "
                f"got {len(objectives)}"
            )
        record = ObservationRecord(params=params, objectives=objectives)
        self._observations.append(record)
        self._update_pareto_front(record)
        logger.debug(
            f"Iteration {params.iteration}: objectives={objectives.round(4)}, "
            f"mean_apfd={objectives.mean():.4f}"
        )

    def pareto_front(self) -> List[ParetoSolution]:
        """Return the current Pareto-optimal solutions.

        Returns:
            List of ParetoSolution objects on the Pareto front.
            Sorted by mean objective (descending).
        """
        return sorted(
            self._pareto_solutions,
            key=lambda s: s.objectives.mean(),
            reverse=True,
        )

    def best_params(self) -> Optional[OptimizationParams]:
        """Return the parameter set with the highest mean APFD.

        Returns:
            Best OptimizationParams found so far, or None if no observations.
        """
        if not self._observations:
            return None
        best = max(self._observations, key=lambda r: r.objectives.mean())
        return best.params

    def convergence_curve(self) -> np.ndarray:
        """Return the mean APFD over all observations (convergence tracking).

        Returns:
            Array of shape (n_observations,) with running best mean APFD.
        """
        if not self._observations:
            return np.array([])
        means = [r.objectives.mean() for r in self._observations]
        return np.maximum.accumulate(means)

    # ------------------------------------------------------------------
    # Internal: Parameter encoding/decoding
    # ------------------------------------------------------------------

    def _vector_to_params(self, x: np.ndarray, iteration: int) -> OptimizationParams:
        """Convert flat parameter vector to OptimizationParams.

        Vector layout:
            x[0 : num_classes]                     → alpha per class
            x[num_classes : num_classes + n_arm_dims] → arm weights (flattened)
        """
        alpha_vals = x[: self._n_alpha_dims]
        arm_vals = x[self._n_alpha_dims :].reshape(self.num_classes, self.n_mrs)

        alpha_per_class = {c: float(np.clip(alpha_vals[c], 0.0, 1.0))
                           for c in range(self.num_classes)}

        arm_weights_per_class: Dict[int, Dict[str, float]] = {}
        for c in range(self.num_classes):
            raw = np.abs(arm_vals[c]) + 1e-6
            normalized = raw / raw.sum()
            arm_weights_per_class[c] = {
                self.mr_names[j]: float(normalized[j])
                for j in range(self.n_mrs)
            }

        return OptimizationParams(
            alpha_per_class=alpha_per_class,
            arm_weights_per_class=arm_weights_per_class,
            iteration=iteration,
        )

    def _params_to_vector(self, params: OptimizationParams) -> np.ndarray:
        """Convert OptimizationParams to flat parameter vector."""
        x = np.zeros(self._total_dims)
        for c in range(self.num_classes):
            x[c] = params.alpha_per_class.get(c, 0.5)
        for c in range(self.num_classes):
            for j, mr_name in enumerate(self.mr_names):
                idx = self._n_alpha_dims + c * self.n_mrs + j
                x[idx] = params.arm_weights_per_class.get(c, {}).get(mr_name, 1.0 / self.n_mrs)
        return x

    # ------------------------------------------------------------------
    # Internal: Sampling strategies
    # ------------------------------------------------------------------

    def _sobol_sample(self) -> np.ndarray:
        """Return the next point from the pre-generated Sobol sequence.

        Draws are consumed sequentially from the array generated at
        construction time (``self._sobol_samples``).  If the pre-generated
        supply is exhausted (shouldn't happen in normal use), falls back to
        uniform random from ``self._rng``.

        Alpha values are in [0, 1]; arm weights are in [0, 1] and will be
        normalised to a simplex later in ``_vector_to_params``.
        """
        if self._sobol_idx < len(self._sobol_samples):
            sample = self._sobol_samples[self._sobol_idx]
            self._sobol_idx += 1
            return sample
        # Fallback if more random-phase samples are requested than pre-generated
        return self._rng.uniform(0, 1, self._total_dims)

    def _bo_suggest(self) -> np.ndarray:
        """Use the selected backend to suggest the next point via EHVI."""
        if self._backend == "botorch":
            return self._suggest_botorch()
        elif self._backend == "skopt":
            return self._suggest_skopt()
        else:
            return self._suggest_random_improvement()

    def _suggest_botorch(self) -> np.ndarray:
        """Suggest next point using botorch GP + EHVI.

        Fix 3: ``torch.manual_seed`` is set to a deterministic value derived
        from the current iteration before calling ``optimize_acqf``.  This
        pins PyTorch's global RNG so the multi-start acquisition optimisation
        produces identical candidates across runs regardless of how many
        forward passes have been performed before this call.
        """
        try:
            import torch
            from botorch.models import SingleTaskGP
            from botorch.fit import fit_gpytorch_mll
            from botorch.acquisition.multi_objective import qExpectedHypervolumeImprovement
            from botorch.utils.multi_objective.box_decompositions import NondominatedPartitioning
            from botorch.optim import optimize_acqf
            from gpytorch.mlls import ExactMarginalLogLikelihood

            # Build training data
            X = torch.tensor(
                [self._params_to_vector(r.params) for r in self._observations],
                dtype=torch.float64,
            )
            Y = torch.tensor(
                [r.objectives for r in self._observations],
                dtype=torch.float64,
            )  # shape (n_obs, n_objectives)

            # Fit GP
            model = SingleTaskGP(X, Y)
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_mll(mll)

            # EHVI acquisition
            ref_point = torch.tensor(self.reference_point, dtype=torch.float64)
            partitioning = NondominatedPartitioning(ref_point=ref_point, Y=Y)
            acqf = qExpectedHypervolumeImprovement(
                model=model,
                ref_point=ref_point,
                partitioning=partitioning,
            )

            # Fix 3: Seed PyTorch before optimize_acqf so the multi-start
            # random restarts and raw_samples initialisation are deterministic.
            # Use iteration-specific seed so different BO steps are still
            # exploring distinct regions of the space.
            torch.manual_seed(42 + self._current_iteration)

            # Optimize acquisition
            bounds = torch.stack([
                torch.zeros(self._total_dims, dtype=torch.float64),
                torch.ones(self._total_dims, dtype=torch.float64),
            ])
            candidate, _ = optimize_acqf(
                acqf, bounds=bounds, q=1, num_restarts=5, raw_samples=32,
            )
            return candidate.squeeze().detach().numpy()

        except Exception as e:
            logger.warning(f"botorch EHVI failed ({e}), falling back to random.")
            return self._suggest_random_improvement()

    def _suggest_skopt(self) -> np.ndarray:
        """Suggest next point using scikit-optimize GP surrogate."""
        try:
            from skopt import Optimizer as SKOptimizer
            from skopt.space import Real

            space = [Real(0.0, 1.0) for _ in range(self._total_dims)]

            if not hasattr(self, "_skopt_optimizer"):
                self._skopt_optimizer = SKOptimizer(
                    dimensions=space,
                    base_estimator="GP",
                    acq_func="EI",
                    random_state=42,
                )
                # Seed with existing observations
                for rec in self._observations:
                    x = self._params_to_vector(rec.params).tolist()
                    # skopt minimizes, so negate objectives; use mean APFD as scalar
                    self._skopt_optimizer.tell(x, -float(rec.objectives.mean()))

            next_x = self._skopt_optimizer.ask()
            # Feed the last observation
            last = self._observations[-1]
            x_last = self._params_to_vector(last.params).tolist()
            self._skopt_optimizer.tell(x_last, -float(last.objectives.mean()))
            return np.array(next_x)

        except Exception as e:
            logger.warning(f"skopt failed ({e}), falling back to random.")
            return self._suggest_random_improvement()

    def _suggest_random_improvement(self) -> np.ndarray:
        """Perturbation-based random search around the current best."""
        if not self._observations:
            return self._rng.uniform(0, 1, self._total_dims)

        best = max(self._observations, key=lambda r: r.objectives.mean())
        x_best = self._params_to_vector(best.params)
        # Random perturbation with decaying sigma
        sigma = max(0.05, 0.3 * (1.0 - self._current_iteration / self.n_iterations))
        x_new = x_best + self._rng.normal(0, sigma, self._total_dims)
        return np.clip(x_new, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Internal: Pareto front tracking
    # ------------------------------------------------------------------

    def _update_pareto_front(self, record: ObservationRecord) -> None:
        """Update the Pareto front with a new observation (maximize all objectives)."""
        new_obj = record.objectives
        dominated = False
        to_remove = []

        for sol in self._pareto_solutions:
            # Is the new point dominated by this existing solution?
            if np.all(sol.objectives >= new_obj) and np.any(sol.objectives > new_obj):
                dominated = True
                break
            # Does the new point dominate this existing solution?
            if np.all(new_obj >= sol.objectives) and np.any(new_obj > sol.objectives):
                to_remove.append(sol)

        for sol in to_remove:
            self._pareto_solutions.remove(sol)

        if not dominated:
            hv = self._hypervolume_contribution(new_obj)
            self._pareto_solutions.append(
                ParetoSolution(params=record.params, objectives=new_obj,
                               hypervolume_contribution=hv)
            )

    def _hypervolume_contribution(self, objectives: np.ndarray) -> float:
        """Approximate hypervolume contribution relative to reference point."""
        dominated_volume = np.prod(np.maximum(objectives - self.reference_point, 0))
        return float(dominated_volume)

    def summary(self) -> str:
        """Return a human-readable summary of optimization progress."""
        n_obs = len(self._observations)
        if n_obs == 0:
            return "BayesianOptimizer: No observations yet."
        means = [r.objectives.mean() for r in self._observations]
        return (
            f"BayesianOptimizer Summary\n"
            f"  Backend       : {self._backend}\n"
            f"  Iterations    : {self._current_iteration} / {self.n_iterations}\n"
            f"  Observations  : {n_obs}\n"
            f"  Best mean APFD: {max(means):.4f}\n"
            f"  Pareto front  : {len(self._pareto_solutions)} solutions\n"
            f"  Convergence   : {self.convergence_curve().round(4).tolist()}"
        )
