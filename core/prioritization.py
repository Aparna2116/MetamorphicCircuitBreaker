"""
Full CUI-MTP Prioritizer (Paper Section 2.5)
=============================================
Implements the complete Class-adaptive Uncertainty-Interpretability
Metamorphic Test Case Prioritization algorithm including:

  - CUI-MTP-Class : per-class α adaptation only
  - CUI-MTP-Arm   : per-class MR arm-weight adaptation only
  - CUI-MTP (full): both class-level and arm-level adaptation
                    with multi-objective Bayesian optimization (GP+EHVI)

Paper: "Class-adaptive oracle-free metamorphic test case prioritization
        framework for vision-based deep neural networks"
        Scientific Reports, 2026. — Junhan Li et al.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation
from base_paper.metamorphic_relations.registry import MRRegistry
from base_paper.scoring.uncertainty import UncertaintyScorer
from base_paper.scoring.interpretability import InterpretabilityScorer
from base_paper.evaluation.metrics import compute_apfd
from core.mr_pool import ClassConditionedMRPool
from core.bayesian_optimizer import BayesianOptimizer, OptimizationParams

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scored test case container
# ---------------------------------------------------------------------------

@dataclass
class ScoredTestCase:
    """Scored test case with all intermediate signals.

    Attributes:
        test_id: Index of the test case in the input dataset.
        predicted_class: Model's predicted class.
        uncertainty_score: U-score (JSD-based).
        interpretability_score: I-score (Grad-CAM drift).
        alpha_used: Per-class alpha used for this test case.
        mr_weights_used: MR arm weights used for this test case.
        cui_score: Combined CUI score before class normalization.
        adaptive_priority_score: Final class-normalized priority score.
        is_fault: True if model prediction is wrong (None = oracle not available).
    """
    test_id: int
    predicted_class: int
    uncertainty_score: float
    interpretability_score: float
    alpha_used: float
    mr_weights_used: Dict[str, float] = field(default_factory=dict)
    cui_score: float = 0.0
    adaptive_priority_score: float = 0.0
    is_fault: Optional[bool] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "predicted_class": self.predicted_class,
            "uncertainty_score": self.uncertainty_score,
            "interpretability_score": self.interpretability_score,
            "alpha_used": self.alpha_used,
            "cui_score": self.cui_score,
            "adaptive_priority_score": self.adaptive_priority_score,
            "is_fault": self.is_fault,
        }


# ---------------------------------------------------------------------------
# Main CUI-MTP Prioritizer
# ---------------------------------------------------------------------------

class CUIMTPPrioritizer:
    """Full CUI-MTP test case prioritizer with Bayesian fusion optimization.

    Supports three operating modes:
      - ``'class'``  : class-level α adaptation only (CUI-MTP-Class)
      - ``'arm'``    : MR arm-weight adaptation only (CUI-MTP-Arm)
      - ``'full'``   : both class + arm adaptation (full CUI-MTP)
      - ``'static'`` : fixed α, uniform arms (ablation baseline)

    The Bayesian optimization loop iteratively learns per-class α values
    and MR arm weights by maximizing APFD across multiple Top-N budgets.
    In oracle-free mode (no ground truth), the optimizer uses proxy
    objectives (predictive uncertainty variance as a budget proxy).

    Args:
        model: PyTorch vision model in eval mode.
        num_classes: Number of model output classes.
        target_layer: Convolutional layer for Grad-CAM. If None,
            falls back to uncertainty-only scoring (I-score = 0).
        device: Torch device.
        mode: Adaptation mode — 'full', 'class', 'arm', or 'static'.
        alpha: Initial/fixed α (used in 'static' mode or as initial guess).
        n_bo_iterations: Number of Bayesian optimization iterations.
        n_initial_random: BO random initialization rounds.

    Example:
        >>> from models.loaders import load_model
        >>> model = load_model("resnet18", num_classes=10)
        >>> prioritizer = CUIMTPrioritizer(model, num_classes=10, mode='full')
        >>> prioritizer.calibrate(cal_images, preprocess)
        >>> ranked = prioritizer.prioritize(test_images, preprocess)
    """

    def __init__(
        self,
        model: nn.Module,
        num_classes: int = 10,
        target_layer: Optional[nn.Module] = None,
        device: str = "cpu",
        mode: str = "full",
        alpha: float = 0.5,
        n_bo_iterations: int = 20,
        n_initial_random: int = 5,
        cam_extractor: Optional[Any] = None,
    ) -> None:
        valid_modes = ("full", "class", "arm", "static")
        if mode not in valid_modes:
            raise ValueError(f"mode must be one of {valid_modes}, got '{mode}'")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")

        if target_layer is None and cam_extractor is not None:
            if hasattr(cam_extractor, "target_layer") and cam_extractor.target_layer is not None:
                target_layer = cam_extractor.target_layer
            elif isinstance(cam_extractor, nn.Module):
                target_layer = cam_extractor

        self.model = model
        self.model.eval()
        self.num_classes = num_classes
        self.target_layer = target_layer
        self.cam_extractor = cam_extractor
        self.device = torch.device(device)
        self.mode = mode
        self.alpha = alpha
        self.n_bo_iterations = n_bo_iterations

        # Scoring components
        self._u_scorer = UncertaintyScorer(model, device=device)
        self._i_scorer = (
            InterpretabilityScorer(model, target_layer, device=device)
            if target_layer is not None
            else None
        )

        # MR registry and pool
        self._registry = MRRegistry(use_defaults=True)
        self._all_mrs = self._registry.get_all()
        self._mr_names = [mr.name for mr in self._all_mrs]

        # Class-conditioned MR pools
        self._mr_pool = ClassConditionedMRPool(self._registry, num_classes)

        # Bayesian optimizer
        n_budgets = 5  # APFD at Top-10%, 25%, 50%, 75%, 100%
        self._optimizer = BayesianOptimizer(
            num_classes=num_classes,
            mr_names=self._mr_names,
            n_budget_points=n_budgets,
            n_iterations=n_bo_iterations,
            n_initial_random=n_initial_random,
        )

        # Best learned parameters (set after calibration)
        self._best_params: Optional[OptimizationParams] = None
        self._is_calibrated = False


    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(
        self,
        calibration_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> None:
        """Calibrate the prioritizer using a set of calibration images.

        In oracle-free mode (ground_truth_labels=None), uses predictive
        uncertainty variance as a proxy objective for Bayesian optimization.
        When labels are available, uses actual APFD.

        Args:
            calibration_images: Calibration PIL images.
            preprocess_transform: Torchvision transform pipeline.
            ground_truth_labels: Optional ground truth for oracle-based BO.
            verbose: Print progress.
        """
        if verbose:
            logger.info(f"Calibrating CUI-MTP ({self.mode} mode) on "
                        f"{len(calibration_images)} images...")

        # Step 1: Score all calibration images with all MRs
        u_scores_per_mr: Dict[str, np.ndarray] = {}
        i_scores_per_mr: Dict[str, np.ndarray] = {}
        predicted_classes: List[int] = []

        for mr in self._all_mrs:
            u = self._u_scorer.score_batch(
                calibration_images, [mr], preprocess_transform,
                aggregation="max", verbose=False
            )
            u_scores_per_mr[mr.name] = u

            if self._i_scorer is not None:
                i = self._i_scorer.score_batch(
                    calibration_images, [mr], preprocess_transform,
                    aggregation="max", verbose=False
                )
            else:
                i = np.zeros(len(calibration_images))
            i_scores_per_mr[mr.name] = i

        # Get predicted classes
        self.model.eval()
        for img in calibration_images:
            with torch.no_grad():
                t = preprocess_transform(img).unsqueeze(0).to(self.device)
                pred = int(self.model(t).argmax(dim=1).item())
            predicted_classes.append(pred)

        # Step 2: Initialize MR pool from calibration stats
        self._mr_pool.initialize_from_calibration(
            u_scores_per_mr, i_scores_per_mr, predicted_classes
        )

        if verbose:
            logger.info("MR pool initialized. Starting Bayesian optimization...")

        # Step 3: Bayesian optimization loop
        if self.mode != "static":
            self._run_bo_loop(
                u_scores_per_mr, i_scores_per_mr,
                predicted_classes, ground_truth_labels, verbose
            )

        # Step 4: Use best found parameters
        self._best_params = self._optimizer.best_params()
        if self._best_params is None:
            # Fallback: uniform params
            self._best_params = OptimizationParams(
                alpha_per_class={c: self.alpha for c in range(self.num_classes)},
                arm_weights_per_class={
                    c: {mr: 1.0 / len(self._mr_names) for mr in self._mr_names}
                    for c in range(self.num_classes)
                },
            )

        # Apply best arm weights to pool
        for c in range(self.num_classes):
            self._mr_pool.update_arm_weights(
                c, self._best_params.arm_weights_per_class.get(c, {})
            )

        self._is_calibrated = True
        if verbose:
            logger.info("Calibration complete.")
            logger.info(self._optimizer.summary())

    # ------------------------------------------------------------------
    # Prioritization
    # ------------------------------------------------------------------

    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """Prioritize a test suite in descending order of fault likelihood.

        Args:
            test_images: List of PIL test images.
            preprocess_transform: Torchvision preprocessing pipeline.
            ground_truth_labels: Optional ground truth for evaluation.
            verbose: Print progress.

        Returns:
            List of dicts sorted by adaptive_priority_score (descending).
        """
        if not self._is_calibrated and self.mode != "static":
            logger.warning(
                "Prioritizer not calibrated. Using default static α=0.5. "
                "Call calibrate() for best results."
            )

        scored = []
        self.model.eval()

        for idx, img in enumerate(test_images):
            # Get prediction
            with torch.no_grad():
                t = preprocess_transform(img).unsqueeze(0).to(self.device)
                logits = self.model(t)
                pred_class = int(logits.argmax(dim=1).item())

            # Get per-class parameters
            alpha = self._get_alpha(pred_class)
            mrs_for_class = self._get_mrs_for_class(pred_class)
            mr_weights = self._get_arm_weights(pred_class)

            # Compute U-score (weighted over MRs)
            u_score = self._compute_weighted_u(img, mrs_for_class, mr_weights, preprocess_transform)

            # Compute I-score (weighted over MRs)
            i_score = self._compute_weighted_i(img, pred_class, mrs_for_class, mr_weights, preprocess_transform)

            # CUI score
            cui = alpha * u_score + (1.0 - alpha) * i_score

            tc = ScoredTestCase(
                test_id=idx,
                predicted_class=pred_class,
                uncertainty_score=u_score,
                interpretability_score=i_score,
                alpha_used=alpha,
                mr_weights_used=mr_weights,
                cui_score=cui,
                is_fault=(
                    None if ground_truth_labels is None
                    else (pred_class != ground_truth_labels[idx])
                ),
            )
            scored.append(tc)

        # Class-adaptive normalization
        scored = self._class_normalize(scored)

        # Sort descending
        scored.sort(key=lambda tc: tc.adaptive_priority_score, reverse=True)
        return [tc.as_dict() for tc in scored]

    # ------------------------------------------------------------------
    # Tensor-based prioritize (for compatibility with old API)
    # ------------------------------------------------------------------

    def prioritize_test_suite(
        self,
        test_dataset: list,
        transform_func,
    ) -> List[Dict[str, Any]]:
        """Tensor-based interface for backward compatibility.

        Args:
            test_dataset: List of input tensors (each shape [1, C, H, W]).
            transform_func: Callable that applies a single MR-like transform
                to a tensor.

        Returns:
            Ranked list of dicts with test_id, cui_score, adaptive_priority_score.
        """
        self.model.eval()
        scored = []

        for idx, img_tensor in enumerate(test_dataset):
            with torch.no_grad():
                logits_orig = self.model(img_tensor)
                probs_orig = torch.softmax(logits_orig, dim=1)[0]
                pred_class = int(probs_orig.argmax().item())

            trans_tensor = transform_func(img_tensor)
            with torch.no_grad():
                logits_trans = self.model(trans_tensor)
                probs_trans = torch.softmax(logits_trans, dim=1)[0]

            alpha = self._get_alpha(pred_class)
            u_score = self._tensor_uncertainty(probs_orig, probs_trans)
            i_score = 0.0  # No Grad-CAM in tensor mode without extractor
            if self._i_scorer is not None:
                try:
                    cam_o = self._i_scorer.extractor.generate(img_tensor, pred_class)
                    cam_t = self._i_scorer.extractor.generate(trans_tensor, pred_class)
                    cam_o_t = torch.from_numpy(cam_o).float()
                    cam_t_t = torch.from_numpy(cam_t).float()
                    sim = F.cosine_similarity(cam_o_t.view(1, -1), cam_t_t.view(1, -1))
                    i_score = float(1.0 - sim.item())
                except Exception:
                    pass

            cui = alpha * u_score + (1.0 - alpha) * i_score
            scored.append({
                "test_id": idx,
                "predicted_class": pred_class,
                "uncertainty_score": u_score,
                "interpretability_score": i_score,
                "alpha_used": alpha,
                "cui_score": cui,
                "adaptive_priority_score": cui,
            })

        # Class-adaptive normalization
        class_means: Dict[int, float] = {}
        for item in scored:
            c = item["predicted_class"]
            class_means.setdefault(c, [])
            class_means[c].append(item["cui_score"])
        class_means = {c: np.mean(v) + 1e-6 for c, v in class_means.items()}

        for item in scored:
            item["adaptive_priority_score"] = item["cui_score"] / class_means[item["predicted_class"]]

        scored.sort(key=lambda x: x["adaptive_priority_score"], reverse=True)
        return scored

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_alpha(self, cls: int) -> float:
        """Get fusion weight α for a class."""
        if self.mode == "static":
            return self.alpha
        if self._best_params is not None:
            return self._best_params.alpha_per_class.get(cls, self.alpha)
        return self.alpha

    def _get_mrs_for_class(self, cls: int) -> List[MetamorphicRelation]:
        """Get ordered MRs for a class (by arm weight)."""
        if self.mode in ("static", "class"):
            return self._all_mrs
        return self._mr_pool.get_mrs_for_class(cls)

    def _get_arm_weights(self, cls: int) -> Dict[str, float]:
        """Get MR arm weights for a class."""
        if self.mode in ("static", "class"):
            return {mr.name: 1.0 / len(self._all_mrs) for mr in self._all_mrs}
        return self._mr_pool.get_arm_weights(cls)

    def _compute_weighted_u(
        self,
        image: Image.Image,
        mrs: List[MetamorphicRelation],
        weights: Dict[str, float],
        transform,
    ) -> float:
        """Compute arm-weight-averaged uncertainty score."""
        total, total_w = 0.0, 0.0
        for mr in mrs:
            u = self._u_scorer.score(image, mr, transform)
            w = weights.get(mr.name, 1.0 / len(mrs))
            total += w * u
            total_w += w
        return total / (total_w + 1e-9)

    def _compute_weighted_i(
        self,
        image: Image.Image,
        pred_class: int,
        mrs: List[MetamorphicRelation],
        weights: Dict[str, float],
        transform,
    ) -> float:
        """Compute arm-weight-averaged interpretability score."""
        if self._i_scorer is None:
            return 0.0
        total, total_w = 0.0, 0.0
        for mr in mrs:
            i = self._i_scorer.score(image, mr, transform)
            w = weights.get(mr.name, 1.0 / len(mrs))
            total += w * i
            total_w += w
        return total / (total_w + 1e-9)

    def _tensor_uncertainty(
        self, probs_orig: torch.Tensor, probs_trans: torch.Tensor
    ) -> float:
        """Tensor-based uncertainty score (entropy change + KL)."""
        eps = 1e-9
        ent_o = -torch.sum(probs_orig * torch.log(probs_orig + eps)).item()
        ent_t = -torch.sum(probs_trans * torch.log(probs_trans + eps)).item()
        kl = F.kl_div((probs_trans + eps).log(), probs_orig + eps, reduction="batchmean").item()
        return abs(ent_t - ent_o) + kl

    def _class_normalize(self, scored: List[ScoredTestCase]) -> List[ScoredTestCase]:
        """Apply class-adaptive normalization to CUI scores."""
        class_groups: Dict[int, List[float]] = {}
        for tc in scored:
            class_groups.setdefault(tc.predicted_class, []).append(tc.cui_score)
        class_means = {c: np.mean(v) + 1e-6 for c, v in class_groups.items()}
        for tc in scored:
            tc.adaptive_priority_score = tc.cui_score / class_means[tc.predicted_class]
        return scored

    def _run_bo_loop(
        self,
        u_scores_per_mr: Dict[str, np.ndarray],
        i_scores_per_mr: Dict[str, np.ndarray],
        predicted_classes: List[int],
        ground_truth_labels: Optional[List[int]],
        verbose: bool,
    ) -> None:
        """Run the Bayesian optimization loop on calibration data."""
        budget_fractions = [0.1, 0.25, 0.5, 0.75, 1.0]
        n = len(predicted_classes)

        for bo_iter in range(self.n_bo_iterations):
            params = self._optimizer.suggest()

            # Compute CUI scores with suggested params
            cui_scores = np.zeros(n)
            for idx in range(n):
                cls = predicted_classes[idx]
                alpha = params.alpha_per_class.get(cls, 0.5)
                arm_w = params.arm_weights_per_class.get(cls, {})

                # Weighted U and I scores across MRs
                u_val, i_val, w_total = 0.0, 0.0, 0.0
                for mr_name in self._mr_names:
                    w = arm_w.get(mr_name, 1.0 / len(self._mr_names))
                    u_val += w * u_scores_per_mr[mr_name][idx]
                    i_val += w * i_scores_per_mr[mr_name][idx]
                    w_total += w
                u_val /= (w_total + 1e-9)
                i_val /= (w_total + 1e-9)
                cui_scores[idx] = alpha * u_val + (1.0 - alpha) * i_val

            # Class-adaptive normalization
            for cls in set(predicted_classes):
                mask = np.array(predicted_classes) == cls
                cls_mean = cui_scores[mask].mean() + 1e-6
                cui_scores[mask] /= cls_mean

            priority_order = list(np.argsort(-cui_scores))

            # Objectives: APFD at each budget fraction
            if ground_truth_labels is not None:
                fault_labels = [
                    ground_truth_labels[i] != predicted_classes[i]
                    for i in range(n)
                ]
                # compute_apfd uses priority_order[i] as an index into fault_labels,
                # so fault_labels MUST be the full-length array.
                # Only slice priority_order to implement the Top-N budget cutoff.
                objectives = np.array([
                    compute_apfd(
                        priority_order[:max(1, int(f * n))],
                        fault_labels,           # always full-length
                    )
                    for f in budget_fractions
                ])
            else:
                # Oracle-free proxy: variance of CUI scores in top budget fractions
                objectives = np.array([
                    float(cui_scores[priority_order[:max(1, int(f * n))]].mean())
                    for f in budget_fractions
                ])

            self._optimizer.observe(params, objectives)

            if verbose and (bo_iter % 5 == 0 or bo_iter == self.n_bo_iterations - 1):
                logger.info(
                    f"  BO iter {bo_iter+1}/{self.n_bo_iterations}: "
                    f"mean_obj={objectives.mean():.4f}"
                )

            # Update arm weights in pool
            for c in range(self.num_classes):
                self._mr_pool.update_arm_weights(
                    c, params.arm_weights_per_class.get(c, {})
                )