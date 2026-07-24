"""
Class-Conditioned MR Pool Builder
===================================
Implements the class-specific MR candidate pool construction described in
Section 2.5 of the paper. Rather than applying all MRs uniformly, this
module builds per-class MR pools — selecting the MRs most behaviourally
informative for each predicted class.

The pool is built from calibration statistics and updated during the
Bayesian optimization loop via arm-level weighting.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation
from base_paper.metamorphic_relations.registry import MRRegistry


@dataclass
class MRPoolEntry:
    """Represents a single MR candidate in a class pool.

    Attributes:
        mr: The MetamorphicRelation instance.
        arm_weight: Learned arm weight (updated by Bayesian optimizer).
        mean_u_score: Running mean uncertainty score for this MR/class.
        mean_i_score: Running mean interpretability score for this MR/class.
        n_observations: Number of times this arm has been pulled.
    """
    mr: MetamorphicRelation
    arm_weight: float = 1.0
    mean_u_score: float = 0.0
    mean_i_score: float = 0.0
    n_observations: int = 0

    @property
    def name(self) -> str:
        return self.mr.name

    def update(self, u_score: float, i_score: float) -> None:
        """Online update of running statistics (Welford's algorithm)."""
        self.n_observations += 1
        n = self.n_observations
        self.mean_u_score += (u_score - self.mean_u_score) / n
        self.mean_i_score += (i_score - self.mean_i_score) / n


class ClassConditionedMRPool:
    """Builds and manages per-class MR candidate pools.

    For each predicted class, maintains a ranked pool of MRs with
    learned arm weights. The weights reflect how informative each MR
    has been for detecting faults in that class.

    Paper reference: Section 2.5 — "Class-specific MR candidate pools"

    Args:
        registry: MRRegistry containing all available MRs.
        num_classes: Number of output classes in the model.

    Example:
        >>> pool = ClassConditionedMRPool(registry, num_classes=10)
        >>> pool.initialize_from_calibration(cal_scores, predicted_classes)
        >>> mrs = pool.get_mrs_for_class(cls=3, top_k=5)
    """

    def __init__(
        self,
        registry: MRRegistry,
        num_classes: int,
    ) -> None:
        self.registry = registry
        self.num_classes = num_classes
        self._all_mrs: List[MetamorphicRelation] = registry.get_all()

        # class → list of MRPoolEntry (one per MR)
        self._pools: Dict[int, List[MRPoolEntry]] = {
            c: [MRPoolEntry(mr=mr) for mr in self._all_mrs]
            for c in range(num_classes)
        }

    def initialize_from_calibration(
        self,
        u_scores: Dict[str, np.ndarray],
        i_scores: Dict[str, np.ndarray],
        predicted_classes: List[int],
    ) -> None:
        """Seed arm weights from calibration uncertainty/interpretability scores.

        For each class and MR, computes the mean scores observed during
        calibration and uses them as initial arm weights (higher variance
        = higher initial weight, as more informative MRs should be preferred).

        Args:
            u_scores: Dict mapping MR name → array of U scores (shape N,).
            i_scores: Dict mapping MR name → array of I scores (shape N,).
            predicted_classes: Predicted class for each calibration sample.
        """
        predicted_classes = np.asarray(predicted_classes)

        for cls in range(self.num_classes):
            class_mask = predicted_classes == cls
            if class_mask.sum() == 0:
                continue

            pool = self._pools[cls]
            for entry in pool:
                mr_name = entry.name
                if mr_name in u_scores and class_mask.any():
                    cls_u = u_scores[mr_name][class_mask]
                    cls_i = i_scores[mr_name][class_mask]
                    entry.mean_u_score = float(cls_u.mean())
                    entry.mean_i_score = float(cls_i.mean())
                    entry.n_observations = int(class_mask.sum())
                    # Initial weight = combined score variability (proxy for info gain)
                    combined_std = float(cls_u.std() + cls_i.std() + 1e-6)
                    entry.arm_weight = combined_std

        # Normalize arm weights within each class
        self._normalize_weights()

    def get_mrs_for_class(
        self,
        cls: int,
        top_k: Optional[int] = None,
    ) -> List[MetamorphicRelation]:
        """Return MRs for a class, sorted by descending arm weight.

        Args:
            cls: Predicted class index.
            top_k: If set, return only the top-k MRs.

        Returns:
            List of MetamorphicRelation instances, highest-weight first.
        """
        if cls not in self._pools:
            return self._all_mrs  # Fallback: use all MRs

        pool = sorted(
            self._pools[cls],
            key=lambda e: e.arm_weight,
            reverse=True,
        )
        mrs = [e.mr for e in pool]
        return mrs[:top_k] if top_k is not None else mrs

    def get_weighted_mrs_for_class(
        self,
        cls: int,
    ) -> List[Tuple[MetamorphicRelation, float]]:
        """Return (MR, arm_weight) pairs for a class, sorted by weight.

        Args:
            cls: Predicted class index.

        Returns:
            List of (MetamorphicRelation, weight) tuples.
        """
        if cls not in self._pools:
            return [(mr, 1.0 / len(self._all_mrs)) for mr in self._all_mrs]

        pool = sorted(
            self._pools[cls],
            key=lambda e: e.arm_weight,
            reverse=True,
        )
        return [(e.mr, e.arm_weight) for e in pool]

    def update_arm_weights(
        self,
        cls: int,
        arm_weights: Dict[str, float],
    ) -> None:
        """Update arm weights for a class (called by Bayesian optimizer).

        Args:
            cls: Class index.
            arm_weights: Dict mapping MR name → new weight.
        """
        if cls not in self._pools:
            return
        for entry in self._pools[cls]:
            if entry.name in arm_weights:
                entry.arm_weight = arm_weights[entry.name]
        self._normalize_weights(classes=[cls])

    def record_observation(
        self,
        cls: int,
        mr_name: str,
        u_score: float,
        i_score: float,
    ) -> None:
        """Record a new observation for a given class/MR arm.

        Args:
            cls: Predicted class.
            mr_name: MR name string.
            u_score: Observed uncertainty score.
            i_score: Observed interpretability score.
        """
        if cls not in self._pools:
            return
        for entry in self._pools[cls]:
            if entry.name == mr_name:
                entry.update(u_score, i_score)
                break

    def get_arm_weights(self, cls: int) -> Dict[str, float]:
        """Return current arm weights for a class.

        Args:
            cls: Class index.

        Returns:
            Dict mapping MR name → weight.
        """
        if cls not in self._pools:
            return {mr.name: 1.0 / len(self._all_mrs) for mr in self._all_mrs}
        return {e.name: e.arm_weight for e in self._pools[cls]}

    def _normalize_weights(self, classes: Optional[List[int]] = None) -> None:
        """Normalize arm weights within each class to sum to 1."""
        targets = classes if classes is not None else list(self._pools.keys())
        for cls in targets:
            pool = self._pools[cls]
            total = sum(e.arm_weight for e in pool) + 1e-9
            for entry in pool:
                entry.arm_weight /= total

    def summary(self) -> str:
        """Return a human-readable summary of all pool weights."""
        lines = ["ClassConditionedMRPool Summary"]
        lines.append("=" * 50)
        for cls in sorted(self._pools.keys()):
            lines.append(f"\nClass {cls}:")
            pool = sorted(self._pools[cls], key=lambda e: e.arm_weight, reverse=True)
            for entry in pool:
                lines.append(
                    f"  {entry.name:<25} weight={entry.arm_weight:.4f}  "
                    f"obs={entry.n_observations}"
                )
        return "\n".join(lines)
