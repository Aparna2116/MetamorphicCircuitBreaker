"""
Class-Adaptive Threshold Manager
==================================
Manages per-class brittleness thresholds used by the circuit breaker
to decide when to trip (OPEN) and when to recover (CLOSED).

Background:
    A single global threshold for all classes is suboptimal because:
    - Some classes are inherently harder (visually ambiguous, rare training data)
    - A fixed threshold leads to high false-positive rates for easy classes
      and high false-negative rates for hard classes

    Class-adaptive thresholds are learned from calibration data (a small
    representative sample run through UI-SumRank scoring) and set per class
    to balance sensitivity and specificity.

Extension point:
    Subclass ThresholdManager and override ``compute_threshold`` for
    custom threshold strategies (e.g., percentile-based, Bayesian, etc.)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


class ThresholdManager:
    """Manages class-adaptive UI-SumRank thresholds for circuit breaking.

    Two calibration modes:
        1. Percentile-based: threshold = percentile(scores, percentile) per class
        2. Mean+k*std: threshold = mean + k * std per class

    Args:
        mode: Calibration mode ('percentile' or 'mean_std').
        percentile: For percentile mode — fraction of scores to exceed to trip
            the circuit (default: 0.8 = 80th percentile).
        k_std: For mean_std mode — number of std deviations above mean.
        global_threshold: Fallback threshold for unseen classes.

    Example:
        >>> manager = ThresholdManager(mode='percentile', percentile=0.8)
        >>> manager.calibrate(scores, predicted_classes)
        >>> thresh = manager.get_threshold(class_idx=3)
    """

    def __init__(
        self,
        mode: str = "percentile",
        percentile: float = 0.8,
        k_std: float = 2.0,
        global_threshold: float = 0.5,
    ) -> None:
        if mode not in ("percentile", "mean_std"):
            raise ValueError("mode must be 'percentile' or 'mean_std'")
        if not 0.0 <= percentile <= 1.0:
            raise ValueError(
                f"percentile must be a fraction in [0.0, 1.0], got {percentile}. "
                "Example: use 0.8 for the 80th percentile, not 80."
            )
        if k_std < 0:
            raise ValueError(f"k_std must be non-negative, got {k_std}")
        self.mode = mode
        self.percentile = percentile
        self.k_std = k_std
        self.global_threshold = global_threshold
        self._class_thresholds: Dict[int, float] = {}
        self._is_calibrated: bool = False

    def calibrate(
        self,
        scores: np.ndarray,
        predicted_classes: List[int],
        min_samples_per_class: int = 5,
    ) -> Dict[int, float]:
        """Calibrate per-class thresholds from reference scores.

        Args:
            scores: UI-SumRank brittleness scores from calibration data (N,).
            predicted_classes: Predicted class indices from calibration data (N,).
            min_samples_per_class: Minimum samples needed to estimate a threshold.
                Classes with fewer samples use the global_threshold.

        Returns:
            Dict mapping class_idx → threshold value.
        """
        scores_arr = np.asarray(scores)
        classes = np.unique(predicted_classes)

        for cls in classes:
            mask = np.array(predicted_classes) == cls
            cls_scores = scores_arr[mask]

            if len(cls_scores) < min_samples_per_class:
                # Not enough data — use global threshold
                self._class_thresholds[int(cls)] = self.global_threshold
                continue

            threshold = self._compute_threshold(cls_scores)
            self._class_thresholds[int(cls)] = float(threshold)

        self._is_calibrated = True
        return dict(self._class_thresholds)

    def _compute_threshold(self, scores: np.ndarray) -> float:
        """Compute threshold value from a class's score distribution.

        Args:
            scores: Score samples for one class.

        Returns:
            Threshold value.
        """
        if self.mode == "percentile":
            return float(np.percentile(scores, self.percentile * 100))
        elif self.mode == "mean_std":
            return float(np.mean(scores) + self.k_std * np.std(scores))
        return self.global_threshold

    def get_threshold(self, class_idx: int) -> float:
        """Get the threshold for a specific class.

        Args:
            class_idx: Integer class index.

        Returns:
            Threshold value. Falls back to global_threshold if class unseen.
        """
        return self._class_thresholds.get(int(class_idx), self.global_threshold)

    def is_above_threshold(self, score: float, class_idx: int) -> bool:
        """Check if a brittleness score exceeds the class threshold.

        Args:
            score: UI-SumRank brittleness score.
            class_idx: Predicted class index.

        Returns:
            True if the score exceeds the threshold (circuit should trip).
        """
        return score > self.get_threshold(class_idx)

    def set_threshold(self, class_idx: int, threshold: float) -> None:
        """Manually set a threshold for a specific class.

        Args:
            class_idx: Integer class index.
            threshold: Threshold value.
        """
        self._class_thresholds[int(class_idx)] = float(threshold)
        self._is_calibrated = True

    def set_global_threshold(self, threshold: float) -> None:
        """Set the global fallback threshold.

        Args:
            threshold: Global threshold value.
        """
        self.global_threshold = float(threshold)

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    def get_all_thresholds(self) -> Dict[int, float]:
        """Return all per-class thresholds."""
        return dict(self._class_thresholds)

    def summary(self) -> str:
        """Return a human-readable summary of thresholds."""
        if not self._is_calibrated:
            return "ThresholdManager: NOT calibrated (using global fallback)"
        lines = [f"ThresholdManager ({self.mode} mode):"]
        for cls, thresh in sorted(self._class_thresholds.items()):
            lines.append(f"  Class {cls:3d}: threshold={thresh:.4f}")
        return "\n".join(lines)
