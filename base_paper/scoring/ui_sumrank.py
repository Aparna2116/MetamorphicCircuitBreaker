"""
UI-SumRank Combined Scorer
===========================
Combines Uncertainty (U) and Interpretability (I) scores via rank aggregation
to produce the final UI-SumRank prioritization score.

Background:
    UI-SumRank treats prioritization as a class-conditioned optimization problem.
    Instead of using raw scores directly, it:
        1. Ranks test cases by U score → rank_U
        2. Ranks test cases by I score → rank_I
        3. Combined rank = rank_U + rank_I (sum-of-ranks aggregation)
        4. Higher combined rank → higher priority (more likely to expose faults)

    Class-adaptive enhancement:
        Per-class statistics are used to normalize scores. This accounts for
        the fact that some classes are inherently more uncertain (e.g., visually
        similar classes) and prevents the global heuristic from biasing results.

Reference:
    Base paper Section 3.4: "UI-SumRank: Combined Uncertainty-Interpretability Ranking"
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation
from base_paper.scoring.interpretability import InterpretabilityScorer
from base_paper.scoring.uncertainty import UncertaintyScorer


@dataclass
class ScoredTestCase:
    """Container for a scored test case with all intermediate values.

    Attributes:
        index: Original index of the test case in the dataset.
        uncertainty_score: Raw JSD uncertainty score.
        interpretability_score: Raw Grad-CAM drift score.
        uncertainty_rank: Rank by uncertainty (1 = most uncertain).
        interpretability_rank: Rank by interpretability (1 = most drifted).
        combined_rank_score: Sum of ranks (used for final ordering).
        predicted_class: Model's predicted class index.
        is_fault: Ground truth fault label (None if oracle-free).
    """

    index: int
    uncertainty_score: float = 0.0
    interpretability_score: float = 0.0
    uncertainty_rank: int = 0
    interpretability_rank: int = 0
    combined_rank_score: float = 0.0
    predicted_class: int = -1
    is_fault: Optional[bool] = None

    @property
    def ui_score(self) -> float:
        """Convenience: average of U and I scores."""
        return 0.5 * (self.uncertainty_score + self.interpretability_score)


class UISumRankScorer:
    """UI-SumRank: Combined Uncertainty-Interpretability scorer for test prioritization.

    This is the main scoring class from the base paper. It:
        1. Computes U scores (JSD uncertainty) for all test inputs
        2. Computes I scores (Grad-CAM drift) for all test inputs
        3. Converts to ranks and aggregates via sum-of-ranks
        4. Optionally applies class-adaptive normalization

    Args:
        uncertainty_scorer: Initialized UncertaintyScorer instance.
        interpretability_scorer: Initialized InterpretabilityScorer instance.
        class_adaptive: Whether to apply class-adaptive score normalization.

    Example:
        >>> u_scorer = UncertaintyScorer(model)
        >>> i_scorer = InterpretabilityScorer(model, model.layer4[-1])
        >>> ui_scorer = UISumRankScorer(u_scorer, i_scorer, class_adaptive=True)
        >>> results = ui_scorer.score_and_rank(images, mrs, predicted_classes)
    """

    def __init__(
        self,
        uncertainty_scorer: UncertaintyScorer,
        interpretability_scorer: InterpretabilityScorer,
        class_adaptive: bool = True,
    ) -> None:
        self.uncertainty_scorer = uncertainty_scorer
        self.interpretability_scorer = interpretability_scorer
        self.class_adaptive = class_adaptive

        # Per-class statistics (populated after first call if class_adaptive=True)
        self._class_u_stats: Dict[int, Tuple[float, float]] = {}  # {class: (mean, std)}
        self._class_i_stats: Dict[int, Tuple[float, float]] = {}

    def score_and_rank(
        self,
        images: List[Image.Image],
        mrs: List[MetamorphicRelation],
        predicted_classes: Optional[List[int]] = None,
        preprocess_transform: callable = None,
        ground_truth_labels: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> List[ScoredTestCase]:
        """Score and rank all test cases using UI-SumRank.

        Args:
            images: List of PIL test images.
            mrs: List of MetamorphicRelation instances to apply.
            predicted_classes: Pre-computed predictions (avoids redundant inference).
                If None, they will be computed from the model.
            preprocess_transform: Torchvision preprocessing transform.
            ground_truth_labels: Optional ground truth for evaluation purposes.
                Not used for scoring (oracle-free), only for evaluation.
            verbose: Show progress bars.

        Returns:
            List of ScoredTestCase objects sorted by combined_rank_score (descending).
            Highest priority (most likely to be faulty) is first.
        """
        n = len(images)

        # Step 1: Compute U scores
        u_scores = self.uncertainty_scorer.score_batch(
            images, mrs, preprocess_transform, verbose=verbose
        )

        # Step 2: Compute I scores
        i_scores = self.interpretability_scorer.score_batch(
            images, mrs, preprocess_transform, verbose=verbose
        )

        # Step 3: Get predictions if not provided
        if predicted_classes is None:
            predicted_classes = self._predict_classes(images, preprocess_transform)

        # Step 4: Class-adaptive normalization
        if self.class_adaptive:
            u_scores = self._class_normalize(u_scores, predicted_classes, "u")
            i_scores = self._class_normalize(i_scores, predicted_classes, "i")

        # Step 5: Rank each metric (higher score → lower rank value → higher priority)
        u_ranks = _score_to_ranks(u_scores)  # descending: highest score gets rank N
        i_ranks = _score_to_ranks(i_scores)

        # Step 6: Sum-of-ranks aggregation
        combined_ranks = u_ranks + i_ranks

        # Step 7: Build ScoredTestCase objects
        test_cases = []
        for idx in range(n):
            tc = ScoredTestCase(
                index=idx,
                uncertainty_score=float(u_scores[idx]),
                interpretability_score=float(i_scores[idx]),
                uncertainty_rank=int(u_ranks[idx]),
                interpretability_rank=int(i_ranks[idx]),
                combined_rank_score=float(combined_ranks[idx]),
                predicted_class=int(predicted_classes[idx]),
                is_fault=(
                    None
                    if ground_truth_labels is None
                    else (ground_truth_labels[idx] != predicted_classes[idx])
                ),
            )
            test_cases.append(tc)

        # Sort by combined rank score (descending: highest priority first)
        test_cases.sort(key=lambda tc: tc.combined_rank_score, reverse=True)
        return test_cases

    def _predict_classes(
        self,
        images: List[Image.Image],
        preprocess_transform: callable,
    ) -> List[int]:
        """Run inference to get predicted classes."""
        from base_paper.scoring.uncertainty import _default_transform
        from tqdm import tqdm

        if preprocess_transform is None:
            preprocess_transform = _default_transform()

        device = self.uncertainty_scorer.device
        preds = []
        with torch.no_grad():
            for img in tqdm(images, desc="Predicting classes"):
                tensor = preprocess_transform(img).unsqueeze(0).to(device)
                output = self.uncertainty_scorer.model(tensor)
                preds.append(int(output.argmax(dim=1).item()))
        return preds

    def _class_normalize(
        self,
        scores: np.ndarray,
        predicted_classes: List[int],
        score_type: str,
    ) -> np.ndarray:
        """Apply class-adaptive Z-score normalization.

        For each class, compute mean and std of scores within that class,
        then normalize so that scores are comparable across classes.

        Args:
            scores: Raw scores array of shape (N,).
            predicted_classes: Predicted class indices of shape (N,).
            score_type: 'u' or 'i' (for caching stats separately).

        Returns:
            Class-normalized scores array of shape (N,).
        """
        classes = np.unique(predicted_classes)
        normalized = scores.copy()

        stats_dict = self._class_u_stats if score_type == "u" else self._class_i_stats

        for cls in classes:
            mask = np.array(predicted_classes) == cls
            cls_scores = scores[mask]
            if len(cls_scores) < 2:
                continue  # Skip single-sample classes
            mean = cls_scores.mean()
            std = cls_scores.std()
            stats_dict[int(cls)] = (float(mean), float(std))
            if std > 1e-8:
                normalized[mask] = (cls_scores - mean) / std
            else:
                normalized[mask] = 0.0  # All same → neutral

        return normalized

    def get_class_statistics(self) -> Dict[str, Dict[int, Tuple[float, float]]]:
        """Return per-class score statistics from the last scoring run.

        Returns:
            Dict with keys 'u' and 'i', each containing class → (mean, std).
        """
        return {
            "u": dict(self._class_u_stats),
            "i": dict(self._class_i_stats),
        }


def _score_to_ranks(scores: np.ndarray) -> np.ndarray:
    """Convert scores to dense ranks (higher score = higher rank value).

    Args:
        scores: Array of scores.

    Returns:
        Array of ranks (1-indexed, higher rank for higher score).
    """
    from scipy.stats import rankdata

    return rankdata(scores, method="average").astype(np.float64)
