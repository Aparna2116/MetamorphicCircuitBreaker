"""
Core Uncertainty Module
========================
High-level interface for uncertainty-based brittleness scoring,
wrapping base_paper.scoring.uncertainty for use in the prioritization
pipeline and circuit breaker components.

Provides convenience functions and the CUIScorer (Class-adaptive
Uncertainty scorer) used by CUIMTPPrioritizer in core/prioritization.py.
"""

from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation
from base_paper.scoring.uncertainty import UncertaintyScorer, jsd


# ---------------------------------------------------------------------------
# Re-export the core JSD function for convenience
# ---------------------------------------------------------------------------
__all__ = [
    "jsd",
    "UncertaintyScorer",
    "compute_uncertainty_score",
    "CUIUncertaintyScorer",
    "score_image_uncertainty",
    "score_batch_uncertainty",
]


def compute_uncertainty_score(
    probs_orig: np.ndarray,
    probs_trans: np.ndarray,
) -> float:
    """Compute the combined uncertainty score used in CUI prioritization.

    Combines Shannon entropy change and KL-Divergence (matching
    CUIMTPPrioritizer.compute_uncertainty_score semantics).

    Args:
        probs_orig: Softmax probabilities for the original input (shape: [C]).
        probs_trans: Softmax probabilities for the transformed input (shape: [C]).

    Returns:
        Uncertainty score ≥ 0. Higher means more uncertain / brittle.
    """
    eps = 1e-9
    p = np.asarray(probs_orig, dtype=np.float64) + eps
    q = np.asarray(probs_trans, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()

    ent_orig = -np.sum(p * np.log(p))
    ent_trans = -np.sum(q * np.log(q))

    # KL(q || p) — divergence of transformed from original
    kl = np.sum(q * np.log(q / p))
    return float(abs(ent_trans - ent_orig) + kl)


def score_image_uncertainty(
    image: Image.Image,
    model: nn.Module,
    mrs: List[MetamorphicRelation],
    preprocess_transform,
    device: Union[str, torch.device] = "cpu",
    aggregation: str = "max",
) -> float:
    """Compute uncertainty-based brittleness score for a single image.

    Convenience wrapper around UncertaintyScorer.score_all().

    Args:
        image: Input PIL image.
        model: PyTorch model (eval mode).
        mrs: List of MetamorphicRelation instances to apply.
        preprocess_transform: Torchvision preprocessing pipeline.
        device: Torch device.
        aggregation: 'max', 'mean', or 'sum' over MR scores.

    Returns:
        Aggregated JSD uncertainty score in [0, 1].
    """
    scorer = UncertaintyScorer(model, device=device)
    return scorer.score_all(image, mrs, preprocess_transform, aggregation)


def score_batch_uncertainty(
    images: List[Image.Image],
    model: nn.Module,
    mrs: List[MetamorphicRelation],
    preprocess_transform,
    device: Union[str, torch.device] = "cpu",
    aggregation: str = "max",
    verbose: bool = True,
) -> np.ndarray:
    """Compute uncertainty scores for a batch of images.

    Args:
        images: List of PIL images.
        model: PyTorch model (eval mode).
        mrs: List of MetamorphicRelation instances.
        preprocess_transform: Torchvision preprocessing pipeline.
        device: Torch device.
        aggregation: Aggregation strategy across MRs.
        verbose: Show tqdm progress bar.

    Returns:
        numpy array of shape (N,) with uncertainty scores.
    """
    scorer = UncertaintyScorer(model, device=device)
    return scorer.score_batch(images, mrs, preprocess_transform, aggregation, verbose)


class CUIUncertaintyScorer:
    """Class-adaptive Uncertainty scorer for CUI-MTP prioritization.

    Wraps UncertaintyScorer and adds per-class normalization, matching
    the scoring semantics described in the base paper's CUI-MTP algorithm.

    Args:
        model: PyTorch vision model.
        device: Torch device.
        mrs: List of MRs to apply. Defaults to all 8 base-paper MRs.

    Example:
        >>> scorer = CUIUncertaintyScorer(model, device='cpu')
        >>> scores = scorer.score_batch(images, preprocess)
    """

    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = "cpu",
        mrs: Optional[List[MetamorphicRelation]] = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self._scorer = UncertaintyScorer(model, device=device)

        if mrs is None:
            from core.transformations import get_all_mrs
            self.mrs = get_all_mrs()
        else:
            self.mrs = mrs

    def score(
        self,
        image: Image.Image,
        preprocess_transform,
        aggregation: str = "max",
    ) -> float:
        """Score a single image.

        Args:
            image: PIL image.
            preprocess_transform: Preprocessing pipeline.
            aggregation: MR score aggregation strategy.

        Returns:
            Uncertainty score in [0, 1].
        """
        return self._scorer.score_all(image, self.mrs, preprocess_transform, aggregation)

    def score_batch(
        self,
        images: List[Image.Image],
        preprocess_transform,
        aggregation: str = "max",
        verbose: bool = True,
    ) -> np.ndarray:
        """Score a batch of images.

        Args:
            images: List of PIL images.
            preprocess_transform: Preprocessing pipeline.
            aggregation: MR score aggregation strategy.
            verbose: Show progress bar.

        Returns:
            numpy array of shape (N,) with uncertainty scores.
        """
        return self._scorer.score_batch(
            images, self.mrs, preprocess_transform, aggregation, verbose
        )

    def class_adaptive_normalize(
        self,
        scores: np.ndarray,
        predicted_classes: List[int],
    ) -> np.ndarray:
        """Apply class-adaptive mean normalization.

        Divides each score by the mean score of its predicted class.
        This prevents classes with inherently higher uncertainty from
        dominating the prioritization ordering.

        Args:
            scores: Raw uncertainty scores of shape (N,).
            predicted_classes: Predicted class indices of shape (N,).

        Returns:
            Class-normalized scores of shape (N,).
        """
        scores = np.asarray(scores, dtype=np.float64)
        normalized = scores.copy()

        class_groups: dict = {}
        for idx, cls in enumerate(predicted_classes):
            class_groups.setdefault(cls, []).append(scores[idx])

        class_means = {
            c: float(np.mean(vals)) if vals else 1.0
            for c, vals in class_groups.items()
        }

        for idx, cls in enumerate(predicted_classes):
            normalized[idx] = scores[idx] / (class_means[cls] + 1e-6)

        return normalized
