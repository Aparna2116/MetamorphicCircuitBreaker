"""
Core Interpretability Module
==============================
High-level interface for Grad-CAM based interpretability drift scoring,
wrapping base_paper.scoring.interpretability for use in the prioritization
pipeline (CUIMTPPrioritizer).

Provides a unified API for computing saliency-map drift scores
(cosine dissimilarity of Grad-CAM maps) and class-adaptive normalization.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from base_paper.scoring.interpretability import (
    GradCAMExtractor,
    InterpretabilityScorer,
    cosine_dissimilarity,
)
from base_paper.metamorphic_relations.base_mr import MetamorphicRelation


__all__ = [
    "cosine_dissimilarity",
    "GradCAMExtractor",
    "InterpretabilityScorer",
    "compute_interpretability_drift",
    "CUIInterpretabilityScorer",
    "score_image_interpretability",
    "score_batch_interpretability",
]


def compute_interpretability_drift(
    cam_orig: np.ndarray,
    cam_trans: np.ndarray,
) -> float:
    """Compute cosine dissimilarity between two Grad-CAM maps.

    Matches CUIMTPPrioritizer.compute_interpretability_drift semantics.

    Args:
        cam_orig: Grad-CAM heatmap for original input (any shape).
        cam_trans: Grad-CAM heatmap for transformed input (same shape as cam_orig).

    Returns:
        Cosine dissimilarity in [0, 1]. 0 = identical maps, 1 = orthogonal.
    """
    return cosine_dissimilarity(cam_orig, cam_trans)


def score_image_interpretability(
    image: Image.Image,
    model: nn.Module,
    target_layer: nn.Module,
    mrs: List[MetamorphicRelation],
    preprocess_transform,
    device: Union[str, torch.device] = "cpu",
    aggregation: str = "max",
) -> float:
    """Compute interpretability drift score for a single image.

    Args:
        image: Input PIL image.
        model: PyTorch model (eval mode).
        target_layer: Convolutional layer for Grad-CAM extraction.
        mrs: List of MetamorphicRelation instances.
        preprocess_transform: Torchvision preprocessing pipeline.
        device: Torch device.
        aggregation: 'max', 'mean', or 'sum' over MR scores.

    Returns:
        Aggregated Grad-CAM drift score in [0, 1].
    """
    scorer = InterpretabilityScorer(model, target_layer, device=device)
    return scorer.score_all(image, mrs, preprocess_transform, aggregation)


def score_batch_interpretability(
    images: List[Image.Image],
    model: nn.Module,
    target_layer: nn.Module,
    mrs: List[MetamorphicRelation],
    preprocess_transform,
    device: Union[str, torch.device] = "cpu",
    aggregation: str = "max",
    verbose: bool = True,
) -> np.ndarray:
    """Compute interpretability drift scores for a batch of images.

    Args:
        images: List of PIL images.
        model: PyTorch model (eval mode).
        target_layer: Convolutional layer for Grad-CAM.
        mrs: List of MetamorphicRelation instances.
        preprocess_transform: Torchvision preprocessing pipeline.
        device: Torch device.
        aggregation: Aggregation strategy across MRs.
        verbose: Show progress bar.

    Returns:
        numpy array of shape (N,) with interpretability scores.
    """
    scorer = InterpretabilityScorer(model, target_layer, device=device)
    return scorer.score_batch(images, mrs, preprocess_transform, aggregation, verbose)


class CUIInterpretabilityScorer:
    """Class-adaptive Grad-CAM interpretability scorer for CUI-MTP prioritization.

    Wraps InterpretabilityScorer and adds class-adaptive normalization,
    matching the scoring semantics of the base paper's CUI-MTP algorithm.

    Args:
        model: PyTorch vision model.
        target_layer: Target convolutional layer for Grad-CAM.
        device: Torch device.
        mrs: List of MRs to apply. Defaults to all 8 base-paper MRs.

    Example:
        >>> scorer = CUIInterpretabilityScorer(model, model.layer4[-1])
        >>> scores = scorer.score_batch(images, preprocess)
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: Union[str, torch.device] = "cpu",
        mrs: Optional[List[MetamorphicRelation]] = None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer
        self.device = torch.device(device)
        self._scorer = InterpretabilityScorer(model, target_layer, device=device)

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
            Grad-CAM drift score in [0, 1].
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
            numpy array of shape (N,) with drift scores.
        """
        return self._scorer.score_batch(
            images, self.mrs, preprocess_transform, aggregation, verbose
        )

    def get_saliency_map(
        self,
        tensor_input: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate a Grad-CAM saliency map for a tensor input.

        Convenience method exposing the underlying GradCAMExtractor.
        Matches the interface expected by CUIMTPPrioritizer.

        Args:
            tensor_input: Input tensor of shape (1, C, H, W).
            class_idx: Target class. If None, uses argmax of model output.

        Returns:
            Grad-CAM heatmap as numpy array, values in [0, 1].
        """
        return self._scorer.extractor.generate(tensor_input, class_idx=class_idx)

    def class_adaptive_normalize(
        self,
        scores: np.ndarray,
        predicted_classes: List[int],
    ) -> np.ndarray:
        """Apply class-adaptive mean normalization to drift scores.

        Args:
            scores: Raw drift scores of shape (N,).
            predicted_classes: Predicted class indices of shape (N,).

        Returns:
            Class-normalized drift scores of shape (N,).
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
