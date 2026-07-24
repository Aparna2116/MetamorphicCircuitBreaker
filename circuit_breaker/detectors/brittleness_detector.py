"""
Brittleness Detector
=====================
Real-time brittleness scoring for circuit breaker decisions at inference time.
Uses a lightweight subset of MRs for fast inference-time scoring.
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from base_paper.metamorphic_relations.registry import MRRegistry
from base_paper.scoring.uncertainty import UncertaintyScorer, jsd


class BrittlenessDetector:
    """Lightweight real-time brittleness detector for circuit breaker use.

    Designed for low-latency inference: applies only a fast subset of MRs
    (geometric + noise) and uses uncertainty-only scoring (no Grad-CAM)
    to minimize overhead. For full UI-SumRank scoring, use UISumRankScorer.

    Args:
        model: PyTorch vision model.
        device: Torch device.
        fast_mrs: List of MR names to use for fast scoring. Defaults to
            MR1_Rotation, MR4_Brightness, MR5_GaussianNoise.
        aggregation: Score aggregation over MRs ('max' or 'mean').

    Example:
        >>> detector = BrittlenessDetector(model, 'cuda')
        >>> score = detector.score(image, preprocess)
        >>> pred = detector.get_prediction(image, preprocess)
    """

    DEFAULT_FAST_MRS = ["MR1_Rotation", "MR4_Brightness", "MR5_GaussianNoise"]

    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = "cpu",
        fast_mrs: Optional[List[str]] = None,
        aggregation: str = "max",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.aggregation = aggregation
        self.model.eval()
        self.model.to(self.device)

        # Load fast MR subset
        registry = MRRegistry(use_defaults=True)
        mr_names = fast_mrs or self.DEFAULT_FAST_MRS
        self.mrs = [registry.get(name) for name in mr_names]
        self.u_scorer = UncertaintyScorer(model, device)

    def score(
        self,
        image: Image.Image,
        preprocess_transform: callable,
    ) -> float:
        """Compute brittleness score for a single image.

        Args:
            image: Input PIL image.
            preprocess_transform: Preprocessing pipeline.

        Returns:
            Brittleness score in [0, 1]. Higher = more brittle.
        """
        return self.u_scorer.score_all(
            image, self.mrs, preprocess_transform, self.aggregation
        )

    @torch.no_grad()
    def get_prediction(
        self,
        image: Image.Image,
        preprocess_transform: callable,
    ) -> Dict[str, Any]:
        """Get model prediction for an image.

        Args:
            image: Input PIL image.
            preprocess_transform: Preprocessing pipeline.

        Returns:
            Dict with 'class' (int), 'confidence' (float), 'probabilities' (np.ndarray).
        """
        tensor = preprocess_transform(image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])
        return {
            "class": pred_class,
            "confidence": confidence,
            "probabilities": probs,
        }
