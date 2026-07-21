"""
QuoTe Baseline Prioritizer
============================
Oracle-free test case prioritization using Query-by-committee uncertainty
sampling on model output distributions.

Reference:
    QuoTe (Query-by-committee Testing) — uncertainty-based prioritization
    that estimates disagreement via entropy of prediction distributions.

Background:
    QuoTe scores each test input by the entropy of its softmax output.
    High entropy → high disagreement among "virtual committee" → uncertain.

    Entropy(x) = -sum(p_i * log(p_i))
"""

from typing import List, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm


class QuoTePrioritizer:
    """QuoTe test case prioritization baseline.

    Prioritizes test cases using prediction entropy as the uncertainty measure.
    Higher entropy = more uncertain prediction = higher priority.

    Args:
        model: PyTorch model.
        device: Torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.model.eval()
        self.model.to(self.device)

    @staticmethod
    def entropy(probabilities: np.ndarray, eps: float = 1e-10) -> float:
        """Compute Shannon entropy of a probability distribution.

        Args:
            probabilities: Softmax probabilities.
            eps: Small constant to avoid log(0).

        Returns:
            Entropy value in nats. Normalized to [0, 1] by dividing by log(K).
        """
        p = np.asarray(probabilities) + eps
        p = p / p.sum()
        k = len(p)
        raw_entropy = float(-np.sum(p * np.log(p)))
        max_entropy = float(np.log(k))
        return raw_entropy / max_entropy if max_entropy > 0 else 0.0

    @torch.no_grad()
    def score(
        self,
        image: Image.Image,
        preprocess_transform: callable,
    ) -> float:
        """Compute QuoTe entropy score for a single image."""
        tensor = preprocess_transform(image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return self.entropy(probs)

    @torch.no_grad()
    def score_batch(
        self,
        images: List[Image.Image],
        preprocess_transform: callable,
        verbose: bool = True,
    ) -> np.ndarray:
        """Compute QuoTe scores for a batch of images."""
        iterator = tqdm(images, desc="QuoTe scoring") if verbose else images
        return np.array([self.score(img, preprocess_transform) for img in iterator])

    def rank(
        self,
        images: List[Image.Image],
        preprocess_transform: callable,
        verbose: bool = True,
    ) -> List[int]:
        """Rank images by QuoTe entropy score (descending)."""
        scores = self.score_batch(images, preprocess_transform, verbose)
        return list(np.argsort(scores)[::-1])
