"""
DeepGini Baseline Prioritizer
==============================
Oracle-free test case prioritization based on Gini impurity of softmax outputs.

Reference:
    Feng et al., "DeepGini: Prioritizing Massive Tests to Enhance the Robustness
    of Deep Neural Networks", ISSTA 2020.

Background:
    DeepGini scores a test input x by computing the Gini impurity of the model's
    softmax output. High impurity (low maximum probability) → uncertain prediction
    → higher priority.

    Gini(x) = 1 - sum(p_i^2)

    Range: [0, 1 - 1/K] where K is number of classes.
    Maximum impurity occurs when all classes are equally likely.
"""

from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm


class DeepGiniPrioritizer:
    """DeepGini test case prioritization baseline.

    Prioritizes test cases by Gini impurity of softmax output distributions.
    Higher Gini score = more uncertain prediction = higher priority.

    Args:
        model: PyTorch model (should output raw logits).
        device: Torch device for inference.

    Example:
        >>> prioritizer = DeepGiniPrioritizer(model, 'cpu')
        >>> scores = prioritizer.score_batch(images, preprocess)
        >>> ranked_indices = prioritizer.rank(images, preprocess)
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
    def gini_impurity(probabilities: np.ndarray) -> float:
        """Compute Gini impurity of a probability distribution.

        Args:
            probabilities: Softmax probabilities (must sum to ~1).

        Returns:
            Gini impurity value in [0, 1-1/K].
        """
        return float(1.0 - np.sum(probabilities ** 2))

    @torch.no_grad()
    def score(
        self,
        image: Image.Image,
        preprocess_transform: callable,
    ) -> float:
        """Compute DeepGini score for a single image.

        Args:
            image: PIL image.
            preprocess_transform: Preprocessing transform.

        Returns:
            Gini impurity score.
        """
        tensor = preprocess_transform(image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return self.gini_impurity(probs)

    @torch.no_grad()
    def score_batch(
        self,
        images: List[Image.Image],
        preprocess_transform: callable,
        verbose: bool = True,
    ) -> np.ndarray:
        """Compute DeepGini scores for a batch of images.

        Args:
            images: List of PIL images.
            preprocess_transform: Preprocessing transform.
            verbose: Show progress bar.

        Returns:
            numpy array of shape (N,) with Gini scores.
        """
        iterator = tqdm(images, desc="DeepGini scoring") if verbose else images
        return np.array([self.score(img, preprocess_transform) for img in iterator])

    def rank(
        self,
        images: List[Image.Image],
        preprocess_transform: callable,
        verbose: bool = True,
    ) -> List[int]:
        """Rank images by DeepGini score (descending, highest priority first).

        Args:
            images: List of PIL images.
            preprocess_transform: Preprocessing transform.
            verbose: Show progress bar.

        Returns:
            List of original image indices sorted by priority (highest first).
        """
        scores = self.score_batch(images, preprocess_transform, verbose)
        return list(np.argsort(scores)[::-1])
