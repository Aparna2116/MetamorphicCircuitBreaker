"""
Oracle-Free Prioritization Baselines
=======================================
Implements all 6 oracle-free baselines compared in the paper:
  1. DeepGini   — Gini impurity of softmax output
  2. EX2        — Monte Carlo tree search-based prioritization (simplified)
  3. QUOTE      — Quality-oriented testing via entropy coverage
  4. DistXplore — Distribution-guided feature-space diversity
  5. SeedPrior  — Seed selection via confidence gap
  6. Random     — Random ordering baseline

All baselines expose the same interface:
    scored = baseline.prioritize(test_images, preprocess)

Reference implementations follow descriptions from:
  - DeepGini: Shen et al. (2019)
  - EX2: Ye et al. (2022)
  - QUOTE: Chen et al. (2023)
  - DistXplore: Wang et al. (2023)
  - SeedPrior: Zhi et al. (2023)
  - Paper Section 3 (Experiments)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaselinePrioritizer(ABC):
    """Abstract base class for all prioritization baselines."""

    name: str = "Baseline"

    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        self.model = model
        self.model.eval()
        self.device = torch.device(device)

    @abstractmethod
    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Return test cases ranked by estimated fault likelihood."""
        ...

    def _get_probs(
        self, images: List[Image.Image], preprocess_transform
    ) -> np.ndarray:
        """Forward pass: return softmax probabilities for all images."""
        all_probs = []
        with torch.no_grad():
            for img in images:
                t = preprocess_transform(img).unsqueeze(0).to(self.device)
                logits = self.model(t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                all_probs.append(probs)
        return np.array(all_probs)  # shape (N, num_classes)

    def _get_features(
        self, images: List[Image.Image], preprocess_transform
    ) -> np.ndarray:
        """Extract penultimate-layer feature vectors for all images."""
        features = []
        hooks = []

        # Hook the second-to-last layer
        feature_buffer = []

        def hook_fn(module, input, output):
            if isinstance(output, torch.Tensor):
                feature_buffer.append(output.detach().cpu().view(1, -1))

        # Try to find the last linear-like layer's input
        layers = list(self.model.named_modules())
        for name, layer in reversed(layers):
            if isinstance(layer, nn.Linear):
                h = layer.register_forward_hook(
                    lambda m, i, o: feature_buffer.append(i[0].detach().cpu().view(1, -1))
                )
                hooks.append(h)
                break

        with torch.no_grad():
            for img in images:
                feature_buffer.clear()
                t = preprocess_transform(img).unsqueeze(0).to(self.device)
                self.model(t)
                if feature_buffer:
                    features.append(feature_buffer[0].numpy())
                else:
                    features.append(np.zeros((1, 1)))

        for h in hooks:
            h.remove()

        return np.vstack(features)  # shape (N, feat_dim)

    @staticmethod
    def _rank_descending(scores: np.ndarray) -> List[Dict[str, Any]]:
        order = np.argsort(-scores)
        return [
            {"test_id": int(i), "score": float(scores[i]), "rank": int(r)}
            for r, i in enumerate(order)
        ]


# ---------------------------------------------------------------------------
# 1. DeepGini
# ---------------------------------------------------------------------------

class DeepGini(BaselinePrioritizer):
    """DeepGini prioritizer — ranks by Gini impurity of softmax output.

    Paper reference: Shen et al. (2019)
    "DeepGini: Prioritizing massive tests to reduce labeling cost."

    Score formula: 1 - Σ p_i²
    Higher score = more impure = less confident = higher fault likelihood.
    """

    name = "DeepGini"

    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        probs = self._get_probs(test_images, preprocess_transform)
        scores = 1.0 - np.sum(probs ** 2, axis=1)  # Gini impurity
        results = self._rank_descending(scores)
        if ground_truth_labels is not None:
            preds = np.argmax(probs, axis=1)
            for item in results:
                item["is_fault"] = bool(preds[item["test_id"]] != ground_truth_labels[item["test_id"]])
        return results


# ---------------------------------------------------------------------------
# 2. EX2 (simplified MCTS-inspired)
# ---------------------------------------------------------------------------

class EX2(BaselinePrioritizer):
    """EX2 prioritizer — exploration/exploitation via prediction uncertainty.

    Paper reference: Ye et al. (2022)
    "Ex2: Monte carlo tree search-based test inputs prioritization for
     fuzzing deep neural networks."

    This is a simplified implementation of the core scoring idea:
    combines max-probability gap (exploitation) with entropy (exploration).
    """

    name = "EX2"

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        explore_weight: float = 0.5,
    ) -> None:
        super().__init__(model, device)
        self.explore_weight = explore_weight

    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        probs = self._get_probs(test_images, preprocess_transform)

        # Exploitation: low max probability = high fault risk
        max_probs = probs.max(axis=1)
        exploit_score = 1.0 - max_probs

        # Exploration: high entropy = more uncertain
        eps = 1e-9
        entropy = -np.sum(probs * np.log(probs + eps), axis=1)
        explore_score = entropy / (np.log(probs.shape[1]) + eps)  # normalized

        scores = (1.0 - self.explore_weight) * exploit_score + self.explore_weight * explore_score
        results = self._rank_descending(scores)
        if ground_truth_labels is not None:
            preds = np.argmax(probs, axis=1)
            for item in results:
                item["is_fault"] = bool(preds[item["test_id"]] != ground_truth_labels[item["test_id"]])
        return results


# ---------------------------------------------------------------------------
# 3. QUOTE
# ---------------------------------------------------------------------------

class QUOTE(BaselinePrioritizer):
    """QUOTE prioritizer — quality-oriented testing via entropy + coverage.

    Paper reference: Chen et al. (2023)
    "QUOTE: Quality-oriented testing for deep learning systems."

    Combines predictive entropy with a coverage diversity bonus:
    tests that are "far" from previously covered regions score higher.
    """

    name = "QUOTE"

    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        probs = self._get_probs(test_images, preprocess_transform)

        eps = 1e-9
        # Entropy score
        entropy = -np.sum(probs * np.log(probs + eps), axis=1)
        entropy_norm = entropy / (np.log(probs.shape[1]) + eps)

        # Coverage diversity: distance from the centroid in probability space
        centroid = probs.mean(axis=0)
        diversity = np.linalg.norm(probs - centroid, axis=1)
        diversity_norm = diversity / (diversity.max() + eps)

        scores = 0.5 * entropy_norm + 0.5 * diversity_norm
        results = self._rank_descending(scores)
        if ground_truth_labels is not None:
            preds = np.argmax(probs, axis=1)
            for item in results:
                item["is_fault"] = bool(preds[item["test_id"]] != ground_truth_labels[item["test_id"]])
        return results


# ---------------------------------------------------------------------------
# 4. DistXplore
# ---------------------------------------------------------------------------

class DistXplore(BaselinePrioritizer):
    """DistXplore prioritizer — distribution-guided feature-space diversity.

    Paper reference: Wang et al. (2023)
    "DistXplore: Distribution-guided testing for evaluating and enhancing
     deep learning systems."

    Ranks tests by their feature-space distance from the training distribution
    centroid (estimated from calibration data if provided).
    """

    name = "DistXplore"

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        calibration_images: Optional[List[Image.Image]] = None,
        preprocess_transform=None,
    ) -> None:
        super().__init__(model, device)
        self._centroid: Optional[np.ndarray] = None

        if calibration_images is not None and preprocess_transform is not None:
            cal_feats = self._get_features(calibration_images, preprocess_transform)
            self._centroid = cal_feats.mean(axis=0)

    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        feats = self._get_features(test_images, preprocess_transform)
        probs = self._get_probs(test_images, preprocess_transform)

        centroid = self._centroid if self._centroid is not None else feats.mean(axis=0)
        # Distance from distribution centroid
        dist_scores = np.linalg.norm(feats - centroid, axis=1)
        dist_norm = dist_scores / (dist_scores.max() + 1e-9)

        results = self._rank_descending(dist_norm)
        if ground_truth_labels is not None:
            preds = np.argmax(probs, axis=1)
            for item in results:
                item["is_fault"] = bool(preds[item["test_id"]] != ground_truth_labels[item["test_id"]])
        return results


# ---------------------------------------------------------------------------
# 5. SeedPrior
# ---------------------------------------------------------------------------

class SeedPrior(BaselinePrioritizer):
    """SeedPrior prioritizer — seed selection via confidence gap.

    Paper reference: Zhi et al. (2023)
    "Seed selection for testing deep neural networks."

    Ranks by the gap between the top-2 softmax probabilities.
    A small gap indicates ambiguity between the top two classes → higher risk.
    """

    name = "SeedPrior"

    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        probs = self._get_probs(test_images, preprocess_transform)

        # Sort probs descending for each image
        sorted_probs = np.sort(probs, axis=1)[:, ::-1]
        # Confidence gap: p1 - p2 (small gap = high ambiguity = high risk)
        confidence_gap = sorted_probs[:, 0] - sorted_probs[:, 1]
        scores = 1.0 - confidence_gap  # Invert so high score = high risk

        results = self._rank_descending(scores)
        if ground_truth_labels is not None:
            preds = np.argmax(probs, axis=1)
            for item in results:
                item["is_fault"] = bool(preds[item["test_id"]] != ground_truth_labels[item["test_id"]])
        return results


# ---------------------------------------------------------------------------
# 6. Random
# ---------------------------------------------------------------------------

class RandomPrioritizer(BaselinePrioritizer):
    """Random baseline — assigns random ordering."""

    name = "Random"

    def __init__(self, model: nn.Module, device: str = "cpu", seed: int = 42) -> None:
        super().__init__(model, device)
        self._rng = np.random.default_rng(seed)

    def prioritize(
        self,
        test_images: List[Image.Image],
        preprocess_transform,
        ground_truth_labels: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        n = len(test_images)
        probs = self._get_probs(test_images, preprocess_transform)
        scores = self._rng.random(n)
        results = self._rank_descending(scores)
        if ground_truth_labels is not None:
            preds = np.argmax(probs, axis=1)
            for item in results:
                item["is_fault"] = bool(preds[item["test_id"]] != ground_truth_labels[item["test_id"]])
        return results


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

BASELINES: Dict[str, type] = {
    "deepgini": DeepGini,
    "ex2": EX2,
    "quote": QUOTE,
    "distxplore": DistXplore,
    "seedprior": SeedPrior,
    "random": RandomPrioritizer,
}


def get_baseline(name: str, model: nn.Module, device: str = "cpu", **kwargs) -> BaselinePrioritizer:
    """Factory function to create a baseline by name.

    Args:
        name: Baseline name — 'deepgini', 'ex2', 'quote', 'distxplore', 'seedprior', 'random'.
        model: PyTorch model.
        device: Device string.
        **kwargs: Additional constructor arguments.

    Returns:
        Instantiated baseline prioritizer.
    """
    key = name.lower()
    if key not in BASELINES:
        raise ValueError(f"Unknown baseline '{name}'. Available: {list(BASELINES.keys())}")
    return BASELINES[key](model=model, device=device, **kwargs)


def get_all_baselines(model: nn.Module, device: str = "cpu") -> List[BaselinePrioritizer]:
    """Instantiate all 6 standard baselines."""
    return [cls(model=model, device=device) for cls in BASELINES.values()]
