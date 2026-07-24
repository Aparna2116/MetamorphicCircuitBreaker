"""
CUI-MTP Prioritizer
=====================
Class-Adaptive Uncertainty-Interpretability Metamorphic Test Case
Prioritization (CUI-MTP) — the core algorithm from the base paper.

Ranks an unlabelled test suite in descending order of fault likelihood
by combining uncertainty (JSD) and interpretability (Grad-CAM drift)
scores with class-adaptive normalization.
"""

import torch
import torch.nn.functional as F
import numpy as np


class CUIMTPPrioritizer:
    """Class-Adaptive Uncertainty-Interpretability Metamorphic Test Case Prioritization.

    Implements the CUI-MTP algorithm from the base paper.  Scores each test
    input by combining:
        - Uncertainty score U: Shannon entropy change + KL divergence after
          applying a metamorphic transformation.
        - Interpretability score I: Cosine dissimilarity between original and
          transformed Grad-CAM saliency maps.

    The combined CUI score is class-adaptively normalized so that inherently
    harder classes do not dominate the ranking.

    Args:
        model: PyTorch vision model (must be in eval mode).
        cam_extractor: An object with a ``get_saliency_map(tensor, class_idx)``
            method (e.g. CUIInterpretabilityScorer or GradCAMExtractor).
            If None, interpretability scoring is skipped (uncertainty-only mode).
        alpha: Weight for the uncertainty component vs. interpretability.
            cui_score = alpha * U + (1 - alpha) * I.
            Must be in [0.0, 1.0].

    Example:
        >>> from core.interpretability import CUIInterpretabilityScorer
        >>> cam = CUIInterpretabilityScorer(model, model.layer4[-1])
        >>> p = CUIMTPPrioritizer(model, cam_extractor=cam, alpha=0.5)
        >>> ranked = p.prioritize_test_suite(test_tensors, transform_fn)
    """

    def __init__(self, model, cam_extractor=None, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                f"alpha must be in [0.0, 1.0], got {alpha}. "
                "Use 0.0 for interpretability-only, 1.0 for uncertainty-only."
            )
        self.model = model
        self.cam_extractor = cam_extractor
        self.alpha = alpha

    def compute_uncertainty_score(
        self, probs_orig: torch.Tensor, probs_trans: torch.Tensor
    ) -> float:
        """Compute combined uncertainty score (entropy change + KL divergence).

        Args:
            probs_orig: Softmax probabilities for original input (shape: [C]).
            probs_trans: Softmax probabilities for transformed input (shape: [C]).

        Returns:
            Uncertainty score >= 0. Higher means more uncertain.
        """
        eps = 1e-9
        ent_orig = -torch.sum(probs_orig * torch.log(probs_orig + eps)).item()
        ent_trans = -torch.sum(probs_trans * torch.log(probs_trans + eps)).item()
        kl = F.kl_div(
            (probs_trans + eps).log(), probs_orig + eps, reduction="batchmean"
        ).item()
        return abs(ent_trans - ent_orig) + kl

    def compute_interpretability_drift(
        self, cam_orig: torch.Tensor, cam_trans: torch.Tensor
    ) -> float:
        """Compute cosine distance between normalized saliency maps.

        Args:
            cam_orig: Grad-CAM heatmap for original input (any shape).
            cam_trans: Grad-CAM heatmap for transformed input (same shape).

        Returns:
            Cosine dissimilarity in [0, 1].
        """
        flat_orig = cam_orig.view(-1)
        flat_trans = cam_trans.view(-1)
        cosine_sim = F.cosine_similarity(
            flat_orig.unsqueeze(0), flat_trans.unsqueeze(0)
        )
        return (1.0 - cosine_sim).item()

    def prioritize_test_suite(self, test_dataset: list, transform_func) -> list:
        """Rank an unlabelled test suite in descending order of fault likelihood.

        Args:
            test_dataset: List of input tensors (each shape: [1, C, H, W]).
            transform_func: Callable that takes a tensor and returns a
                transformed tensor (represents a metamorphic transformation).

        Returns:
            List of dicts sorted by adaptive_priority_score (descending).
            Each dict contains:
                - test_id (int)
                - predicted_class (int)
                - uncertainty_score (float)
                - interpretability_score (float)
                - cui_score (float)
                - adaptive_priority_score (float)
        """
        self.model.eval()
        scored_suite = []

        for idx, img_tensor in enumerate(test_dataset):
            # 1. Base prediction
            with torch.no_grad():
                logits_orig = self.model(img_tensor)
                probs_orig = torch.softmax(logits_orig, dim=1)[0]
                pred_class = torch.argmax(probs_orig).item()

            # 2. Apply metamorphic transformation
            trans_tensor = transform_func(img_tensor)

            # 3. Transformed prediction
            with torch.no_grad():
                logits_trans = self.model(trans_tensor)
                probs_trans = torch.softmax(logits_trans, dim=1)[0]

            # 4. Uncertainty score
            u_score = self.compute_uncertainty_score(probs_orig, probs_trans)

            # 5. Interpretability score (skip if no cam_extractor)
            i_score = 0.0
            if self.cam_extractor is not None:
                try:
                    cam_orig = self.cam_extractor.get_saliency_map(
                        img_tensor, pred_class
                    )
                    cam_trans = self.cam_extractor.get_saliency_map(
                        trans_tensor, pred_class
                    )
                    # Support both numpy arrays and tensors
                    if isinstance(cam_orig, np.ndarray):
                        cam_orig_t = torch.from_numpy(cam_orig).float()
                        cam_trans_t = torch.from_numpy(cam_trans).float()
                    else:
                        cam_orig_t = cam_orig.float()
                        cam_trans_t = cam_trans.float()
                    i_score = self.compute_interpretability_drift(
                        cam_orig_t, cam_trans_t
                    )
                except Exception:
                    i_score = 0.0  # Gracefully skip if Grad-CAM fails

            # 6. Combined CUI score
            cui_score = (self.alpha * u_score) + ((1.0 - self.alpha) * i_score)
            scored_suite.append(
                {
                    "test_id": idx,
                    "predicted_class": int(pred_class),
                    "uncertainty_score": u_score,
                    "interpretability_score": i_score,
                    "cui_score": cui_score,
                }
            )

        # 7. Class-adaptive normalization
        class_groups: dict = {}
        for item in scored_suite:
            c = item["predicted_class"]
            class_groups.setdefault(c, []).append(item["cui_score"])

        class_means = {
            c: np.mean(scores) if scores else 1.0
            for c, scores in class_groups.items()
        }

        for item in scored_suite:
            c = item["predicted_class"]
            item["adaptive_priority_score"] = item["cui_score"] / (
                class_means[c] + 1e-6
            )

        # 8. Sort descending — highest priority first
        scored_suite.sort(
            key=lambda x: x["adaptive_priority_score"], reverse=True
        )
        return scored_suite