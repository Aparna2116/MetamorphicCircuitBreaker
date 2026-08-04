"""
Uncertainty Scorer — Jensen-Shannon Divergence
================================================
Measures probabilistic instability of a DNN's predictions when an input
is subjected to metamorphic transformations.

Background:
    Jensen-Shannon Divergence (JSD) is a symmetrized, bounded variant of
    KL-Divergence between two probability distributions. Here, it measures
    how much the model's softmax output distribution changes after transformation.

    High JSD → model is uncertain about the transformed version → likely fault.
    Low JSD → model is confident and stable → likely correct behavior.

Reference:
    Base paper Section 3.2: "Probabilistic Instability via JSD"

PERFORMANCE NOTE:
    This module uses batched forward passes (all images in one tensor) rather
    than sequential per-image inference, giving 5-10× speedup on typical
    experiment sizes.
"""

from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """Compute Jensen-Shannon Divergence between distributions p and q.

    JSD(p || q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)
    where m = 0.5 * (p + q)

    Properties:
        - Symmetric: JSD(p, q) == JSD(q, p)
        - Bounded: JSD ∈ [0, log(2)] for natural log, [0, 1] for log₂
        - JSD = 0 iff p = q

    Args:
        p: First probability distribution (must sum to 1).
        q: Second probability distribution (must sum to 1).
        eps: Small value to avoid log(0) numerical errors.

    Returns:
        JSD value in range [0, 1] (using log base 2 normalization).
    """
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def _jsd_batch(p_batch: np.ndarray, q_batch: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Vectorised JSD for a batch of (p, q) pairs.

    Args:
        p_batch: Shape (N, C) — original softmax distributions.
        q_batch: Shape (N, C) — transformed softmax distributions.
        eps:     Numerical stability constant.

    Returns:
        Shape (N,) array of JSD values in [0, 1].
    """
    p = p_batch.astype(np.float64) + eps
    q = q_batch.astype(np.float64) + eps
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(np.clip(p / m, 1e-20, None)), axis=1)
    kl_qm = np.sum(q * np.log2(np.clip(q / m, 1e-20, None)), axis=1)
    return np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0)


class UncertaintyScorer:
    """Oracle-free uncertainty scorer using Jensen-Shannon Divergence.

    For each test input x and a metamorphic relation MR:
        1. Compute softmax output f(x) — original distribution
        2. Compute softmax output f(MR(x)) — transformed distribution
        3. Uncertainty score U = JSD(f(x), f(MR(x)))

    A high uncertainty score indicates that the model's confidence distribution
    changes significantly under the transformation — a signal that the model
    may be relying on non-robust features.

    Performance:
        Uses batched forward passes via score_batch_mr() for 5-10× speedup
        compared to sequential per-image scoring.

    Args:
        model: PyTorch model (must output raw logits or probabilities).
        device: Torch device to run inference on.
        output_is_logits: If True, applies softmax to model output (default: True).

    Example:
        >>> scorer = UncertaintyScorer(model, device='cpu')
        >>> score = scorer.score(image, mr_rotation)
        >>> scores = scorer.score_all(image, mr_registry.get_all())
    """

    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = "cpu",
        output_is_logits: bool = True,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.output_is_logits = output_is_logits
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def _get_softmax(
        self, image: Image.Image, transform: callable
    ) -> np.ndarray:
        """Run model inference and return softmax distribution.

        Args:
            image: PIL image input.
            transform: Preprocessing transform (torchvision transforms pipeline).

        Returns:
            Softmax probability distribution as numpy array.
        """
        tensor = transform(image).unsqueeze(0).to(self.device)
        output = self.model(tensor)
        if self.output_is_logits:
            probs = torch.softmax(output, dim=-1)
        else:
            probs = output
        return probs.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def _get_softmax_batch(
        self, images: List[Image.Image], transform: callable
    ) -> np.ndarray:
        """Run batched model inference for a list of PIL images.

        Args:
            images: List of PIL images.
            transform: Preprocessing transform.

        Returns:
            Shape (N, C) numpy array of softmax distributions.
        """
        tensors = torch.stack([transform(img) for img in images]).to(self.device)
        output = self.model(tensors)
        if self.output_is_logits:
            probs = torch.softmax(output, dim=-1)
        else:
            probs = output
        return probs.cpu().numpy()

    def score(
        self,
        image: Image.Image,
        mr: MetamorphicRelation,
        preprocess_transform: callable = None,
    ) -> float:
        """Compute uncertainty score for a single image under one MR.

        Args:
            image: Original PIL image.
            mr: MetamorphicRelation instance to apply.
            preprocess_transform: Torchvision transform pipeline.
                If None, uses a basic ToTensor + Normalize.

        Returns:
            JSD uncertainty score in [0, 1].
        """
        if preprocess_transform is None:
            preprocess_transform = _default_transform()

        original_probs = self._get_softmax(image, preprocess_transform)
        transformed_image = mr.apply(image)
        transformed_probs = self._get_softmax(transformed_image, preprocess_transform)
        return jsd(original_probs, transformed_probs)

    def score_all(
        self,
        image: Image.Image,
        mrs: List[MetamorphicRelation],
        preprocess_transform: callable = None,
        aggregation: str = "max",
    ) -> float:
        """Compute aggregated uncertainty score across multiple MRs.

        Args:
            image: Original PIL image.
            mrs: List of MetamorphicRelation instances.
            preprocess_transform: Torchvision transform pipeline.
            aggregation: How to aggregate individual MR scores.
                Options: 'max', 'mean', 'sum'. Default: 'max'.

        Returns:
            Aggregated uncertainty score.
        """
        scores = [self.score(image, mr, preprocess_transform) for mr in mrs]
        if not scores:
            return 0.0
        agg = {"max": np.max, "mean": np.mean, "sum": np.sum}
        if aggregation not in agg:
            raise ValueError(f"aggregation must be one of {list(agg.keys())}")
        return float(agg[aggregation](scores))

    def score_batch(
        self,
        images: List[Image.Image],
        mrs: List[MetamorphicRelation],
        preprocess_transform: callable = None,
        aggregation: str = "max",
        verbose: bool = True,
    ) -> np.ndarray:
        """Compute uncertainty scores for a batch of images.

        PERFORMANCE: Uses batched forward passes — all images per MR are
        processed together in one tensor, giving 5-10× speedup vs. sequential.

        Args:
            images: List of PIL images.
            mrs: List of MetamorphicRelation instances.
            preprocess_transform: Torchvision transform pipeline.
            aggregation: Score aggregation strategy per image.
            verbose: Show progress bar if True.

        Returns:
            numpy array of shape (N,) with uncertainty scores.
        """
        if preprocess_transform is None:
            preprocess_transform = _default_transform()

        N = len(images)
        mr_scores = np.zeros((N, len(mrs)), dtype=np.float32)

        if verbose:
            try:
                from tqdm import tqdm
                mr_iter = tqdm(enumerate(mrs), total=len(mrs), desc="U-scoring MRs")
            except ImportError:
                mr_iter = enumerate(mrs)
        else:
            mr_iter = enumerate(mrs)

        # Compute original softmax probs once (shared across all MRs)
        orig_probs = self._get_softmax_batch(images, preprocess_transform)  # (N, C)

        for mr_idx, mr in mr_iter:
            # Apply MR to all images
            transformed = [mr.apply(img) for img in images]
            trans_probs = self._get_softmax_batch(transformed, preprocess_transform)  # (N, C)
            # Vectorised JSD for entire batch
            mr_scores[:, mr_idx] = _jsd_batch(orig_probs, trans_probs)

        agg_fn = {"max": np.max, "mean": np.mean, "sum": np.sum}
        if aggregation not in agg_fn:
            raise ValueError(f"aggregation must be one of {list(agg_fn.keys())}")
        return agg_fn[aggregation](mr_scores, axis=1)

    def score_batch_per_mr(
        self,
        images: List[Image.Image],
        mrs: List[MetamorphicRelation],
        preprocess_transform: callable = None,
        verbose: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Compute per-MR uncertainty scores for a batch of images.

        Returns a dict mapping mr_name → np.ndarray of shape (N,).
        Used by the calibration loop in CUIMTPPrioritizer.

        Args:
            images: List of PIL images.
            mrs: List of MetamorphicRelation instances.
            preprocess_transform: Preprocessing transform.
            verbose: Show progress bar.

        Returns:
            Dict[mr_name, scores_array_shape_(N,)]
        """
        if preprocess_transform is None:
            preprocess_transform = _default_transform()

        N = len(images)
        result: Dict[str, np.ndarray] = {}

        if verbose:
            try:
                from tqdm import tqdm
                mr_iter = tqdm(mrs, desc="U-scoring (per-MR)")
            except ImportError:
                mr_iter = mrs
        else:
            mr_iter = mrs

        # Compute original probs once
        orig_probs = self._get_softmax_batch(images, preprocess_transform)

        for mr in mr_iter:
            transformed = [mr.apply(img) for img in images]
            trans_probs = self._get_softmax_batch(transformed, preprocess_transform)
            result[mr.name] = _jsd_batch(orig_probs, trans_probs).astype(np.float32)

        return result


def _default_transform():
    """Create a basic preprocessing transform for inference.

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
