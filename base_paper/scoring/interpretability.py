"""
Interpretability Scorer — Grad-CAM Drift
==========================================
Measures saliency-level behavioral changes when an input is subjected
to metamorphic transformations via Grad-CAM cosine dissimilarity.

Background:
    Grad-CAM (Gradient-weighted Class Activation Maps) produces spatial
    heatmaps indicating which image regions most influenced the model's
    prediction for a target class. If the Grad-CAM map changes significantly
    between the original and transformed image (for the same predicted class),
    the model is using different visual evidence — a sign of non-robustness.

    Interpretability score I = 1 - cosine_similarity(CAM(x), CAM(x'))

    High I → attention shifts dramatically → model uses non-robust features
    Low I → stable attention → model focuses on same object region

Reference:
    Base paper Section 3.3: "Saliency-Level Behavioral Change via Grad-CAM Drift"
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def cosine_dissimilarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Compute cosine dissimilarity between two flattened vectors.

    Dissimilarity = 1 - cosine_similarity(a, b)

    Args:
        a: First array (will be flattened).
        b: Second array (will be flattened, same shape as a).
        eps: Small constant for numerical stability.

    Returns:
        Dissimilarity value in [0, 2]. Normalized to [0, 1] for typical inputs.
    """
    a_flat = a.flatten().astype(np.float64)
    b_flat = b.flatten().astype(np.float64)
    dot = np.dot(a_flat, b_flat)
    norm = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if norm < eps:
        return 1.0  # Undefined cosine → max dissimilarity
    similarity = dot / norm
    return float(np.clip(1.0 - similarity, 0.0, 2.0))


class GradCAMExtractor:
    """Extracts Grad-CAM saliency maps from a target convolutional layer.

    Registers forward and backward hooks on the target layer to capture
    feature maps and gradients needed for Grad-CAM computation.

    Args:
        model: PyTorch model.
        target_layer: The convolutional layer to hook (e.g., model.layer4[-1]).
        device: Torch device.

    Example:
        >>> extractor = GradCAMExtractor(model, model.layer4[-1], 'cpu')
        >>> cam = extractor.generate(tensor_input, class_idx=3)
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.model = model
        self.target_layer = target_layer
        self.device = torch.device(device)
        self.model.eval()
        self.model.to(self.device)

        self._feature_maps: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._forward_hook = target_layer.register_forward_hook(self._save_features)
        self._backward_hook = target_layer.register_full_backward_hook(
            self._save_gradients
        )

    def _save_features(self, module, input, output):
        self._feature_maps = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def generate(
        self,
        tensor_input: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap for given input.

        Args:
            tensor_input: Input tensor of shape (1, C, H, W).
            class_idx: Target class index. If None, uses argmax of output.

        Returns:
            Normalized Grad-CAM heatmap as numpy array of shape (H_out, W_out).
            Values in [0, 1].
        """
        tensor_input = tensor_input.to(self.device)
        tensor_input.requires_grad_(False)
        tensor_input_req = tensor_input.clone().requires_grad_(True)

        # Forward pass
        output = self.model(tensor_input_req)

        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        # Backward pass for target class
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1.0
        output.backward(gradient=one_hot)

        # Grad-CAM computation
        weights = self._gradients.mean(dim=[2, 3], keepdim=True)  # Global avg pool
        cam = (weights * self._feature_maps).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # ReLU to keep positive influences

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self):
        """Remove registered hooks (call when done to free memory)."""
        self._forward_hook.remove()
        self._backward_hook.remove()

    def __del__(self):
        try:
            self.remove_hooks()
        except Exception:
            pass


class InterpretabilityScorer:
    """Oracle-free interpretability scorer using Grad-CAM cosine drift.

    For each test input x and a metamorphic relation MR:
        1. Compute Grad-CAM(x) for predicted class — original saliency map
        2. Compute Grad-CAM(MR(x)) for same predicted class — transformed saliency
        3. Interpretability score I = cosine_dissimilarity(CAM(x), CAM(MR(x)))

    A high interpretability score means the model's visual attention shifts
    significantly — indicating reliance on non-robust, brittle features.

    Args:
        model: PyTorch model.
        target_layer: Target convolutional layer for Grad-CAM.
        device: Torch device.

    Example:
        >>> scorer = InterpretabilityScorer(model, model.layer4[-1])
        >>> score = scorer.score(image, mr_rotation, preprocess)
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.model = model
        self.target_layer = target_layer
        self.device = torch.device(device)
        self.extractor = GradCAMExtractor(model, target_layer, device)
        self.model.eval()

    def _get_cam(
        self,
        image: Image.Image,
        transform: callable,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """Get Grad-CAM and predicted class for an image.

        Args:
            image: PIL image.
            transform: Preprocessing transform.
            class_idx: If provided, compute CAM for this class. Otherwise uses argmax.

        Returns:
            Tuple of (cam_array, predicted_class_idx).
        """
        tensor = transform(image).unsqueeze(0).to(self.device)
        cam = self.extractor.generate(tensor, class_idx=class_idx)
        with torch.no_grad():
            output = self.model(tensor)
            pred_class = int(output.argmax(dim=1).item())
        return cam, pred_class

    def score(
        self,
        image: Image.Image,
        mr,  # MetamorphicRelation
        preprocess_transform: callable = None,
    ) -> float:
        """Compute interpretability score for a single image under one MR.

        Args:
            image: Original PIL image.
            mr: MetamorphicRelation instance.
            preprocess_transform: Torchvision transform pipeline.

        Returns:
            Grad-CAM cosine dissimilarity score in [0, 1].
        """
        from base_paper.scoring.uncertainty import _default_transform

        if preprocess_transform is None:
            preprocess_transform = _default_transform()

        original_cam, pred_class = self._get_cam(image, preprocess_transform)
        transformed_image = mr.apply(image)
        transformed_cam, _ = self._get_cam(
            transformed_image, preprocess_transform, class_idx=pred_class
        )
        return cosine_dissimilarity(original_cam, transformed_cam)

    def score_all(
        self,
        image: Image.Image,
        mrs: list,
        preprocess_transform: callable = None,
        aggregation: str = "max",
    ) -> float:
        """Compute aggregated interpretability score across multiple MRs.

        Args:
            image: Original PIL image.
            mrs: List of MetamorphicRelation instances.
            preprocess_transform: Preprocessing transform.
            aggregation: 'max', 'mean', or 'sum'.

        Returns:
            Aggregated interpretability score.
        """
        scores = [self.score(image, mr, preprocess_transform) for mr in mrs]
        if not scores:
            return 0.0
        agg = {"max": np.max, "mean": np.mean, "sum": np.sum}
        return float(agg[aggregation](scores))

    def score_batch(
        self,
        images: List[Image.Image],
        mrs: list,
        preprocess_transform: callable = None,
        aggregation: str = "max",
        verbose: bool = True,
    ) -> np.ndarray:
        """Compute interpretability scores for a batch of images.

        Args:
            images: List of PIL images.
            mrs: List of MetamorphicRelation instances.
            preprocess_transform: Preprocessing transform.
            aggregation: Score aggregation strategy.
            verbose: Show progress bar.

        Returns:
            numpy array of shape (N,) with interpretability scores.
        """
        from tqdm import tqdm

        iterator = tqdm(images, desc="Interpretability scoring") if verbose else images
        return np.array(
            [
                self.score_all(img, mrs, preprocess_transform, aggregation)
                for img in iterator
            ]
        )
