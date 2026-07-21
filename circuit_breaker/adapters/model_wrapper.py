"""
Model-Agnostic Wrapper
=======================
Provides a unified interface for wrapping any PyTorch/torchvision vision model
with the circuit breaker. Abstracts away model-specific details.
"""

from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from PIL import Image


class ModelWrapper:
    """Model-agnostic wrapper providing a uniform interface for vision models.

    Wraps any PyTorch nn.Module and exposes a simple predict() interface
    compatible with the circuit breaker and scoring pipeline.

    Args:
        model: PyTorch model instance.
        device: Torch device.
        class_names: Optional list of class name strings for human-readable output.
        output_is_logits: Whether model outputs raw logits (True) or probs (False).

    Example:
        >>> wrapper = ModelWrapper(resnet18, 'cuda', class_names=cifar10_classes)
        >>> pred = wrapper.predict(image, preprocess)
        >>> print(pred['class_name'])  # e.g., "automobile"
    """

    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = "cpu",
        class_names: Optional[List[str]] = None,
        output_is_logits: bool = True,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.class_names = class_names
        self.output_is_logits = output_is_logits
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        preprocess_transform: callable,
    ) -> Dict[str, Any]:
        """Predict the class of an input image.

        Args:
            image: PIL image.
            preprocess_transform: Torchvision preprocessing pipeline.

        Returns:
            Dict with keys:
                - 'class': int class index
                - 'class_name': str class name (if class_names provided)
                - 'confidence': float max softmax probability
                - 'probabilities': np.ndarray full softmax distribution
        """
        import numpy as np

        tensor = preprocess_transform(image).unsqueeze(0).to(self.device)
        output = self.model(tensor)

        if self.output_is_logits:
            probs = torch.softmax(output, dim=-1).squeeze(0).cpu().numpy()
        else:
            probs = output.squeeze(0).cpu().numpy()

        pred_class = int(probs.argmax())
        confidence = float(probs[pred_class])

        result = {
            "class": pred_class,
            "confidence": confidence,
            "probabilities": probs,
        }
        if self.class_names and pred_class < len(self.class_names):
            result["class_name"] = self.class_names[pred_class]

        return result

    def get_feature_maps(self, layer: nn.Module, image: Image.Image, preprocess_transform: callable):
        """Extract feature maps from a specific layer (useful for Grad-CAM)."""
        activations = {}

        def hook(module, input, output):
            activations["output"] = output.detach()

        handle = layer.register_forward_hook(hook)
        with torch.no_grad():
            tensor = preprocess_transform(image).unsqueeze(0).to(self.device)
            self.model(tensor)
        handle.remove()
        return activations.get("output")
