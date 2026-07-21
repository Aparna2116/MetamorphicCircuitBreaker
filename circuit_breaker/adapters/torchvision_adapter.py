"""
Torchvision Adapter
=====================
Pre-configured adapter for popular torchvision models.
Handles model loading, layer identification for Grad-CAM, and preprocessing.
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torchvision.models as tv_models
from torchvision import transforms

from circuit_breaker.adapters.model_wrapper import ModelWrapper


# Known target layers for Grad-CAM per architecture
GRADCAM_TARGET_LAYERS = {
    "resnet18": lambda m: m.layer4[-1],
    "resnet34": lambda m: m.layer4[-1],
    "resnet50": lambda m: m.layer4[-1],
    "resnet101": lambda m: m.layer4[-1],
    "efficientnet_b0": lambda m: m.features[-1],
    "efficientnet_b1": lambda m: m.features[-1],
    "vgg16": lambda m: m.features[-1],
    "vgg19": lambda m: m.features[-1],
    "mobilenet_v3_small": lambda m: m.features[-1],
}


class TorchvisionAdapter:
    """Adapter for torchvision pre-trained models with automatic Grad-CAM layer selection.

    Args:
        arch: Architecture name (e.g., 'resnet18', 'efficientnet_b0').
        num_classes: Number of output classes.
        pretrained: Whether to load ImageNet weights.
        checkpoint_path: Path to a local checkpoint file (.pth).
        device: Torch device.
        class_names: Optional list of class names.

    Example:
        >>> adapter = TorchvisionAdapter('resnet18', num_classes=10, pretrained=True)
        >>> model = adapter.model
        >>> grad_cam_layer = adapter.grad_cam_layer
        >>> preprocess = adapter.get_preprocess_transform()
        >>> wrapper = adapter.get_wrapper()
    """

    SUPPORTED_ARCHS = list(GRADCAM_TARGET_LAYERS.keys())

    def __init__(
        self,
        arch: str = "resnet18",
        num_classes: int = 10,
        pretrained: bool = True,
        checkpoint_path: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
        class_names: Optional[list] = None,
    ) -> None:
        if arch not in self.SUPPORTED_ARCHS:
            raise ValueError(
                f"Unsupported architecture '{arch}'. "
                f"Supported: {self.SUPPORTED_ARCHS}"
            )
        self.arch = arch
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.class_names = class_names

        # Load model
        weights = "DEFAULT" if pretrained and checkpoint_path is None else None
        self._model = getattr(tv_models, arch)(weights=weights)

        # Adjust final layer for num_classes
        self._adapt_classifier(num_classes)

        # Load checkpoint if provided
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location="cpu")
            # Handle wrapped state dicts
            if "model_state_dict" in state:
                state = state["model_state_dict"]
            elif "state_dict" in state:
                state = state["state_dict"]
            self._model.load_state_dict(state, strict=False)

        self._model.eval()
        self._model.to(self.device)

    def _adapt_classifier(self, num_classes: int) -> None:
        """Adapt the final classification layer for num_classes."""
        arch = self.arch
        if "resnet" in arch:
            in_features = self._model.fc.in_features
            self._model.fc = nn.Linear(in_features, num_classes)
        elif "efficientnet" in arch or "mobilenet" in arch:
            in_features = self._model.classifier[-1].in_features
            self._model.classifier[-1] = nn.Linear(in_features, num_classes)
        elif "vgg" in arch:
            in_features = self._model.classifier[-1].in_features
            self._model.classifier[-1] = nn.Linear(in_features, num_classes)

    @property
    def model(self) -> nn.Module:
        """The underlying PyTorch model."""
        return self._model

    @property
    def grad_cam_layer(self) -> nn.Module:
        """The recommended target layer for Grad-CAM extraction."""
        return GRADCAM_TARGET_LAYERS[self.arch](self._model)

    def get_preprocess_transform(
        self,
        image_size: int = 224,
        mean: tuple = (0.485, 0.456, 0.406),
        std: tuple = (0.229, 0.224, 0.225),
    ) -> transforms.Compose:
        """Get the standard preprocessing transform for this model.

        Args:
            image_size: Resize target (default 224 for ImageNet models).
            mean: Normalization mean (default ImageNet mean).
            std: Normalization std (default ImageNet std).

        Returns:
            torchvision.transforms.Compose pipeline.
        """
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ])

    def get_wrapper(self) -> ModelWrapper:
        """Get a ModelWrapper around this adapter's model.

        Returns:
            ModelWrapper instance.
        """
        return ModelWrapper(
            model=self._model,
            device=self.device,
            class_names=self.class_names,
        )
