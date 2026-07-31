"""
Model Loaders
==============
Convenience functions to load pre-trained models for experiments.
"""

from typing import Optional, Union

import torch
import torch.nn as nn
import torchvision.models as tv_models


def load_resnet18(
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load a ResNet-18 model.

    Args:
        num_classes: Number of output classes.
        pretrained: Load ImageNet pretrained weights.
        checkpoint_path: Optional path to a fine-tuned checkpoint.
        device: Target device.

    Returns:
        ResNet-18 model in eval mode.
    """
    weights = "DEFAULT" if pretrained and checkpoint_path is None else None
    model = tv_models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)

    model.eval()
    return model.to(device)


def load_efficientnet_b0(
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load an EfficientNet-B0 model."""
    weights = "DEFAULT" if pretrained and checkpoint_path is None else None
    model = tv_models.efficientnet_b0(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)

    model.eval()
    return model.to(device)


def load_vgg16(
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load a VGG-16 model."""
    weights = "DEFAULT" if pretrained and checkpoint_path is None else None
    model = tv_models.vgg16(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)

    model.eval()
    return model.to(device)



def load_resnet50(
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load a ResNet-50 model.

    Used in the paper's CIFAR-10 and ISIC2019 experiments (Table 1 & 2).
    """
    weights = "DEFAULT" if pretrained and checkpoint_path is None else None
    model = tv_models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)

    model.eval()
    return model.to(device)


def load_convnext_base(
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load a ConvNeXt-Base model.

    Primary architecture for ISIC2019 medical imaging experiments in the
    paper (Fig. 2c, Table 2). ConvNeXt-Base uses a modern transformer-style
    convolutional architecture.
    """
    weights = "DEFAULT" if pretrained and checkpoint_path is None else None
    model = tv_models.convnext_base(weights=weights)
    # Replace the classifier head
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)

    model.eval()
    return model.to(device)


def _load_checkpoint(model: nn.Module, path: str) -> None:
    """Load weights from a checkpoint file.

    Automatically adapts ResNet architectures if the checkpoint was trained on
    CIFAR-10 (which uses a 3x3 conv1 and Identity maxpool instead of 7x7).
    """
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict):
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        elif "state_dict" in state:
            state = state["state_dict"]

    # Auto-adapt CIFAR-style ResNet conv1 / maxpool if weight shapes mismatch
    if hasattr(model, "conv1") and "conv1.weight" in state:
        ckpt_shape = state["conv1.weight"].shape
        if ckpt_shape != model.conv1.weight.shape:
            if ckpt_shape == torch.Size([64, 3, 3, 3]):
                model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
                if hasattr(model, "maxpool"):
                    model.maxpool = nn.Identity()

    model.load_state_dict(state, strict=False)


LOADER_MAP = {
    "resnet18": load_resnet18,
    "resnet50": load_resnet50,
    "convnext_base": load_convnext_base,
    "efficientnet_b0": load_efficientnet_b0,
    "vgg16": load_vgg16,
}


def load_model(
    arch: str,
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Generic model loader by architecture name.

    Args:
        arch: Architecture name ('resnet18', 'efficientnet_b0', 'vgg16').
        num_classes: Number of output classes.
        pretrained: Load ImageNet pretrained weights.
        checkpoint_path: Optional checkpoint path.
        device: Target device.

    Returns:
        Loaded model in eval mode.

    Raises:
        ValueError: If arch is not in LOADER_MAP.
    """
    if arch not in LOADER_MAP:
        raise ValueError(
            f"Unknown architecture '{arch}'. Available: {list(LOADER_MAP.keys())}"
        )
    return LOADER_MAP[arch](num_classes, pretrained, checkpoint_path, device)
