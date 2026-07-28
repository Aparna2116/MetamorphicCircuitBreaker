"""
Model Loaders
==============
Strict base paper implementation for loading target neural networks:
- ResNet-18
- ResNet-50
- ConvNeXt-Base
"""

from typing import Optional
import torch
import torch.nn as nn
import torchvision.models as tv_models


def load_resnet18(
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load a ResNet-18 model."""
    weights = "DEFAULT" if pretrained and checkpoint_path is None else None
    model = tv_models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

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
    """Load a ResNet-50 model."""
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
    """Load a ConvNeXt-Base model."""
    weights = "DEFAULT" if pretrained and checkpoint_path is None else None
    model = tv_models.convnext_base(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)

    model.eval()
    return model.to(device)


def _load_checkpoint(model: nn.Module, path: str) -> None:
    """Load weights from a checkpoint file."""
    state = torch.load(path, map_location="cpu")
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    elif "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)


LOADER_MAP = {
    "resnet18": load_resnet18,
    "resnet50": load_resnet50,
    "convnext_base": load_convnext_base,
}


def load_model(
    arch: str,
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Generic model loader matching the base paper architectures."""
    if arch not in LOADER_MAP:
        raise ValueError(
            f"Unknown architecture '{arch}'. Available: {list(LOADER_MAP.keys())}"
        )
    return LOADER_MAP[arch](num_classes, pretrained, checkpoint_path, device)
