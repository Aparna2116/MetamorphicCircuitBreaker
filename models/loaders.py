"""
Model Loaders
==============
Convenience functions to load pre-trained models for experiments.

CHECKPOINT REGISTRY
-------------------
The paper's CUI-MTP results require models trained on the target dataset,
NOT raw ImageNet-pretrained weights. A task-trained checkpoint is treated
as **required** by all experiment scripts.

`resolve_checkpoint()` always returns a valid checkpoint path:
  - If a pre-existing checkpoint is found on disk, it is returned immediately.
  - If no checkpoint exists, the training script is invoked automatically
    (scripts/train_checkpoint.py) to produce one, then the path is returned.

This means the very first run may take extra time to train the checkpoint
(~10-20 min on CPU, ~2-3 min on GPU), but all subsequent runs are instant.

You can also generate checkpoints manually:
    python -m scripts.train_checkpoint --dataset cifar10 --arch resnet18
    python -m scripts.train_checkpoint --dataset fmnist  --arch resnet18
    python -m scripts.train_checkpoint --dataset cifar10 --arch resnet50
"""

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torchvision.models as tv_models

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Checkpoint registry — maps (arch, dataset) → default checkpoint path
# ---------------------------------------------------------------------------

#: Default directory where train_checkpoint.py saves checkpoints.
CHECKPOINT_DIR = Path("./checkpoints")

#: Registry mapping (architecture, dataset) → checkpoint filename.
#: These are produced by scripts/train_checkpoint.py.
CHECKPOINT_REGISTRY: dict = {
    ("resnet18",       "cifar10"): "resnet18_cifar10.pth",
    ("resnet50",       "cifar10"): "resnet50_cifar10.pth",
    ("resnet18",       "fmnist"):  "resnet18_fmnist.pth",
    ("resnet50",       "fmnist"):  "resnet50_fmnist.pth",
    ("convnext_base",  "isic2019"): "convnext_base_isic2019.pth",
    ("resnet50",       "isic2019"): "resnet50_isic2019.pth",
}


def resolve_checkpoint(
    arch: str,
    dataset: str,
    device: str = "cpu",
    auto_train: bool = True,
) -> str:
    """Return path to the task-trained checkpoint for (arch, dataset).

    A task-trained checkpoint is **required** for paper-accurate results.
    This function enforces that requirement:

    - If a checkpoint already exists on disk, its path is returned immediately.
    - If no checkpoint exists AND ``auto_train=True`` (default), the training
      script (``scripts/train_checkpoint.py``) is invoked automatically to
      produce one. This may take 10–20 min on CPU or 2–3 min on GPU.
    - If no checkpoint exists AND ``auto_train=False``, a RuntimeError is raised
      with instructions to train the checkpoint manually.

    Args:
        arch:       Architecture name (e.g., 'resnet18').
        dataset:    Dataset name (e.g., 'cifar10').
        device:     Device to use for auto-training ('cpu' or 'cuda').
        auto_train: If True (default), automatically train a checkpoint when
                    none is found. Set False to raise an error instead.

    Returns:
        Absolute path string to the checkpoint file.

    Raises:
        ValueError:   If (arch, dataset) is not in the registry.
        RuntimeError: If auto_train=False and no checkpoint exists.
    """
    filename = CHECKPOINT_REGISTRY.get((arch, dataset))
    if filename is None:
        raise ValueError(
            f"No checkpoint registered for ({arch}, {dataset}). "
            "Available pairs: " + str(list(CHECKPOINT_REGISTRY.keys()))
        )

    path = CHECKPOINT_DIR / filename
    if path.exists():
        logger.info(f"Checkpoint found: {path}")
        return str(path)

    # ── Checkpoint does not exist ─────────────────────────────────────────
    if not auto_train:
        raise RuntimeError(
            f"No checkpoint found at {path} for ({arch}, {dataset}). "
            f"Generate one with: "
            f"python -m scripts.train_checkpoint --dataset {dataset} --arch {arch}"
        )

    logger.warning(
        f"No checkpoint found for ({arch}, {dataset}) at {path}. "
        "Auto-training now — this is a one-time setup step."
    )
    logger.info(
        f"Starting: python -m scripts.train_checkpoint "
        f"--dataset {dataset} --arch {arch} --device {device} "
        f"--output-dir {CHECKPOINT_DIR}"
    )

    cmd = [
        sys.executable, "-m", "scripts.train_checkpoint",
        "--dataset", dataset,
        "--arch",    arch,
        "--device",  device,
        "--output-dir", str(CHECKPOINT_DIR),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Auto-training failed (exit {result.returncode}). "
            f"Run manually: python -m scripts.train_checkpoint "
            f"--dataset {dataset} --arch {arch}"
        )

    if not path.exists():
        raise RuntimeError(
            f"Training completed but checkpoint not found at {path}. "
            "Check the training script output for errors."
        )

    logger.info(f"Checkpoint ready: {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _load_checkpoint(model: nn.Module, path: str) -> None:
    """Load weights from a checkpoint file into model in-place."""
    state = torch.load(path, map_location="cpu")
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    elif "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        logger.debug(f"Missing keys in checkpoint: {missing[:5]}")
    if unexpected:
        logger.debug(f"Unexpected keys in checkpoint: {unexpected[:5]}")
    # Log checkpoint accuracy metadata if available
    try:
        full = torch.load(path, map_location="cpu")
        if "accuracy" in full:
            logger.info(f"Checkpoint test accuracy: {full['accuracy']:.2f}%")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Per-architecture loaders
# ---------------------------------------------------------------------------

def load_resnet18(
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load a ResNet-18 model.

    Args:
        num_classes: Number of output classes.
        pretrained: Load ImageNet pretrained weights (only used when
            checkpoint_path is None).
        checkpoint_path: Optional path to a task-trained checkpoint.
            Use resolve_checkpoint() to get the correct path.
        device: Target device.

    Returns:
        ResNet-18 model in eval mode.
    """
    weights = "DEFAULT" if (pretrained and checkpoint_path is None) else None
    model = tv_models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)
    elif not pretrained:
        logger.warning(
            "ResNet-18 loaded WITHOUT pretrained weights and WITHOUT a checkpoint. "
            "Predictions will be random. Use resolve_checkpoint() for paper results."
        )
    else:
        logger.warning(
            "ResNet-18 using ImageNet weights (not task-trained). "
            "Results will NOT match paper. "
            "Use --use-checkpoint or resolve_checkpoint() for paper results."
        )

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
    weights = "DEFAULT" if (pretrained and checkpoint_path is None) else None
    model = tv_models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)
    elif not pretrained:
        pass
    else:
        logger.warning(
            "ResNet-50 using ImageNet weights (not task-trained). "
            "Results will NOT match paper. Use resolve_checkpoint()."
        )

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
    weights = "DEFAULT" if (pretrained and checkpoint_path is None) else None
    model = tv_models.convnext_base(weights=weights)
    # Replace the classifier head
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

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
    weights = "DEFAULT" if (pretrained and checkpoint_path is None) else None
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
    weights = "DEFAULT" if (pretrained and checkpoint_path is None) else None
    model = tv_models.vgg16(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        _load_checkpoint(model, checkpoint_path)

    model.eval()
    return model.to(device)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

LOADER_MAP = {
    "resnet18":      load_resnet18,
    "resnet50":      load_resnet50,
    "convnext_base": load_convnext_base,
    "efficientnet_b0": load_efficientnet_b0,
    "vgg16":         load_vgg16,
}


def load_model(
    arch: str,
    num_classes: int = 10,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
    dataset: Optional[str] = None,
    use_checkpoint: bool = False,
) -> nn.Module:
    """Generic model loader by architecture name.

    A task-trained checkpoint is required for paper-accurate results.
    When ``use_checkpoint=True`` (or ``dataset`` is provided without an
    explicit ``checkpoint_path``), this function calls ``resolve_checkpoint()``
    which will auto-train a checkpoint if one does not yet exist on disk.

    Args:
        arch: Architecture name ('resnet18', 'resnet50', 'convnext_base', etc.).
        num_classes: Number of output classes.
        pretrained: Load ImageNet pretrained weights (only used when no
            checkpoint is available — not recommended for experiments).
        checkpoint_path: Explicit checkpoint path. Takes precedence over
            use_checkpoint + dataset auto-resolution.
        device: Target device.
        dataset: Dataset name (e.g., 'cifar10'). When provided alongside
            use_checkpoint=True, the checkpoint is auto-resolved (and
            auto-trained if missing).
        use_checkpoint: If True and dataset is provided, resolve (and if
            necessary auto-train) the task-trained checkpoint.

    Returns:
        Loaded model in eval mode.

    Raises:
        ValueError: If arch is not in LOADER_MAP.
    """
    if arch not in LOADER_MAP:
        raise ValueError(
            f"Unknown architecture '{arch}'. Available: {list(LOADER_MAP.keys())}"
        )

    # Auto-resolve (and auto-train if missing) checkpoint from registry
    if use_checkpoint and checkpoint_path is None and dataset is not None:
        checkpoint_path = resolve_checkpoint(arch, dataset, device=device, auto_train=True)

    return LOADER_MAP[arch](num_classes, pretrained, checkpoint_path, device)
