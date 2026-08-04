"""
train_checkpoint.py — Task-specific Model Training
====================================================
Trains ResNet-18, ResNet-50 on CIFAR-10 and ResNet-18 on Fashion-MNIST
to produce properly task-trained checkpoints for CUI-MTP experiments.

WHY THIS IS NEEDED:
    The paper's CUI-MTP results were obtained using models trained specifically
    on each target dataset (achieving ~92-95% CIFAR-10 accuracy). Using raw
    ImageNet pretrained weights with a random classification head produces
    near-random predictions (~10-30% accuracy), making JSD and Grad-CAM scores
    meaningless noise. This script fixes that root cause.

Usage:
    # Train ResNet-18 on CIFAR-10 (recommended starting point)
    python -m scripts.train_checkpoint --dataset cifar10 --arch resnet18

    # Train ResNet-50 on CIFAR-10
    python -m scripts.train_checkpoint --dataset cifar10 --arch resnet50

    # Train ResNet-18 on Fashion-MNIST
    python -m scripts.train_checkpoint --dataset fmnist --arch resnet18

    # GPU training (much faster)
    python -m scripts.train_checkpoint --dataset cifar10 --arch resnet18 --device cuda

    # Quick smoke-test (5 epochs, small batch)
    python -m scripts.train_checkpoint --dataset cifar10 --arch resnet18 --epochs 5

Output:
    Saved to: checkpoints/<arch>_<dataset>.pth
    Contains: model_state_dict, accuracy, dataset, arch, num_classes, epoch
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("train_checkpoint")


# ─────────────────────────────────────────────────────────────────────────────
# Training configuration
# ─────────────────────────────────────────────────────────────────────────────

DATASET_CONFIGS = {
    "cifar10": {
        "num_classes": 10,
        "target_acc": 88.0,  # Minimum acceptable accuracy %
        "default_epochs": 50,
        "default_lr": 0.01,
        "default_batch": 128,
    },
    "fmnist": {
        "num_classes": 10,
        "target_acc": 88.0,
        "default_epochs": 30,
        "default_lr": 0.01,
        "default_batch": 128,
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Helper: build model
# ─────────────────────────────────────────────────────────────────────────────

def _build_model(arch: str, num_classes: int, pretrained_imagenet: bool = True) -> nn.Module:
    """Build a model with ImageNet pretrained backbone + random task head."""
    import torchvision.models as tv_models

    if arch == "resnet18":
        weights = "DEFAULT" if pretrained_imagenet else None
        model = tv_models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet50":
        weights = "DEFAULT" if pretrained_imagenet else None
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "convnext_base":
        weights = "DEFAULT" if pretrained_imagenet else None
        model = tv_models.convnext_base(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = "DEFAULT" if pretrained_imagenet else None
        model = tv_models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "vgg16":
        weights = "DEFAULT" if pretrained_imagenet else None
        model = tv_models.vgg16(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Helper: get dataloaders
# ─────────────────────────────────────────────────────────────────────────────

def _get_cifar10_loaders(data_dir: str, batch_size: int, num_workers: int):
    """Return CIFAR-10 train/test DataLoaders with proper augmentation."""
    from torchvision import datasets, transforms

    # Paper-standard CIFAR-10 training transforms
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_ds = datasets.CIFAR10(data_dir, train=True,  transform=train_transform, download=True)
    test_ds  = datasets.CIFAR10(data_dir, train=False, transform=test_transform,  download=True)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader


def _get_fmnist_loaders(data_dir: str, batch_size: int, num_workers: int):
    """Return Fashion-MNIST train/test DataLoaders converted to 3-channel RGB."""
    from torchvision import datasets, transforms

    # Fashion-MNIST images are 28×28 grayscale; we resize to 32×32 and replicate to RGB
    # so the architecture is identical to the CIFAR-10 setup.
    _mean = [0.2860, 0.2860, 0.2860]
    _std  = [0.3530, 0.3530, 0.3530]

    train_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.Grayscale(num_output_channels=3),  # L → RGB
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_mean, std=_std),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=_mean, std=_std),
    ])

    train_ds = datasets.FashionMNIST(data_dir, train=True,  transform=train_transform, download=True)
    test_ds  = datasets.FashionMNIST(data_dir, train=False, transform=test_transform,  download=True)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    """Return top-1 accuracy % on the given DataLoader."""
    model.eval()
    correct, total = 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return 100.0 * correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(args) -> None:
    cfg = DATASET_CONFIGS[args.dataset]
    num_classes = cfg["num_classes"]
    device = torch.device(args.device)

    # ── Data ──────────────────────────────────────────────────────────────────
    logger.info(f"Loading {args.dataset} dataset from {args.data_dir} …")
    num_workers = 0 if args.device == "cpu" else 2
    if args.dataset == "cifar10":
        train_loader, test_loader = _get_cifar10_loaders(
            args.data_dir, args.batch_size, num_workers
        )
    elif args.dataset == "fmnist":
        train_loader, test_loader = _get_fmnist_loaders(
            args.data_dir, args.batch_size, num_workers
        )
    else:
        logger.error(f"Unsupported dataset: {args.dataset}")
        sys.exit(1)

    logger.info(f"  Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info(f"Building {args.arch} (ImageNet pretrained backbone) …")
    model = _build_model(args.arch, num_classes, pretrained_imagenet=not args.no_pretrain)
    model = model.to(device)

    # ── Optimizer + Scheduler ─────────────────────────────────────────────────
    # Fine-tuning strategy: lower LR for backbone, higher for new head
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "fc" in name or "classifier" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.SGD([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params,     "lr": args.lr},
    ], momentum=0.9, weight_decay=5e-4, nesterov=True)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    # ── Output path ───────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.arch}_{args.dataset}.pth"

    best_acc = 0.0
    t_start = time.time()

    # ── Training loop ─────────────────────────────────────────────────────────
    logger.info(f"Training {args.arch} on {args.dataset} for {args.epochs} epochs …")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

        scheduler.step()
        train_acc = 100.0 * correct / total
        test_acc  = evaluate(model, test_loader, device)

        elapsed = time.time() - t_start
        logger.info(
            f"  Epoch {epoch:3d}/{args.epochs} | "
            f"Loss={running_loss/len(train_loader):.4f} | "
            f"Train={train_acc:.1f}% | Test={test_acc:.1f}% | "
            f"Elapsed={elapsed:.0f}s"
        )

        # Save best checkpoint
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "accuracy":         best_acc,
                "dataset":          args.dataset,
                "arch":             args.arch,
                "num_classes":      num_classes,
                "epoch":            epoch,
            }, ckpt_path)
            logger.info(f"    ✓ New best checkpoint saved → {ckpt_path} (acc={best_acc:.2f}%)")

    # ── Final report ──────────────────────────────────────────────────────────
    total_time = time.time() - t_start
    logger.info(f"\nTraining complete in {total_time/60:.1f} min")
    logger.info(f"Best test accuracy : {best_acc:.2f}%")
    logger.info(f"Checkpoint saved   : {ckpt_path}")

    if best_acc < cfg["target_acc"]:
        logger.warning(
            f"Accuracy {best_acc:.1f}% < target {cfg['target_acc']}%. "
            "Consider training more epochs or using --device cuda."
        )
    else:
        logger.info(
            f"✓ Accuracy meets target ({cfg['target_acc']}%). "
            "Ready for CUI-MTP experiments."
        )

    # Save training metadata alongside checkpoint
    meta_path = out_dir / f"{args.arch}_{args.dataset}_meta.json"
    with open(meta_path, "w") as f:
        json.dump({
            "arch": args.arch,
            "dataset": args.dataset,
            "num_classes": num_classes,
            "best_accuracy": best_acc,
            "epochs_trained": args.epochs,
            "checkpoint": str(ckpt_path),
        }, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train task-specific checkpoint for CUI-MTP experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset", choices=list(DATASET_CONFIGS.keys()), required=True,
        help="Target dataset to train on."
    )
    parser.add_argument(
        "--arch",
        choices=["resnet18", "resnet50", "convnext_base", "efficientnet_b0", "vgg16"],
        default="resnet18",
        help="Model architecture."
    )
    parser.add_argument("--data-dir",    default="./data",        help="Dataset root.")
    parser.add_argument("--output-dir",  default="./checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--device",      default="cpu",           help="'cpu' or 'cuda'.")
    parser.add_argument("--epochs",      type=int, default=None,  help="Training epochs (default per dataset).")
    parser.add_argument("--batch-size",  type=int, default=None,  help="Batch size (default per dataset).")
    parser.add_argument("--lr",          type=float, default=None, help="Base learning rate.")
    parser.add_argument(
        "--no-pretrain", action="store_true",
        help="Train from scratch (no ImageNet pretrained weights). Much slower."
    )
    args = parser.parse_args()

    # Apply per-dataset defaults
    cfg = DATASET_CONFIGS[args.dataset]
    if args.epochs is None:
        args.epochs = cfg["default_epochs"]
    if args.batch_size is None:
        args.batch_size = cfg["default_batch"]
    if args.lr is None:
        args.lr = cfg["default_lr"]

    train(args)


if __name__ == "__main__":
    main()
