"""
CIFAR-10 Dataset Loader
========================
Downloads and wraps CIFAR-10 with proper transforms for experiments.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def get_cifar10_transform(train: bool = False) -> transforms.Compose:
    """Get CIFAR-10 preprocessing transforms.

    Args:
        train: If True, includes data augmentation.

    Returns:
        torchvision transforms pipeline.
    """
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def load_cifar10(
    root: str = "./data",
    split: str = "test",
    max_samples: Optional[int] = None,
    download: bool = True,
) -> Tuple[List[Image.Image], List[int]]:
    """Load CIFAR-10 images and labels as PIL images.

    Args:
        root: Directory to download/cache data.
        split: 'train' or 'test'.
        max_samples: Maximum number of samples to return.
        download: Whether to download if not present.

    Returns:
        Tuple of (images, labels) where images are PIL Image objects.
    """
    train = (split == "train")
    dataset = datasets.CIFAR10(root=root, train=train, download=download)

    if max_samples:
        indices = list(range(min(max_samples, len(dataset))))
        dataset = Subset(dataset, indices)

    images = []
    labels = []
    for img, label in dataset:
        if not isinstance(img, Image.Image):
            img = transforms.ToPILImage()(img)
        images.append(img)
        labels.append(int(label))

    return images, labels


def get_cifar10_dataloader(
    root: str = "./data",
    split: str = "test",
    batch_size: int = 64,
    num_workers: int = 2,
    download: bool = True,
) -> DataLoader:
    """Get a DataLoader for CIFAR-10.

    Args:
        root: Data directory.
        split: 'train' or 'test'.
        batch_size: Batch size.
        num_workers: Number of worker processes.
        download: Whether to download.

    Returns:
        PyTorch DataLoader.
    """
    train = (split == "train")
    transform = get_cifar10_transform(train=train)
    dataset = datasets.CIFAR10(root=root, train=train, transform=transform, download=download)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
    )
