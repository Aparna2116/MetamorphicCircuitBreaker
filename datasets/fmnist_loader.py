"""Fashion-MNIST Dataset Loader."""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image


def get_fmnist_transform(train: bool = False) -> T.Compose:
    """Return the standard Fashion-MNIST preprocessing pipeline.

    Fashion-MNIST images are stored as RGB PIL (3-channel) by load_fmnist,
    so normalisation uses 3-channel mean/std (same value replicated to each
    channel since all three are identical copies of the greyscale channel).
    No channel-repeat Lambda is needed here.
    """
    # Greyscale value normalised to [0,1] and replicated across R, G, B
    _mean = [0.2860, 0.2860, 0.2860]
    _std  = [0.3530, 0.3530, 0.3530]

    if train:
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            T.ToTensor(),
            T.Normalize(mean=_mean, std=_std),
        ])
    return T.Compose([
        T.Resize(32),
        T.ToTensor(),
        T.Normalize(mean=_mean, std=_std),
    ])


FMNIST_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_fmnist(
    root: str = "./data",
    split: str = "test",
    max_samples: Optional[int] = None,
    download: bool = True,
) -> Tuple[List[Image.Image], List[int]]:
    """Load Fashion-MNIST dataset as PIL images.

    Args:
        root: Directory to download/cache the dataset.
        split: 'train' or 'test'.
        max_samples: Maximum number of samples to return.
        download: If True, downloads the dataset automatically.

    Returns:
        Tuple of (images, labels) where images is a list of RGB PIL Images
        and labels is a list of integer class indices.
    """
    train = (split == "train")
    dataset = torchvision.datasets.FashionMNIST(
        root=root, train=train, download=download,
        transform=T.ToTensor(),
    )

    if max_samples is not None:
        indices = list(range(min(max_samples, len(dataset))))
    else:
        indices = list(range(len(dataset)))

    images = []
    labels = []
    for idx in indices:
        tensor, label = dataset[idx]
        # Fashion-MNIST is 1-channel greyscale; convert to RGB PIL
        arr = (tensor.squeeze().numpy() * 255).astype(np.uint8)
        pil = Image.fromarray(arr, mode="L").convert("RGB")
        images.append(pil)
        labels.append(int(label))

    return images, labels
