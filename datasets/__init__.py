"""Datasets module."""
from datasets.cifar10_loader import load_cifar10, get_cifar10_dataloader, CIFAR10_CLASSES
from datasets.isic2019_loader import load_isic2019
from datasets.custom_loader import load_custom_folder

__all__ = [
    "load_cifar10", "get_cifar10_dataloader", "CIFAR10_CLASSES",
    "load_isic2019", "load_custom_folder",
]
