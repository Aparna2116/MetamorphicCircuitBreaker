"""
CIFAR-10 Experiment Runner (100% CUI-MTP Base Paper Alignment)
Evaluates ResNet-18, ResNet-50, and ConvNeXt-Base on CIFAR-10.
"""

import logging
import os
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms

from models.loaders import load_model
from base_paper.prioritization.ui_sumrank_prioritizer import UISumRankPrioritizer
from base_paper.prioritization.deep_gini import DeepGiniPrioritizer
from base_paper.prioritization.quote import QuoTePrioritizer
from base_paper.prioritization.random_baseline import RandomPrioritizer
from base_paper.evaluation.metrics import evaluate_method

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")


def get_target_layer(model: torch.nn.Module, arch: str):
    """Returns the target layer for Grad-CAM based on architecture."""
    if "resnet" in arch:
        return model.layer4[-1]
    elif "convnext" in arch:
        return model.features[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


def run_cifar10_experiment(output_dir: str = "results/cifar10", device: str = "cpu", seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    # Load CIFAR-10 Test Dataset
    dataset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True)
    images = [img for img, _ in dataset]
    labels = [label for _, label in dataset]

    architectures = ["resnet18", "resnet50", "convnext_base"]

    for arch in architectures:
        logger.info(f"\n=================== Evaluating {arch} ===================")
        model = load_model(arch=arch, num_classes=10, pretrained=True, device=device)
        model.eval()

        # Compute Model Predictions for Fault Detection
        predicted_classes = []
        with torch.no_grad():
            for img in images:
                tensor = transform(img).unsqueeze(0).to(device)
                out = model(tensor)
                predicted_classes.append(int(out.argmax(dim=1).item()))

        fault_labels = [labels[i] != predicted_classes[i] for i in range(len(labels))]
        logger.info(f"Total Faults for {arch}: {sum(fault_labels)}/{len(labels)}")

        # Run CUI-MTP Prioritizer
        target_layer = get_target_layer(model, arch)
        prioritizer = UISumRankPrioritizer(
            model=model,
            target_layer=target_layer,
            device=device,
            class_adaptive=True
        )

        ui_ranked = prioritizer.rank(images, transform, labels)
        ui_order = [tc.index for tc in ui_ranked]
        res_ui = evaluate_method("UI-SumRank", ui_order, fault_labels)
        logger.info(f"[{arch}] UI-SumRank APFD: {res_ui.apfd:.4f}")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_cifar10_experiment(device=device)
