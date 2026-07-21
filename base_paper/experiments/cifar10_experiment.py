"""
CIFAR-10 Experiment Runner
===========================
Runs the full UI-SumRank evaluation on CIFAR-10, comparing against
DeepGini, QuoTe, and Random baselines. Reproduces base paper results.

Usage:
    python -m base_paper.experiments.cifar10_experiment
    OR
    python scripts/run_cifar10_experiment.py
"""

import logging
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml

from base_paper.evaluation.metrics import evaluate_method
from base_paper.evaluation.statistical_tests import compare_methods
from base_paper.evaluation.visualizer import Visualizer
from base_paper.metamorphic_relations.registry import MRRegistry
from base_paper.prioritization.deep_gini import DeepGiniPrioritizer
from base_paper.prioritization.quote import QuoTePrioritizer
from base_paper.prioritization.random_baseline import RandomPrioritizer
from base_paper.prioritization.ui_sumrank_prioritizer import UISumRankPrioritizer
from base_paper.scoring.interpretability import InterpretabilityScorer
from base_paper.scoring.uncertainty import UncertaintyScorer
from circuit_breaker.adapters.torchvision_adapter import TorchvisionAdapter
from datasets.cifar10_loader import CIFAR10_CLASSES, load_cifar10

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_cifar10_experiment(
    config_path: str = "configs/cifar10.yaml",
    output_dir: str = "results/cifar10",
    max_samples: int = 500,
    device: str = "cpu",
    seed: int = 42,
) -> Dict:
    """Run the full CIFAR-10 UI-SumRank experiment.

    Args:
        config_path: Path to CIFAR-10 YAML config.
        output_dir: Directory to save results and plots.
        max_samples: Number of test images to use.
        device: Torch device string.
        seed: Random seed.

    Returns:
        Dict with evaluation results for all methods.
    """
    set_seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("CIFAR-10 UI-SumRank Experiment")
    logger.info("=" * 60)

    # ---- Load Model ----
    logger.info(f"Loading ResNet-18 (device={device})...")
    adapter = TorchvisionAdapter(
        arch="resnet18",
        num_classes=10,
        pretrained=True,
        device=device,
        class_names=CIFAR10_CLASSES,
    )
    model = adapter.model
    preprocess = adapter.get_preprocess_transform(image_size=224)

    # ---- Load Dataset ----
    logger.info(f"Loading CIFAR-10 test set ({max_samples} samples)...")
    images, labels = load_cifar10(root="./data", split="test", max_samples=max_samples)
    logger.info(f"Loaded {len(images)} images.")

    # ---- Get Model Predictions (for fault labeling) ----
    logger.info("Running model inference to identify misclassifications...")
    predicted_classes = []
    with torch.no_grad():
        for img in images:
            tensor = preprocess(img).unsqueeze(0).to(device)
            output = model(tensor)
            predicted_classes.append(int(output.argmax(dim=1).item()))

    # Fault = misclassification
    fault_labels = [labels[i] != predicted_classes[i] for i in range(len(labels))]
    num_faults = sum(fault_labels)
    logger.info(f"Model accuracy: {(len(labels) - num_faults) / len(labels):.1%}")
    logger.info(f"Number of faults: {num_faults}/{len(labels)}")

    if num_faults == 0:
        logger.warning("No faults detected! Using random subset as pseudo-faults for demo.")
        rng = np.random.default_rng(seed)
        fault_indices = rng.choice(len(labels), size=max(1, len(labels) // 10), replace=False)
        fault_labels = [i in fault_indices for i in range(len(labels))]
        num_faults = sum(fault_labels)

    results = {}

    # ---- UI-SumRank ----
    logger.info("\n--- Running UI-SumRank Prioritizer ---")
    mr_registry = MRRegistry(use_defaults=True)
    ui_prioritizer = UISumRankPrioritizer(
        model=model,
        target_layer=adapter.grad_cam_layer,
        device=device,
        class_adaptive=True,
        mr_registry=mr_registry,
    )
    start = time.time()
    ui_ranked = ui_prioritizer.rank(images, preprocess, labels)
    ui_order = [tc.index for tc in ui_ranked]
    ui_time = time.time() - start
    results["UI-SumRank"] = evaluate_method("UI-SumRank", ui_order, fault_labels)
    logger.info(f"UI-SumRank: APFD={results['UI-SumRank'].apfd:.4f}, "
                f"RAUC={results['UI-SumRank'].rauc:.4f} ({ui_time:.1f}s)")

    # ---- DeepGini ----
    logger.info("\n--- Running DeepGini Prioritizer ---")
    gini_prioritizer = DeepGiniPrioritizer(model, device)
    gini_order = gini_prioritizer.rank(images, preprocess)
    results["DeepGini"] = evaluate_method("DeepGini", gini_order, fault_labels)
    logger.info(f"DeepGini: APFD={results['DeepGini'].apfd:.4f}, "
                f"RAUC={results['DeepGini'].rauc:.4f}")

    # ---- QuoTe ----
    logger.info("\n--- Running QuoTe Prioritizer ---")
    quote_prioritizer = QuoTePrioritizer(model, device)
    quote_order = quote_prioritizer.rank(images, preprocess)
    results["QuoTe"] = evaluate_method("QuoTe", quote_order, fault_labels)
    logger.info(f"QuoTe:    APFD={results['QuoTe'].apfd:.4f}, "
                f"RAUC={results['QuoTe'].rauc:.4f}")

    # ---- Random ----
    logger.info("\n--- Running Random Baseline ---")
    random_prioritizer = RandomPrioritizer(seed=seed)
    random_order = random_prioritizer.rank(images)
    results["Random"] = evaluate_method("Random", random_order, fault_labels)
    logger.info(f"Random:   APFD={results['Random'].apfd:.4f}, "
                f"RAUC={results['Random'].rauc:.4f}")

    # ---- Visualization ----
    logger.info("\n--- Generating Plots ---")
    viz = Visualizer()
    result_list = list(results.values())

    fdc_path = os.path.join(output_dir, "fault_detection_curves.png")
    viz.plot_fault_detection_curves(result_list, title="CIFAR-10 Fault Detection", save_path=fdc_path)

    apfd_scores = {name: [r.apfd] for name, r in results.items()}
    apfd_path = os.path.join(output_dir, "apfd_comparison.png")
    viz.plot_apfd_comparison(apfd_scores, title="CIFAR-10 APFD Comparison", save_path=apfd_path)

    # ---- Summary ----
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for method, result in results.items():
        logger.info(f"  {method:15s}: APFD={result.apfd:.4f}, RAUC={result.rauc:.4f}")
    logger.info(f"\nPlots saved to: {output_dir}/")

    return results


if __name__ == "__main__":
    run_cifar10_experiment()
