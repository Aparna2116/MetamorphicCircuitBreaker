"""
Full Comparison Experiment Runner
===================================
Runs CUI-MTP against all 6 oracle-free baselines, computes APFD/RAUC
across multiple Top-N budget levels, and performs Wilcoxon significance tests.
Reproduces the paper's Table 1 / Fig. 2 comparison results.

Usage:
    python -m scripts.run_comparison --dataset cifar10 --arch resnet18 --n-runs 5
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_comparison(args):
    """Main comparison experiment."""
    import torch
    from models.loaders import load_model
    from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
    from datasets.fmnist_loader import load_fmnist, get_fmnist_transform
    # from datasets.isic2019_loader import load_isic2019, get_isic2019_transform
    from base_paper.baselines import get_all_baselines, BASELINES
    from base_paper.evaluation.metrics import compute_apfd, compute_rauc
    from base_paper.evaluation.stats import (
        compare_all_baselines, print_significance_table,
        multi_run_summary, print_multi_run_summary,
    )
    from base_paper.evaluation.visualizer import Visualizer, EvaluationResult
    from core.prioritization import CUIMTPPrioritizer

    # ── Load dataset ──────────────────────────────────────────────────────
    logger.info(f"Loading {args.dataset}...")
    if args.dataset == "cifar10":
        images, labels = load_cifar10(root=args.data_dir, split="test",
                                       max_samples=args.max_samples)
        preprocess = get_cifar10_transform(train=False)
        num_classes = 10
    elif args.dataset == "fmnist":
        images, labels = load_fmnist(root=args.data_dir, split="test",
                                      max_samples=args.max_samples)
        preprocess = get_fmnist_transform(train=False)
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset for comparison: {args.dataset}")

    logger.info(f"  {len(images)} images, {num_classes} classes")

    # ── Load model ────────────────────────────────────────────────────────
    logger.info(f"Loading {args.arch}...")
    model = load_model(args.arch, num_classes=num_classes, pretrained=True,
                       checkpoint_path=args.checkpoint, device=args.device)

    # ── Multi-run experiment ──────────────────────────────────────────────
    # Pre-initialize result dicts using the display name (bl.name) of each
    # baseline, not the lowercase registry key.
    _baseline_instances = get_all_baselines(model, device=args.device)
    all_apfd: Dict[str, List[float]] = {"CUI-MTP": []}
    all_rauc: Dict[str, List[float]] = {"CUI-MTP": []}
    for _bl in _baseline_instances:
        all_apfd[_bl.name] = []
        all_rauc[_bl.name] = []

    n_cal = min(args.calibration_samples, len(images) // 3)
    test_images = images[n_cal:]
    test_labels = labels[n_cal:]
    cal_images = images[:n_cal]
    cal_labels = labels[:n_cal]

    rng = np.random.default_rng(seed=42)

    for run in range(args.n_runs):
        logger.info(f"\n── Run {run + 1} / {args.n_runs} ──────────────────────")

        # Shuffle test set for run variability
        perm = rng.permutation(len(test_images))
        run_images = [test_images[i] for i in perm]
        run_labels = [test_labels[i] for i in perm]

        # ── CUI-MTP ───────────────────────────────────────────────────────
        target_layer = None
        if not args.no_gradcam:
            for _, layer in reversed(list(model.named_modules())):
                if isinstance(layer, torch.nn.Conv2d):
                    target_layer = layer
                    break

        prioritizer = CUIMTPPrioritizer(
            model=model, num_classes=num_classes,
            target_layer=target_layer, device=args.device,
            mode=args.cui_mode, alpha=0.5,
            n_bo_iterations=args.n_bo_iters,
        )
        if args.cui_mode != "static":
            prioritizer.calibrate(cal_images, preprocess, cal_labels, verbose=False)

        ranked = prioritizer.prioritize(run_images, preprocess, run_labels, verbose=False)
        order = list(range(len(ranked)))
        faults = [bool(run_labels[ranked[i]["test_id"]] != ranked[i]["predicted_class"])
                  for i in range(len(ranked))]
        apfd = compute_apfd(order, faults)
        rauc = compute_rauc(order, faults)
        all_apfd["CUI-MTP"].append(apfd)
        all_rauc["CUI-MTP"].append(rauc)
        logger.info(f"  CUI-MTP: APFD={apfd:.4f} RAUC={rauc:.4f}")

        # ── Baselines ─────────────────────────────────────────────────────
        for bl in _baseline_instances:
            bl_ranked = bl.prioritize(run_images, preprocess, run_labels)
            # Build full fault_labels array aligned to run_images indices.
            # Baselines populate item["is_fault"] when ground_truth_labels is
            # provided to prioritize(), so we read it back into a flat array.
            bl_fault_labels = [False] * len(run_images)
            # Populate from is_fault field set by the baseline during prioritize
            for item in bl_ranked:
                tid = item["test_id"]
                bl_fault_labels[tid] = bool(item.get("is_fault", False))
            # priority_order = test_ids in rank order (already indices into run_images)
            bl_order = [item["test_id"] for item in bl_ranked]
            bl_apfd = compute_apfd(bl_order, bl_fault_labels)
            bl_rauc = compute_rauc(bl_order, bl_fault_labels)
            all_apfd[bl.name].append(bl_apfd)
            all_rauc[bl.name].append(bl_rauc)
            logger.info(f"  {bl.name:<15}: APFD={bl_apfd:.4f} RAUC={bl_rauc:.4f}")

    # ── Summary statistics ────────────────────────────────────────────────
    apfd_summary = multi_run_summary(all_apfd, "APFD")
    rauc_summary = multi_run_summary(all_rauc, "RAUC")
    print_multi_run_summary(apfd_summary, "APFD")
    print_multi_run_summary(rauc_summary, "RAUC")

    # ── Significance tests ────────────────────────────────────────────────
    if args.n_runs >= 2:
        baseline_apfd = {k: v for k, v in all_apfd.items() if k != "CUI-MTP"}
        sig_results = compare_all_baselines(all_apfd["CUI-MTP"], baseline_apfd, "APFD")
        print_significance_table(sig_results)

    # ── Save results ──────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "dataset": args.dataset, "arch": args.arch,
        "n_runs": args.n_runs, "n_test": len(test_images),
        "apfd": {k: {"mean": apfd_summary[k]["mean"], "std": apfd_summary[k]["std"]}
                 for k in apfd_summary},
        "rauc": {k: {"mean": rauc_summary[k]["mean"], "std": rauc_summary[k]["std"]}
                 for k in rauc_summary},
        "all_apfd": all_apfd,
        "all_rauc": all_rauc,
    }
    out_path = out_dir / f"comparison_{args.dataset}_{args.arch}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="CUI-MTP vs Baselines Comparison Experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=["cifar10", "fmnist"], default="cifar10")
    parser.add_argument("--arch",
                        choices=["resnet18", "resnet50", "convnext_base", "efficientnet_b0"],
                        default="resnet18")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-runs", type=int, default=5,
                        help="Number of independent runs for statistical testing")
    parser.add_argument("--n-bo-iters", type=int, default=15)
    parser.add_argument("--cui-mode", choices=["full", "class", "arm", "static"],
                        default="full")
    parser.add_argument("--output-dir", default="results/comparison")
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args()
    run_comparison(args)


if __name__ == "__main__":
    main()
