"""
Ablation Study Runner
=======================
Runs all ablation variants defined in the paper's Section 3:

  1. CUI-MTP (U only)                    — uncertainty-only, no interpretability
  2. CUI-MTP (I only)                    — interpretability-only, no uncertainty
  3. CUI-MTP (global α, no adaptation)   — fixed α=0.5 for all classes
  4. CUI-MTP-Class                       — class-level α adaptation only
  5. CUI-MTP-Arm                         — MR arm-weight adaptation only
  6. CUI-MTP (full)                      — both class + arm adaptation

Usage:
    python -m scripts.run_ablation --dataset cifar10 --arch resnet18 --max-samples 200
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_ablation(args):
    """Main ablation study runner."""
    from models.loaders import load_model
    from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
    from datasets.fmnist_loader import load_fmnist, get_fmnist_transform
    from base_paper.evaluation.metrics import compute_apfd, compute_rauc
    from core.prioritization import CUIMTPPrioritizer

    # ── Load dataset ──────────────────────────────────────────────────────
    logger.info(f"Loading {args.dataset}...")
    if args.dataset == "cifar10":
        images, labels = load_cifar10(
            root=args.data_dir, split="test", max_samples=args.max_samples
        )
        preprocess = get_cifar10_transform(train=False)
        num_classes = 10
    elif args.dataset == "fmnist":
        images, labels = load_fmnist(
            root=args.data_dir, split="test", max_samples=args.max_samples
        )
        preprocess = get_fmnist_transform(train=False)
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # ── Load model ────────────────────────────────────────────────────────
    logger.info(f"Loading {args.arch}...")
    model = load_model(
        args.arch, num_classes=num_classes,
        pretrained=True, checkpoint_path=args.checkpoint, device=args.device
    )

    # ── Ablation variants ─────────────────────────────────────────────────
    ablation_configs = [
        {"name": "U-only",       "mode": "static", "alpha": 1.0},
        {"name": "I-only",       "mode": "static", "alpha": 0.0},
        {"name": "Global-α=0.5", "mode": "static", "alpha": 0.5},
        {"name": "Class-adapt",  "mode": "class",  "alpha": 0.5},
        {"name": "Arm-adapt",    "mode": "arm",     "alpha": 0.5},
        {"name": "Full CUI-MTP", "mode": "full",    "alpha": 0.5},
    ]

    # Split calibration / test
    n_cal = min(args.calibration_samples, len(images) // 2)
    cal_images, cal_labels = images[:n_cal], labels[:n_cal]
    test_images, test_labels = images[n_cal:], labels[n_cal:]

    if not test_images:
        logger.error("Not enough samples for test set. Increase --max-samples.")
        sys.exit(1)

    results: Dict[str, Dict] = {}

    for cfg in ablation_configs:
        name = cfg["name"]
        mode = cfg["mode"]
        alpha = cfg["alpha"]

        logger.info(f"\n{'='*55}")
        logger.info(f"  Ablation variant: {name}")
        logger.info(f"  mode={mode}, alpha={alpha}")
        logger.info(f"{'='*55}")

        # Build prioritizer
        target_layer = None
        if alpha < 1.0 and not args.no_gradcam:
            # Try to find last conv layer for Grad-CAM
            for _, layer in reversed(list(model.named_modules())):
                if isinstance(layer, torch.nn.Conv2d):
                    target_layer = layer
                    break

        prioritizer = CUIMTPPrioritizer(
            model=model,
            num_classes=num_classes,
            target_layer=target_layer,
            device=args.device,
            mode=mode,
            alpha=alpha,
            n_bo_iterations=args.n_bo_iters,
        )

        # Calibrate (if not static)
        if mode != "static" and n_cal > 0:
            prioritizer.calibrate(
                calibration_images=cal_images,
                preprocess_transform=preprocess,
                ground_truth_labels=cal_labels,
                verbose=True,
            )

        # Prioritize
        ranked = prioritizer.prioritize(
            test_images=test_images,
            preprocess_transform=preprocess,
            ground_truth_labels=test_labels,
            verbose=False,
        )

        # Evaluate
        order = [item["test_id"] for item in ranked]
        fault_labels = [bool(test_labels[item["test_id"]] != item["predicted_class"])
                        for item in ranked]
        apfd = compute_apfd(list(range(len(order))), fault_labels)
        rauc = compute_rauc(list(range(len(order))), fault_labels)

        logger.info(f"  APFD: {apfd:.4f} | RAUC: {rauc:.4f}")
        results[name] = {"apfd": apfd, "rauc": rauc, "mode": mode, "alpha": alpha}

    # ── Print Summary ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Ablation Study Summary — {args.dataset} / {args.arch}")
    print(f"{'='*60}")
    print(f"  {'Variant':<22} {'APFD':>8} {'RAUC':>8}")
    print(f"  {'-'*40}")
    for name, r in results.items():
        print(f"  {name:<22} {r['apfd']:>8.4f} {r['rauc']:>8.4f}")
    print(f"{'='*60}\n")

    # ── Save results ──────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="CUI-MTP Ablation Study Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=["cifar10", "fmnist"], default="cifar10")
    parser.add_argument("--arch", choices=["resnet18", "resnet50", "convnext_base", "efficientnet_b0"], default="resnet18")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-bo-iters", type=int, default=15)
    parser.add_argument("--output-dir", default="results/ablation")
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
