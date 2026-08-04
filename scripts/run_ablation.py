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
    # With task-trained checkpoint (recommended):
    python -m scripts.run_ablation --dataset cifar10 --arch resnet18 --use-checkpoint

    # Without checkpoint (results won't match paper):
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
    from models.loaders import load_model, resolve_checkpoint
    from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
    from datasets.fmnist_loader import load_fmnist, get_fmnist_transform
    from base_paper.evaluation.metrics import compute_apfd, compute_rauc
    from core.prioritization import CUIMTPPrioritizer
    from core.progress import ProgressReporter

    ablation_configs = [
        {"name": "U-only",       "mode": "static", "alpha": 1.0},
        {"name": "I-only",       "mode": "static", "alpha": 0.0},
        {"name": "Global-α=0.5", "mode": "static", "alpha": 0.5},
        {"name": "Class-adapt",  "mode": "class",  "alpha": 0.5},
        {"name": "Arm-adapt",    "mode": "arm",     "alpha": 0.5},
        {"name": "Full CUI-MTP", "mode": "full",    "alpha": 0.5},
    ]

    total_stages = 3 + len(ablation_configs)  # dataset, model, N variants, save
    pr = ProgressReporter(total_stages=total_stages, command="run-ablation", verbose=args.verbose)
    pr.start()

    # ── Warn if no checkpoint ──────────────────────────────────────────────
    if not args.use_checkpoint and args.checkpoint is None:
        pr.warn(
            "No task-trained checkpoint specified. Results will NOT match paper. "
            f"Run: python -m scripts.train_checkpoint --dataset {args.dataset} --arch {args.arch} "
            "then add --use-checkpoint."
        )

    # ── Stage 1: Load dataset ─────────────────────────────────────────────
    with pr.stage(f"Loading dataset ({args.dataset}, max={args.max_samples})"):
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

        pr.info(f"{len(images)} images loaded  |  {num_classes} classes")

    # ── Stage 2: Load model ───────────────────────────────────────────────
    with pr.stage(f"Loading model ({args.arch})"):
        logger.info(f"Loading {args.arch}...")
        checkpoint_path = args.checkpoint
        if args.use_checkpoint and checkpoint_path is None:
            checkpoint_path = resolve_checkpoint(args.arch, args.dataset)

        model = load_model(
            args.arch, num_classes=num_classes,
            pretrained=True, checkpoint_path=checkpoint_path, device=args.device
        )
        pr.info(f"checkpoint: {checkpoint_path or 'ImageNet pretrained'}")

    # ── Split calibration / test ──────────────────────────────────────────
    n_cal = min(args.calibration_samples, len(images) // 2)
    cal_images, cal_labels = images[:n_cal], labels[:n_cal]
    test_images, test_labels = images[n_cal:], labels[n_cal:]
    pr.info(f"Calibration set: {n_cal} images  |  Test set: {len(test_images)} images")

    if not test_images:
        logger.error("Not enough samples for test set. Increase --max-samples.")
        sys.exit(1)

    results: Dict[str, Dict] = {}

    # ── Stages 3..N: Ablation variants ────────────────────────────────────
    for cfg in ablation_configs:
        name = cfg["name"]
        mode = cfg["mode"]
        alpha = cfg["alpha"]

        with pr.stage(f"Ablation variant: {name}  (mode={mode}, α={alpha})") as s:
            logger.info(f"\n{'='*55}")
            logger.info(f"  Ablation variant: {name}")
            logger.info(f"  mode={mode}, alpha={alpha}")
            logger.info(f"{'='*55}")

            # Build prioritizer
            target_layer = None
            if alpha < 1.0 and not args.no_gradcam:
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
                s.substep("Calibrating…")
                prioritizer.calibrate(
                    calibration_images=cal_images,
                    preprocess_transform=preprocess,
                    ground_truth_labels=cal_labels,
                    verbose=False,
                )

            # Prioritize
            s.substep("Prioritizing test set…")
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
            pr.result("APFD", f"{apfd:.4f}")
            pr.result("RAUC", f"{rauc:.4f}")
            results[name] = {"apfd": apfd, "rauc": rauc, "mode": mode, "alpha": alpha}

    # ── Final stage: print summary and save ───────────────────────────────
    with pr.stage("Saving results"):
        print(f"\n{'='*60}")
        print(f"  Ablation Study Summary — {args.dataset} / {args.arch}")
        print(f"{'='*60}")
        print(f"  {'Variant':<22} {'APFD':>8} {'RAUC':>8}")
        print(f"  {'-'*40}")
        for name, r in results.items():
            print(f"  {name:<22} {r['apfd']:>8.4f} {r['rauc']:>8.4f}")
        print(f"{'='*60}\n")

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "ablation_results.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {out_path}")
        pr.info(f"Results → {out_path}")

    pr.finish(f"{args.dataset}/{args.arch} ablation")


def main():
    parser = argparse.ArgumentParser(
        description="CUI-MTP Ablation Study Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=["cifar10", "fmnist"], default="cifar10")
    parser.add_argument("--arch", choices=["resnet18", "resnet50", "convnext_base", "efficientnet_b0"], default="resnet18")
    parser.add_argument("--checkpoint", default=None,
                        help="Explicit checkpoint path. Takes precedence over --use-checkpoint.")
    parser.add_argument("--use-checkpoint", action="store_true",
                        help="Auto-load task-trained checkpoint from registry.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-bo-iters", type=int, default=15)
    parser.add_argument("--output-dir", default="results/ablation")
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument(
        "--no-verbose", dest="verbose", action="store_false",
        help="Suppress stage-level progress output.",
    )
    parser.set_defaults(verbose=True)
    args = parser.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
