#!/usr/bin/env python3
"""
prioritize_suite.py — CLI entry point for test case prioritization
===================================================================
Runs the Class-adaptive Uncertainty-Interpretability Metamorphic Test Case
Prioritization (CUI-MTP) algorithm on a dataset and reports ranked results
with APFD / RAUC evaluation metrics.

Usage:
    python prioritize_suite.py --dataset cifar10 --arch resnet18 --max-samples 500
    python prioritize_suite.py --dataset cifar10 --arch resnet18 --checkpoint path/to/model.pth
    python prioritize_suite.py --help

Outputs:
    - Ranked test suite printed to stdout
    - APFD and RAUC scores
    - Results saved to results/<dataset>/ (JSON + CSV)
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from core.prioritization import CUIMTPPrioritizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("prioritize_suite")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prioritize_suite.py",
        description="CUI-MTP Test Case Prioritization for Vision DNNs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10"],
        help="Dataset to evaluate on.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=["resnet18", "efficientnet_b0", "vgg16"],
        help="Model architecture.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a fine-tuned model checkpoint (.pth). "
             "If not provided, uses ImageNet pretrained weights.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Maximum number of test images to evaluate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Weight for uncertainty vs interpretability in CUI score (0.0–1.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/cifar10",
        help="Directory to save output JSON/CSV results.",
    )
    parser.add_argument(
        "--no-gradcam",
        action="store_true",
        help="Disable Grad-CAM (interpretability) scoring for faster runs. "
             "Falls back to uncertainty-only scoring.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of top-priority test cases to print.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_prioritization(args: argparse.Namespace) -> int:
    """Main prioritization pipeline.

    Returns:
        Exit code (0 = success, 1 = error).
    """
    try:
        import torch
        from models.loaders import load_model
        from datasets.cifar10_loader import (
            CIFAR10_CLASSES,
            get_cifar10_transform,
            load_cifar10,
        )
        from core.prioritization import CUIMTPPrioritizer
        from base_paper.evaluation.metrics import compute_apfd, compute_rauc, evaluate_method
    except ImportError as e:
        logger.error(f"Import error — did you install requirements? {e}")
        return 1

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    logger.info(f"Loading model: {args.arch}")
    model = load_model(
        arch=args.arch,
        num_classes=10,
        pretrained=(args.checkpoint is None),
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    model.eval()
    logger.info("Model loaded.")

    # ------------------------------------------------------------------
    # 2. Load dataset
    # ------------------------------------------------------------------
    logger.info(f"Loading {args.dataset} (max_samples={args.max_samples}) ...")
    if args.dataset == "cifar10":
        images, labels = load_cifar10(
            root="./data",
            split="test",
            max_samples=args.max_samples,
            download=True,
        )
        preprocess = get_cifar10_transform(train=False)
        class_names = CIFAR10_CLASSES
    else:
        logger.error(f"Unsupported dataset: {args.dataset}")
        return 1

    logger.info(f"Loaded {len(images)} images.")

    # ------------------------------------------------------------------
    # 3. Set up Grad-CAM layer (if not disabled)
    # ------------------------------------------------------------------
    cam_extractor = None
    if not args.no_gradcam:
        try:
            from base_paper.scoring.interpretability import GradCAMExtractor
            from circuit_breaker.adapters.torchvision_adapter import GRADCAM_TARGET_LAYERS

            if args.arch in GRADCAM_TARGET_LAYERS:
                target_layer = GRADCAM_TARGET_LAYERS[args.arch](model)
                cam_extractor = GradCAMExtractor(model, target_layer, device=args.device)
                logger.info(f"Grad-CAM layer: {target_layer.__class__.__name__}")
            else:
                logger.warning(
                    f"No Grad-CAM layer configured for {args.arch}. "
                    "Falling back to uncertainty-only scoring."
                )
        except Exception as exc:
            logger.warning(f"Grad-CAM setup failed ({exc}). Using uncertainty-only mode.")

    # ------------------------------------------------------------------
    # 4. Run CUI-MTP prioritization
    # ------------------------------------------------------------------
    logger.info(f"Running CUI-MTP prioritization (alpha={args.alpha}) ...")
    t0 = time.time()

    from base_paper.metamorphic_relations.registry import MRRegistry

    registry = MRRegistry(use_defaults=True)
    all_mrs = registry.get_all()

    prioritizer = CUIMTPPrioritizer(
        model=model,
        cam_extractor=cam_extractor,  # None → uncertainty-only
        alpha=args.alpha,
    )

    # Use uncertainty-only transform function (fast path)
    import torchvision.transforms as T

    def transform_func(tensor):
        """Apply a random MR as tensor-level transformation (fast path)."""
        from PIL import Image as PILImage
        import torchvision.transforms.functional as TF
        # Apply rotation as representative fast MR
        return TF.rotate(tensor, angle=15)

    ranked_suite = prioritizer.prioritize_test_suite(
        test_dataset=[
            preprocess(img).unsqueeze(0).to(args.device) for img in images
        ],
        transform_func=transform_func,
    )

    elapsed = time.time() - t0
    logger.info(f"Prioritization complete in {elapsed:.1f}s.")

    # ------------------------------------------------------------------
    # 5. Evaluate (requires ground truth labels)
    # ------------------------------------------------------------------
    priority_order = [item["test_id"] for item in ranked_suite]

    # Compute fault labels: fault = misclassified image
    import torch
    fault_labels = []
    model.eval()
    with torch.no_grad():
        for img in images:
            tensor = preprocess(img).unsqueeze(0).to(args.device)
            pred = int(model(tensor).argmax(dim=1).item())
            fault_labels.append(pred != labels[images.index(img)])

    apfd = compute_apfd(priority_order, fault_labels)
    rauc = compute_rauc(priority_order, fault_labels)

    logger.info(f"APFD = {apfd:.4f}  |  RAUC = {rauc:.4f}")

    # ------------------------------------------------------------------
    # 6. Print top-K results
    # ------------------------------------------------------------------
    num_faults = sum(fault_labels)
    print(f"\n{'='*60}")
    print(f"  CUI-MTP Prioritization Results — {args.dataset.upper()}")
    print(f"{'='*60}")
    print(f"  Total test cases : {len(images)}")
    print(f"  Total faults     : {num_faults} ({num_faults/len(images)*100:.1f}%)")
    print(f"  APFD             : {apfd:.4f}")
    print(f"  RAUC             : {rauc:.4f}")
    print(f"  Runtime          : {elapsed:.1f}s")
    print(f"\n  Top-{args.top_k} Priority Test Cases:")
    print(f"  {'Rank':<6} {'TestID':<8} {'AdaptScore':<12} {'CUIScore':<10} {'Class':<12} {'Fault?'}")
    print(f"  {'-'*60}")
    for rank, item in enumerate(ranked_suite[: args.top_k], start=1):
        tid = item["test_id"]
        cls_name = class_names[item["predicted_class"]] if class_names else str(item["predicted_class"])
        is_fault = "✗ FAULT" if fault_labels[tid] else "✓ OK"
        print(
            f"  {rank:<6} {tid:<8} "
            f"{item.get('adaptive_priority_score', 0.0):<12.4f} "
            f"{item.get('cui_score', 0.0):<10.4f} "
            f"{cls_name:<12} {is_fault}"
        )
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # 7. Save results
    # ------------------------------------------------------------------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_payload = {
        "dataset": args.dataset,
        "arch": args.arch,
        "alpha": args.alpha,
        "max_samples": args.max_samples,
        "num_images": len(images),
        "num_faults": num_faults,
        "apfd": apfd,
        "rauc": rauc,
        "runtime_seconds": elapsed,
        "ranked_suite": ranked_suite,
    }

    out_json = out_dir / "prioritization_results.json"
    with open(out_json, "w") as f:
        json.dump(results_payload, f, indent=2, default=float)
    logger.info(f"Results saved → {out_json}")

    # Save CSV summary
    out_csv = out_dir / "prioritization_summary.csv"
    with open(out_csv, "w") as f:
        f.write("rank,test_id,predicted_class,cui_score,adaptive_priority_score,is_fault\n")
        for rank, item in enumerate(ranked_suite, start=1):
            tid = item["test_id"]
            f.write(
                f"{rank},{tid},{item.get('predicted_class','')}"
                f",{item.get('cui_score', 0.0):.6f}"
                f",{item.get('adaptive_priority_score', 0.0):.6f}"
                f",{int(fault_labels[tid])}\n"
            )
    logger.info(f"CSV saved → {out_csv}")

    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Validate alpha
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be in [0.0, 1.0]")

    sys.exit(run_prioritization(args))


if __name__ == "__main__":
    main()



