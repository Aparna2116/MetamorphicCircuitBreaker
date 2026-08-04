#!/usr/bin/env python3
"""
scripts/run_isic2019_experiment.py
====================================
UI-SumRank experiment on the ISIC 2019 skin lesion dataset.
Loads model, runs prioritization, evaluates APFD/RAUC.

Entry point: run-isic2019  (declared in setup.py)

Usage:
    python -m scripts.run_isic2019_experiment --data-dir /path/to/isic2019
    run-isic2019 --data-dir /path/to/isic2019 --arch resnet18
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_isic2019")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run-isic2019",
        description="ISIC2019 UI-SumRank Experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", required=True,
                   help="Path to ISIC 2019 dataset directory.")
    p.add_argument("--arch", default="resnet18",
                   choices=["resnet18", "efficientnet_b0", "vgg16"])
    p.add_argument("--checkpoint", default=None,
                   help="Path to fine-tuned checkpoint (.pth)")
    p.add_argument("--max-samples", type=int, default=300)
    p.add_argument("--num-classes", type=int, default=8,
                   help="Number of ISIC2019 classes (default: 8).")
    p.add_argument("--device", default="cpu")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--output-dir", default="results/isic2019")
    p.add_argument("--no-gradcam", action="store_true")
    p.add_argument(
        "--no-verbose", dest="verbose", action="store_false",
        help="Suppress stage-level progress output.",
    )
    p.set_defaults(verbose=True)
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        import torch
        from models.loaders import load_model
        from datasets.isic2019_loader import load_isic2019, get_isic2019_transform
        from base_paper.metamorphic_relations.registry import MRRegistry
        from base_paper.scoring.uncertainty import UncertaintyScorer
        from base_paper.evaluation.metrics import compute_apfd, compute_rauc
        from circuit_breaker.adapters.torchvision_adapter import GRADCAM_TARGET_LAYERS
        from core.progress import ProgressReporter
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        sys.exit(1)

    pr = ProgressReporter(total_stages=5, command="run-isic2019", verbose=args.verbose)
    pr.start()

    # ── Stage 1: Validate data directory ──────────────────────────────────
    with pr.stage("Validating data directory"):
        data_path = Path(args.data_dir)
        if not data_path.exists():
            logger.error(
                f"Data directory not found: {data_path}\n"
                "Please download ISIC 2019 from https://challenge.isic-archive.com/data/"
            )
            pr.warn(f"Data directory not found: {data_path}")
            sys.exit(1)
        pr.info(f"Data directory: {data_path}")

    # ── Stage 2: Load model ───────────────────────────────────────────────
    with pr.stage(f"Loading model ({args.arch}, {args.num_classes} classes)"):
        logger.info(f"Loading {args.arch} (num_classes={args.num_classes}) ...")
        model = load_model(
            arch=args.arch,
            num_classes=args.num_classes,
            pretrained=(args.checkpoint is None),
            checkpoint_path=args.checkpoint,
            device=args.device,
        )
        pr.info(f"checkpoint: {args.checkpoint or 'ImageNet pretrained'}")

    # ── Stage 3: Load dataset ─────────────────────────────────────────────
    with pr.stage(f"Loading ISIC2019 (max={args.max_samples})"):
        logger.info(f"Loading ISIC2019 from {data_path} ...")
        try:
            images, labels = load_isic2019(
                root=str(data_path),
                max_samples=args.max_samples,
            )
        except Exception as e:
            logger.error(f"Failed to load ISIC2019: {e}")
            pr.warn(f"Failed to load ISIC2019: {e}")
            sys.exit(1)

        preprocess = get_isic2019_transform(train=False)
        logger.info(f"{len(images)} images loaded.")
        pr.info(f"{len(images)} images loaded  |  {args.num_classes} classes")

    # ── Stage 4: Compute scores ───────────────────────────────────────────
    with pr.stage("Computing uncertainty & interpretability scores") as s:
        registry = MRRegistry(use_defaults=True)
        mrs = registry.get_all()
        pr.info(f"{len(mrs)} metamorphic relations registered")
        u_scorer = UncertaintyScorer(model, device=args.device)

        logger.info("Computing uncertainty scores ...")
        s.substep("U-scoring (uncertainty) …")
        t0 = time.time()
        u_scores = u_scorer.score_batch(images, mrs, preprocess, verbose=True)

        i_scores = np.zeros(len(images))
        if not args.no_gradcam and args.arch in GRADCAM_TARGET_LAYERS:
            from base_paper.scoring.interpretability import InterpretabilityScorer
            target_layer = GRADCAM_TARGET_LAYERS[args.arch](model)
            i_scorer = InterpretabilityScorer(model, target_layer, device=args.device)
            logger.info("Computing interpretability scores ...")
            s.substep("I-scoring (Grad-CAM drift) …")
            i_scores = i_scorer.score_batch(images, mrs, preprocess, verbose=True)
        else:
            pr.info("Grad-CAM disabled — I-scores set to 0")

        elapsed = time.time() - t0
        pr.info(f"Scoring complete in {elapsed:.1f}s")

    # ── Stage 5: Rank, evaluate, and save ─────────────────────────────────
    with pr.stage("Ranking, evaluating (APFD / RAUC) and saving results"):
        from scipy.stats import rankdata
        combined = rankdata(u_scores) + rankdata(i_scores)
        priority_order = list(np.argsort(-combined))

        import torch
        model.eval()
        fault_labels = []
        with torch.no_grad():
            for img, true_label in zip(images, labels):
                t = preprocess(img).unsqueeze(0).to(args.device)
                pred = int(model(t).argmax(dim=1).item())
                fault_labels.append(pred != true_label)

        apfd = compute_apfd(priority_order, fault_labels)
        rauc = compute_rauc(priority_order, fault_labels)

        print(f"\n{'='*50}")
        print(f"  ISIC2019 Experiment — {args.arch}")
        print(f"{'='*50}")
        print(f"  Samples  : {len(images)}")
        print(f"  Faults   : {sum(fault_labels)}")
        print(f"  APFD     : {apfd:.4f}")
        print(f"  RAUC     : {rauc:.4f}")
        print(f"  Runtime  : {elapsed:.1f}s")
        print(f"{'='*50}\n")

        pr.result("APFD", f"{apfd:.4f}")
        pr.result("RAUC", f"{rauc:.4f}")
        pr.result("Faults", f"{sum(fault_labels)}/{len(images)}")

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results = {
            "dataset": "isic2019", "arch": args.arch,
            "num_samples": len(images), "num_faults": int(sum(fault_labels)),
            "apfd": apfd, "rauc": rauc, "runtime_seconds": elapsed,
            "priority_order": priority_order,
        }
        out_file = out_dir / "isic2019_results.json"
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2, default=float)
        logger.info(f"Results saved → {out_file}")
        pr.info(f"Results → {out_file}")

    pr.finish(f"ISIC2019 / {args.arch}")
    sys.exit(0)


if __name__ == "__main__":
    main()
