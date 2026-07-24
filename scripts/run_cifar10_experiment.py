#!/usr/bin/env python3
"""
scripts/run_cifar10_experiment.py
===================================
Full CIFAR-10 experiment: loads model, runs UI-SumRank prioritization,
evaluates APFD/RAUC, and saves results.

Entry point: run-cifar10  (declared in setup.py)

Usage:
    python -m scripts.run_cifar10_experiment
    run-cifar10 --arch resnet18 --max-samples 500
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
logger = logging.getLogger("run_cifar10")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run-cifar10",
        description="CIFAR-10 UI-SumRank Experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--arch", default="resnet18",
                   choices=["resnet18", "efficientnet_b0", "vgg16"])
    p.add_argument("--checkpoint", default=None,
                   help="Path to fine-tuned checkpoint (.pth)")
    p.add_argument("--max-samples", type=int, default=500)
    p.add_argument("--device", default="cpu")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="UI score weight (0=I-only, 1=U-only)")
    p.add_argument("--output-dir", default="results/cifar10")
    p.add_argument("--no-gradcam", action="store_true",
                   help="Use uncertainty-only scoring (faster)")
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        import torch
        from models.loaders import load_model
        from datasets.cifar10_loader import (
            CIFAR10_CLASSES, load_cifar10, get_cifar10_transform,
        )
        from base_paper.metamorphic_relations.registry import MRRegistry
        from base_paper.scoring.uncertainty import UncertaintyScorer
        from base_paper.evaluation.metrics import compute_apfd, compute_rauc
        from circuit_breaker.adapters.torchvision_adapter import GRADCAM_TARGET_LAYERS
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        sys.exit(1)

    # 1. Model
    logger.info(f"Loading {args.arch} ...")
    model = load_model(
        arch=args.arch,
        num_classes=10,
        pretrained=(args.checkpoint is None),
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    # 2. Dataset
    logger.info(f"Loading CIFAR-10 (max={args.max_samples}) ...")
    images, labels = load_cifar10(root="./data", split="test",
                                  max_samples=args.max_samples, download=True)
    preprocess = get_cifar10_transform(train=False)
    logger.info(f"{len(images)} images loaded.")

    # 3. Scoring
    registry = MRRegistry(use_defaults=True)
    mrs = registry.get_all()
    u_scorer = UncertaintyScorer(model, device=args.device)

    logger.info("Computing uncertainty scores ...")
    t0 = time.time()
    u_scores = u_scorer.score_batch(images, mrs, preprocess, verbose=True)

    i_scores = np.zeros(len(images))
    if not args.no_gradcam and args.arch in GRADCAM_TARGET_LAYERS:
        from base_paper.scoring.interpretability import InterpretabilityScorer
        target_layer = GRADCAM_TARGET_LAYERS[args.arch](model)
        i_scorer = InterpretabilityScorer(model, target_layer, device=args.device)
        logger.info("Computing interpretability scores ...")
        i_scores = i_scorer.score_batch(images, mrs, preprocess, verbose=True)

    elapsed = time.time() - t0

    # 4. CUI scoring + ranking
    from scipy.stats import rankdata
    u_ranks = rankdata(u_scores, method="average")
    i_ranks = rankdata(i_scores, method="average")
    combined = u_ranks + i_ranks
    priority_order = list(np.argsort(-combined))  # descending

    # 5. Evaluate
    import torch
    model.eval()
    fault_labels = []
    with torch.no_grad():
        for img in images:
            t = preprocess(img).unsqueeze(0).to(args.device)
            pred = int(model(t).argmax(dim=1).item())
            fault_labels.append(pred != labels[images.index(img)])

    apfd = compute_apfd(priority_order, fault_labels)
    rauc = compute_rauc(priority_order, fault_labels)

    print(f"\n{'='*50}")
    print(f"  CIFAR-10 Experiment — {args.arch}")
    print(f"{'='*50}")
    print(f"  Samples  : {len(images)}")
    print(f"  Faults   : {sum(fault_labels)}")
    print(f"  APFD     : {apfd:.4f}")
    print(f"  RAUC     : {rauc:.4f}")
    print(f"  Runtime  : {elapsed:.1f}s")
    print(f"{'='*50}\n")

    # 6. Save results
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "dataset": "cifar10", "arch": args.arch,
        "num_samples": len(images), "num_faults": int(sum(fault_labels)),
        "apfd": apfd, "rauc": rauc, "runtime_seconds": elapsed,
        "priority_order": priority_order,
    }
    out_file = out_dir / "cifar10_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=float)
    logger.info(f"Results saved → {out_file}")
    sys.exit(0)


if __name__ == "__main__":
    main()
