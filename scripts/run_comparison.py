"""
Full Comparison Experiment Runner
===================================
Runs CUI-MTP against all 6 oracle-free baselines, computes APFD/RAUC
across multiple Top-N budget levels, and performs Wilcoxon significance tests.
Reproduces the paper's Table 1 / Fig. 2 comparison results.

Usage:
    # With task-trained checkpoint (recommended for paper results):
    python -m scripts.run_comparison --dataset cifar10 --arch resnet18 --use-checkpoint --n-runs 10

    # First generate a checkpoint if you don't have one:
    python -m scripts.train_checkpoint --dataset cifar10 --arch resnet18

    # Quick run without checkpoint (results won't match paper):
    python -m scripts.run_comparison --dataset cifar10 --arch resnet18 --n-runs 5

    # With existing checkpoint file:
    python -m scripts.run_comparison --dataset cifar10 --arch resnet18 \\
        --checkpoint checkpoints/resnet18_cifar10.pth --n-runs 10

    # Enable disk score caching (speeds up repeated runs on same model+dataset):
    python -m scripts.run_comparison --dataset cifar10 --arch resnet18 --use-cache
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
    from models.loaders import load_model, resolve_checkpoint
    from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
    from datasets.fmnist_loader import load_fmnist, get_fmnist_transform
    from base_paper.baselines import get_all_baselines, BASELINES
    from base_paper.evaluation.metrics import compute_apfd, compute_rauc
    from base_paper.evaluation.stats import (
        compare_all_baselines, print_significance_table,
        multi_run_summary, print_multi_run_summary,
    )
    from base_paper.evaluation.visualizer import Visualizer, EvaluationResult
    from core.prioritization import CUIMTPPrioritizer
    from core.score_cache import ScoreCache
    from core.progress import ProgressReporter

    pr = ProgressReporter(total_stages=5, command="run-comparison", verbose=args.verbose)
    pr.start()

    # ── Warn if no checkpoint ──────────────────────────────────────────────
    if not args.use_checkpoint and args.checkpoint is None:
        pr.warn(
            "No task-trained checkpoint specified. Using ImageNet-pretrained "
            f"weights — results will NOT reproduce paper. "
            f"Run: python -m scripts.train_checkpoint --dataset {args.dataset} --arch {args.arch} "
            "then add --use-checkpoint."
        )

    # ── Stage 1: Load dataset ─────────────────────────────────────────────
    with pr.stage(f"Loading dataset ({args.dataset}, max={args.max_samples})"):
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
        pr.info(f"{len(images)} images loaded  |  {num_classes} classes")

    if args.n_runs < 10:
        pr.warn(
            f"--n-runs={args.n_runs} is low. Wilcoxon tests have very low power "
            "with n<10. The paper used 30 runs."
        )

    # ── Stage 2: Load model ───────────────────────────────────────────────
    with pr.stage(f"Loading model ({args.arch})"):
        logger.info(f"Loading {args.arch}...")
        checkpoint_path = args.checkpoint
        if args.use_checkpoint and checkpoint_path is None:
            checkpoint_path = resolve_checkpoint(args.arch, args.dataset)

        model = load_model(
            args.arch, num_classes=num_classes, pretrained=True,
            checkpoint_path=checkpoint_path,
            device=args.device,
        )
        pr.info(f"checkpoint: {checkpoint_path or 'ImageNet pretrained'}")

    # ── Stage 3: Initialise score cache ──────────────────────────────────
    with pr.stage("Initialising score cache"):
        # Cache is DISABLED by default; pass --use-cache to enable.
        cache_enabled = args.use_cache
        cache = ScoreCache(
            cache_dir=str(Path(args.output_dir) / ".score_cache"),
            model=model,
            enabled=cache_enabled,
        )
        if cache_enabled:
            pr.info(f"Score cache ENABLED — {cache}")
        else:
            pr.info("Score cache DISABLED — all scores will be freshly computed each run")
        logger.info(f"Score cache: {cache}")

    # ── Stage 4: Multi-run experiment ─────────────────────────────────────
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

    pr.info(f"Calibration set: {len(cal_images)} images  |  Test set: {len(test_images)} images")

    rng = np.random.default_rng(seed=42)

    with pr.stage(f"Multi-run experiment ({args.n_runs} runs)", total_steps=args.n_runs) as s:
        for run in range(args.n_runs):
            s.step(f"Run {run + 1}/{args.n_runs} — shuffling test set and scoring")
            logger.info(f"\n── Run {run + 1} / {args.n_runs} ──────────────────────")

            # Shuffle test set for run variability
            perm = rng.permutation(len(test_images))
            run_images = [test_images[i] for i in perm]
            run_labels = [test_labels[i] for i in perm]

            # ── CUI-MTP ───────────────────────────────────────────────────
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
                score_cache=cache,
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
            s.substep(f"CUI-MTP  APFD={apfd:.4f}  RAUC={rauc:.4f}")

            # ── Baselines ─────────────────────────────────────────────────
            for bl in _baseline_instances:
                bl_ranked = bl.prioritize(run_images, preprocess, run_labels)
                bl_fault_labels = [False] * len(run_images)
                for item in bl_ranked:
                    tid = item["test_id"]
                    bl_fault_labels[tid] = bool(item.get("is_fault", False))
                bl_order = [item["test_id"] for item in bl_ranked]
                bl_apfd = compute_apfd(bl_order, bl_fault_labels)
                bl_rauc = compute_rauc(bl_order, bl_fault_labels)
                all_apfd[bl.name].append(bl_apfd)
                all_rauc[bl.name].append(bl_rauc)
                logger.info(f"  {bl.name:<15}: APFD={bl_apfd:.4f} RAUC={bl_rauc:.4f}")

    # ── Stage 5: Summarise and save ───────────────────────────────────────
    with pr.stage("Computing statistics and saving results"):
        apfd_summary = multi_run_summary(all_apfd, "APFD")
        rauc_summary = multi_run_summary(all_rauc, "RAUC")
        print_multi_run_summary(apfd_summary, "APFD")
        print_multi_run_summary(rauc_summary, "RAUC")

        if args.n_runs >= 2:
            baseline_apfd = {k: v for k, v in all_apfd.items() if k != "CUI-MTP"}
            sig_results = compare_all_baselines(all_apfd["CUI-MTP"], baseline_apfd, "APFD")
            print_significance_table(sig_results)
        else:
            logger.warning("Need >= 2 runs for significance tests.")

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        output = {
            "dataset": args.dataset, "arch": args.arch,
            "checkpoint": checkpoint_path,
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
        pr.info(f"Results → {out_path}")

        # Persist score cache (only writes if enabled and dirty)
        if cache_enabled:
            cache.save()

    pr.finish(f"results/{args.dataset}_{args.arch}")


def main():
    parser = argparse.ArgumentParser(
        description="CUI-MTP vs Baselines Comparison Experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=["cifar10", "fmnist"], default="cifar10")
    parser.add_argument(
        "--arch",
        choices=["resnet18", "resnet50", "convnext_base", "efficientnet_b0"],
        default="resnet18"
    )
    parser.add_argument("--checkpoint", default=None,
                        help="Explicit checkpoint path (.pth). Takes precedence over --use-checkpoint.")
    parser.add_argument("--use-checkpoint", action="store_true",
                        help="Auto-load task-trained checkpoint from registry for the given arch+dataset. "
                             "Requires a checkpoint trained via scripts/train_checkpoint.py.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--max-samples", type=int, default=300,
                        help="Max test images. Use None/0 for full test set when using a checkpoint.")
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-runs", type=int, default=10,
                        help="Independent runs for statistical testing. Paper used 30.")
    parser.add_argument("--n-bo-iters", type=int, default=15)
    parser.add_argument("--cui-mode", choices=["full", "class", "arm", "static"],
                        default="full")
    parser.add_argument("--output-dir", default="results/comparison")
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument(
        "--use-cache", action="store_true",
        help=(
            "Enable disk-based score caching. When enabled, (u_score, i_score) "
            "pairs are persisted and reused on subsequent runs with the same "
            "model+dataset — useful for rapid iteration but skips fresh computation. "
            "Disabled by default so every run produces independently computed scores."
        ),
    )
    parser.add_argument(
        "--no-verbose", dest="verbose", action="store_false",
        help="Suppress stage-level progress output (only logger output remains).",
    )
    parser.set_defaults(verbose=True)
    args = parser.parse_args()
    run_comparison(args)


if __name__ == "__main__":
    main()
