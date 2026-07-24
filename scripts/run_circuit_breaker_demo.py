#!/usr/bin/env python3
"""
scripts/run_circuit_breaker_demo.py
=====================================
Demonstrates the Metamorphic Circuit Breaker on CIFAR-10 with a ResNet-18.
Runs inference on a test sample and shows the circuit breaker in action:
- Calibrates thresholds on clean data
- Runs predictions and shows state transitions
- Prints statistics at the end

Entry point: run-circuit-breaker  (declared in setup.py)

Usage:
    python -m scripts.run_circuit_breaker_demo
    run-circuit-breaker --arch resnet18 --max-samples 100
"""

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("circuit_breaker_demo")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run-circuit-breaker",
        description="Metamorphic Circuit Breaker Demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--arch", default="resnet18",
                   choices=["resnet18", "efficientnet_b0", "vgg16"])
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--max-samples", type=int, default=100,
                   help="Number of test images to run through the gate.")
    p.add_argument("--calibration-samples", type=int, default=200,
                   help="Number of calibration images.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--consecutive-failures", type=int, default=3,
                   help="Brittle predictions in a row to trip the circuit.")
    p.add_argument("--timeout", type=float, default=30.0,
                   help="OPEN timeout in seconds before HALF-OPEN probe.")
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from models.loaders import load_model
        from datasets.cifar10_loader import (
            CIFAR10_CLASSES, load_cifar10, get_cifar10_transform,
        )
        from circuit_breaker.runtime.inference_gate import InferenceGate
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        sys.exit(1)

    # 1. Load model
    logger.info(f"Loading {args.arch} ...")
    model = load_model(
        arch=args.arch, num_classes=10,
        pretrained=(args.checkpoint is None),
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    # 2. Load datasets
    total_needed = args.calibration_samples + args.max_samples
    logger.info(f"Loading CIFAR-10 ({total_needed} images) ...")
    all_images, all_labels = load_cifar10(
        root="./data", split="test",
        max_samples=total_needed, download=True,
    )
    preprocess = get_cifar10_transform(train=False)

    cal_images = all_images[: args.calibration_samples]
    test_images = all_images[args.calibration_samples: args.calibration_samples + args.max_samples]
    test_labels = all_labels[args.calibration_samples: args.calibration_samples + args.max_samples]

    logger.info(f"Calibration: {len(cal_images)} | Test: {len(test_images)}")

    # 3. Build InferenceGate
    def on_blocked(image, reason):
        logger.warning(f"  ⚠️  Prediction BLOCKED: {reason}")

    gate = InferenceGate(
        model=model,
        preprocess_transform=preprocess,
        device=args.device,
        open_timeout_seconds=args.timeout,
        consecutive_failures_to_open=args.consecutive_failures,
        on_blocked=on_blocked,
    )

    # 4. Calibrate
    logger.info("Calibrating thresholds ...")
    gate.calibrate(cal_images, verbose=True)

    # 5. Run inference
    logger.info(f"Running {len(test_images)} predictions through the circuit breaker ...")
    print(f"\n{'='*65}")
    print(f"  {'#':<5} {'State':<12} {'Class':<14} {'Conf':<8} {'Score':<8} {'Label'}")
    print(f"  {'-'*65}")

    correct = 0
    blocked = 0
    for i, (img, true_label) in enumerate(zip(test_images, test_labels)):
        result = gate(img)
        state = result.circuit_state.name
        if result.is_blocked:
            blocked += 1
            cls_name = "BLOCKED"
            conf_str = "—"
        else:
            cls_name = CIFAR10_CLASSES[result.prediction]
            conf_str = f"{result.confidence:.2%}"
            if result.prediction == true_label:
                correct += 1

        score_str = f"{result.brittleness_score:.3f}" if result.brittleness_score != float("inf") else "∞"

        print(
            f"  {i+1:<5} {state:<12} {cls_name:<14} "
            f"{conf_str:<8} {score_str:<8} {result.reliability_label}"
        )

    # 6. Statistics
    stats = gate.get_statistics()
    print(f"\n{'='*65}")
    print(f"  CIRCUIT BREAKER STATISTICS")
    print(f"{'='*65}")
    print(f"  Final state         : {stats['current_state']}")
    print(f"  Total predictions   : {stats['total_predictions']}")
    print(f"  Blocked predictions : {stats['blocked_predictions']} ({stats['block_rate']:.1%})")
    print(f"  Pass-through        : {stats['pass_through_predictions']}")
    print(f"  Mean brittleness    : {stats['mean_brittleness_score']:.4f}")
    print(f"  Max brittleness     : {stats['max_brittleness_score']:.4f}")
    print(f"  State change events : {stats['state_change_events']}")
    print(f"  OPEN trips          : {len(stats['trip_events'])}")
    if len(test_images) - blocked > 0:
        acc = correct / (len(test_images) - blocked)
        print(f"  Accuracy (non-blocked): {acc:.1%}")
    print(f"{'='*65}\n")

    sys.exit(0)


if __name__ == "__main__":
    main()
