# MetamorphicCircuitBreaker — Project Guide

## What This Project Does

**MetamorphicCircuitBreaker** is a research implementation combining two ideas:

### 1. Base Paper — CUI-MTP (Test Case Prioritization)
The **Class-adaptive Uncertainty-Interpretability Metamorphic Test Case Prioritization** (CUI-MTP) framework ranks a test suite of images in order of how likely each image is to expose a bug in a vision model — *without needing ground-truth labels*.

It does this by:
- Applying **8 metamorphic transformations** (rotations, flips, blur, noise, etc.) to each image
- Measuring how much the model's **confidence distribution shifts** (JSD uncertainty score)
- Measuring how much the model's **attention map shifts** via Grad-CAM (interpretability drift score)
- Combining both into a **CUI score** and normalizing per-class (so harder classes don't dominate)
- Ranking the test suite — highest-risk images tested first

### 2. Extension — Metamorphic Circuit Breaker (Runtime Reliability)
Adapts the classic software engineering **Circuit Breaker** pattern to protect deployed vision models. It wraps any PyTorch model and intercepts every prediction:

```
Every image prediction →
    Score brittleness (fast MR subset) →
        CLOSED: normal, pass through
        OPEN  : circuit tripped, block prediction, alert downstream
        HALF-OPEN: probing recovery, allow limited predictions
```

If a model is repeatedly brittle (scores above the calibrated threshold), the circuit **trips OPEN** and blocks unreliable predictions from reaching downstream systems.

---

## Architecture Overview

```
MetamorphicCircuitBreaker/
│
├── base_paper/                  ← Base paper implementation (CUI-MTP)
│   ├── metamorphic_relations/   ← 8 MR transforms (geometric + photometric)
│   │   ├── base_mr.py           ← Abstract base class
│   │   ├── geometric.py         ← MR1 Rotation, MR2 HFlip, MR3 Zoom
│   │   ├── photometric.py       ← MR4–MR8 (brightness, noise, blur, etc.)
│   │   └── registry.py          ← Central MR registry
│   ├── scoring/
│   │   ├── uncertainty.py       ← JSD uncertainty scorer
│   │   ├── interpretability.py  ← Grad-CAM drift scorer
│   │   └── ui_sumrank.py        ← Combined UI-SumRank scorer
│   └── evaluation/
│       ├── metrics.py           ← APFD, RAUC metrics
│       └── visualizer.py        ← Fault detection curve plots
│
├── circuit_breaker/             ← Runtime circuit breaker (extension)
│   ├── core/
│   │   ├── circuit_breaker.py   ← State machine (CLOSED/OPEN/HALF-OPEN)
│   │   ├── states.py            ← CircuitState enum
│   │   └── threshold_manager.py ← Per-class adaptive thresholds
│   ├── detectors/
│   │   └── brittleness_detector.py ← Fast runtime brittleness scorer
│   ├── adapters/
│   │   ├── model_wrapper.py     ← Model-agnostic wrapper
│   │   └── torchvision_adapter.py ← ResNet/EfficientNet/VGG support
│   └── runtime/
│       └── inference_gate.py    ← High-level entry point for deployment
│
├── core/                        ← High-level pipeline utilities
│   ├── transformations.py       ← MR wrappers, TransformPipeline
│   ├── uncertainty.py           ← CUIUncertaintyScorer + helpers
│   ├── interpretability.py      ← CUIInterpretabilityScorer + helpers
│   └── prioritization.py        ← CUIMTPPrioritizer (main algorithm)
│
├── models/                      ← Model loaders (ResNet18, EfficientNet, VGG16)
├── datasets/                    ← Dataset loaders (CIFAR-10, ISIC2019, custom)
├── configs/                     ← YAML experiment configs
├── scripts/                     ← Experiment runner CLI scripts
├── tests/                       ← Pytest test suite (44 tests)
│
├── prioritize_suite.py          ← Main CLI: run CUI-MTP prioritization
└── requirements.txt             ← All dependencies
```

---

## Setup

### Prerequisites
- Python **3.9 – 3.12**
- pip

### 1. Clone and enter the project

```bash
git clone https://github.com/Aparna2116/MetamorphicTestingCircuitBreaker
cd MetamorphicCircuitBreaker
```

### 2. Create and activate a virtual environment

```bash
# Create venv
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate (Windows CMD)
.venv\Scripts\activate.bat

# Activate (Linux / macOS)
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on GPU**: The project defaults to `cpu`. To use a GPU, pass `--device cuda` to any CLI command. Make sure you have a CUDA-compatible PyTorch installed.

### 4. (Optional) Install the package in editable mode

```bash
pip install -e .
```

This registers the `run-cifar10`, `run-isic2019`, and `run-circuit-breaker` CLI commands.

---

## Running the Tests

```bash
python -m pytest tests/ -v
```

Expected output: **44 passed** in ~4 seconds.

To run a specific test file:

```bash
python -m pytest tests/test_circuit_breaker.py -v
python -m pytest tests/test_metamorphic_relations.py -v
python -m pytest tests/test_scoring.py -v
```

To run with coverage:

```bash
python -m pytest tests/ --cov=circuit_breaker --cov=base_paper --cov=core --cov-report=term-missing
```

---

## Running the Project

### Option A — Test Case Prioritization (CUI-MTP)

Ranks a set of CIFAR-10 test images by fault likelihood using the CUI-MTP algorithm.

```bash
# Basic run — downloads CIFAR-10 automatically (first run only)
python prioritize_suite.py --dataset cifar10 --arch resnet18 --max-samples 200

# Faster — skip Grad-CAM (uncertainty-only scoring)
python prioritize_suite.py --dataset cifar10 --no-gradcam --max-samples 500

# With a fine-tuned checkpoint
python prioritize_suite.py --dataset cifar10 --arch resnet18 \
    --checkpoint path/to/model.pth --max-samples 500

# On GPU
python prioritize_suite.py --dataset cifar10 --device cuda --max-samples 1000
```

**Output:**
- Ranked table of top-K most suspicious test cases printed to terminal
- APFD and RAUC scores
- `results/cifar10/prioritization_results.json` — full ranked suite
- `results/cifar10/prioritization_summary.csv` — compact CSV

```
============================================================
  CUI-MTP Prioritization Results — CIFAR10
============================================================
  Total test cases : 200
  Total faults     : 34 (17.0%)
  APFD             : 0.7831
  RAUC             : 0.6204
  Runtime          : 42.3s

  Top-20 Priority Test Cases:
  Rank   TestID   AdaptScore   CUIScore   Class        Fault?
  ------------------------------------------------------------
  1      87       3.4201       0.8812     cat          ✗ FAULT
  2      12       3.1048       0.7921     dog          ✗ FAULT
  ...
```

---

### Option B — Circuit Breaker Demo

Demonstrates the runtime circuit breaker intercepting live predictions on CIFAR-10.

```bash
# Run with default settings (calibrates on 200 samples, tests on 100)
python -m scripts.run_circuit_breaker_demo

# Adjust calibration size and test size
python -m scripts.run_circuit_breaker_demo \
    --calibration-samples 300 \
    --max-samples 50 \
    --consecutive-failures 3 \
    --timeout 30

# With GPU
python -m scripts.run_circuit_breaker_demo --device cuda
```

*(If installed via `pip install -e .`:)*

```bash
run-circuit-breaker --max-samples 50
```

**Output:** Live per-prediction table showing circuit state, confidence, and reliability label, followed by a statistics summary:

```
=================================================================
  #     State        Class          Conf     Score    Label
  -----------------------------------------------------------------
  1     CLOSED       automobile     0.91     0.042    RELIABLE
  2     CLOSED       cat            0.64     0.198    RELIABLE
  3     CLOSED       cat            0.51     0.421    MARGINAL (near threshold)
  4     OPEN         BLOCKED        —        ∞        UNRELIABLE (blocked)
  ...
=================================================================
  CIRCUIT BREAKER STATISTICS
=================================================================
  Final state         : CLOSED
  Blocked predictions : 4 (8.0%)
  Mean brittleness    : 0.2341
  OPEN trips          : 1
```

---

### Option C — CIFAR-10 Experiment Script

Full experiment producing evaluation metrics, similar to the base paper evaluation:

```bash
python -m scripts.run_cifar10_experiment --max-samples 500

# Without Grad-CAM (faster, uncertainty-only)
python -m scripts.run_cifar10_experiment --max-samples 500 --no-gradcam

# If installed via pip
run-cifar10 --max-samples 500
```

Results saved to `results/cifar10/cifar10_results.json`.

---

### Option D — ISIC 2019 Experiment

Requires downloading the ISIC 2019 dataset manually from [challenge.isic-archive.com](https://challenge.isic-archive.com/data/).

```bash
python -m scripts.run_isic2019_experiment \
    --data-dir /path/to/isic2019 \
    --arch resnet18 \
    --num-classes 8 \
    --max-samples 300

# If installed via pip
run-isic2019 --data-dir /path/to/isic2019
```

---

### Option E — Use the Circuit Breaker in Your Own Code

```python
from models.loaders import load_model
from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
from circuit_breaker.runtime.inference_gate import InferenceGate

# Load model
model = load_model("resnet18", num_classes=10, pretrained=True, device="cpu")
preprocess = get_cifar10_transform(train=False)

# Load calibration images
cal_images, _ = load_cifar10(root="./data", split="test", max_samples=200)

# Build and calibrate the gate
gate = InferenceGate(
    model=model,
    preprocess_transform=preprocess,
    device="cpu",
    consecutive_failures_to_open=3,
    open_timeout_seconds=60.0,
)
gate.calibrate(cal_images)  # One-time setup

# Use at inference time (replace your model.predict() calls)
from PIL import Image
image = Image.open("your_image.jpg")

result = gate(image)

if result.is_blocked:
    print("⚠️  Prediction unreliable — defer to human review")
else:
    print(f"Class: {result.prediction}, Confidence: {result.confidence:.2%}")
    print(f"Reliability: {result.reliability_label}")
```

---

### Option F — Use the Prioritizer in Your Own Code

```python
import torch
from models.loaders import load_model
from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
from core.prioritization import CUIMTPPrioritizer

model = load_model("resnet18", num_classes=10, pretrained=True)
preprocess = get_cifar10_transform(train=False)

images, labels = load_cifar10(root="./data", split="test", max_samples=100)
tensors = [preprocess(img).unsqueeze(0) for img in images]

# Uncertainty-only mode (fast, no Grad-CAM needed)
prioritizer = CUIMTPPrioritizer(model=model, cam_extractor=None, alpha=0.5)

def rotate_transform(tensor):
    import torchvision.transforms.functional as TF
    return TF.rotate(tensor, angle=15)

ranked = prioritizer.prioritize_test_suite(tensors, rotate_transform)

for item in ranked[:10]:
    print(f"TestID {item['test_id']:3d} | Score: {item['adaptive_priority_score']:.4f}")
```

---

## Configuration Files

YAML configs for experiments are in `configs/`:

| File | Purpose |
|------|---------|
| `configs/circuit_breaker.yaml` | Circuit breaker thresholds, timeouts, fast MRs |
| `configs/cifar10.yaml` | CIFAR-10 experiment settings |
| `configs/isic2019.yaml` | ISIC2019 experiment settings |
| `configs/base_experiment.yaml` | Shared defaults for all experiments |

---

## The 8 Metamorphic Relations

| MR | Name | Transformation | Label-Preserving |
|----|------|----------------|-----------------|
| MR1 | Rotation | Rotate ±15° | ✅ Yes |
| MR2 | HorizontalFlip | Mirror left-right | ✅ Yes |
| MR3 | Zoom | Center crop + resize (80%) | ✅ Yes |
| MR4 | Brightness | Brightness ×1.5, Contrast ×1.2 | ✅ Yes |
| MR5 | GaussianNoise | Additive noise σ=0.05 | ✅ Yes |
| MR6 | GaussianBlur | Gaussian blur radius=2 | ✅ Yes |
| MR7 | Sharpening | Unsharp mask ×2.0 | ✅ Yes |
| MR8 | Saturation | Saturation ×0.5 | ✅ Yes |

---

## Key Metrics

| Metric | Description | Ideal |
|--------|-------------|-------|
| **APFD** | Average Percentage of Faults Detected — how quickly faults are found | Higher = better (max 1.0) |
| **RAUC** | Rank-based Area Under Curve — area under fault detection curve | Higher = better (max 1.0) |
| **Brittleness Score** | JSD uncertainty from MR scoring (0=robust, 1=brittle) | Lower = more reliable |
| **Block Rate** | Fraction of predictions the circuit blocked | Context-dependent |

---

## Troubleshooting

### `ModuleNotFoundError`
Make sure your virtual environment is activated and dependencies are installed:
```bash
.venv\Scripts\Activate.ps1   # Windows
pip install -r requirements.txt
```

### CIFAR-10 won't download
Check your internet connection. The dataset (~170 MB) is downloaded to `./data/` automatically. To use a pre-downloaded copy:
```bash
python prioritize_suite.py --dataset cifar10 --max-samples 100
# Data is saved to ./data/cifar-10-batches-py/
```

### Out of memory on CPU
Reduce `--max-samples` or use `--no-gradcam` to skip the memory-intensive Grad-CAM scoring.

### `CUDA error` / GPU issues
Pass `--device cpu` to force CPU execution.
