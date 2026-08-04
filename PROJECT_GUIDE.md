# MetamorphicCircuitBreaker — Project Guide

> **Paper:** *"Class-adaptive oracle-free metamorphic test case prioritization framework for vision-based deep neural networks"*
> Junhan Li, Radziah Mohamad, Johanna Ahmad — *Scientific Reports* Vol. 16, April 2026
> DOI: [10.1038/s41598-026-49010-3](https://www.nature.com/articles/s41598-026-49010-3)

---

## Table of Contents
1. [What This Project Does](#what-this-project-does)
2. [Architecture Overview](#architecture-overview)
3. [Setup](#setup)
4. [Running the Tests](#running-the-tests)
5. [Running the Project — All Commands](#running-the-project--all-commands)
   - [A. Test Case Prioritization (CUI-MTP)](#a-test-case-prioritization-cui-mtp)
   - [B. CUI-MTP vs All Baselines (Paper Comparison)](#b-cui-mtp-vs-all-baselines-paper-comparison)
   - [C. Ablation Study](#c-ablation-study)
   - [D. Circuit Breaker Demo](#d-circuit-breaker-demo)
   - [E. CIFAR-10 Experiment Script](#e-cifar-10-experiment-script)
   - [F. ISIC 2019 Experiment](#f-isic-2019-experiment)
   - [G. API Usage in Your Own Code](#g-api-usage-in-your-own-code)
6. [The 8 Metamorphic Relations](#the-8-metamorphic-relations)
7. [Key Metrics](#key-metrics)
8. [Troubleshooting](#troubleshooting)

---

## What This Project Does

### Base Paper — CUI-MTP (Test Case Prioritization)

When you have a trained vision model and a large test image dataset, you cannot afford to run every test. **CUI-MTP** answers: *"Given a limited budget, which images should you test first to find the most failures?"*

It does this **without ground-truth labels** (oracle-free) by:

1. **Applying 8 metamorphic transformations** (rotations, flips, zoom, noise, blur, etc.) to each image — transformations that *shouldn't* change the model's decision if it is robust
2. **Measuring predictive uncertainty** — how much the model's confidence distribution changes after a transformation (JSD score)
3. **Measuring interpretability drift** — how much the model's internal attention (Grad-CAM heatmap) shifts after a transformation (cosine dissimilarity)
4. **Learning per-class fusion weights** (α per class) using **multi-objective Bayesian optimization with EHVI** — different classes have different MR sensitivities, so the balance of uncertainty vs. interpretability is optimized per class
5. **Selecting the best MRs per class** via adaptive arm weighting — not all MRs are equally informative for all classes
6. **Ranking** the test suite — highest-risk images first (highest APFD score)

### Extension — Metamorphic Circuit Breaker (Runtime Reliability)

Adapts the classic software engineering **Circuit Breaker** pattern to wrap any deployed PyTorch vision model. Every live prediction is scored for brittleness:

```
CLOSED → model predictions pass through normally
OPEN   → circuit tripped (too many brittle predictions) → block prediction
HALF-OPEN → recovery probe → allow limited predictions to test if model stabilized
```

This prevents unreliable predictions from reaching downstream systems in production.

---

## Architecture Overview

```
MetamorphicCircuitBreaker/
│
├── base_paper/                     ← Paper implementation (CUI-MTP)
│   ├── metamorphic_relations/      ← 8 label-preserving MR transforms
│   │   ├── base_mr.py              ← Abstract base class for all MRs
│   │   ├── geometric.py            ← MR1 Rotation, MR2 HFlip, MR3 Zoom
│   │   ├── photometric.py          ← MR4 Brightness, MR5 Noise, MR6 Blur,
│   │   │                               MR7 Sharpening, MR8 Saturation
│   │   └── registry.py             ← MR registry: register/retrieve by name
│   ├── scoring/
│   │   ├── uncertainty.py          ← JSD-based U-score (batched forward passes)
│   │   ├── interpretability.py     ← Grad-CAM drift I-score (batched per-MR)
│   │   └── ui_sumrank.py           ← UI-SumRank baseline scorer
│   ├── baselines/
│   │   └── baselines.py            ← 6 oracle-free baselines for comparison
│   │                                   (DeepGini, EX2, QUOTE, DistXplore,
│   │                                    SeedPrior, Random)
│   └── evaluation/
│       ├── metrics.py              ← APFD, RAUC computation
│       ├── visualizer.py           ← Fault detection curves, per-class plots
│       └── stats.py                ← Wilcoxon test, Cliff's δ, multi-run summary
│
├── core/                           ← High-level pipeline components
│   ├── prioritization.py           ← CUIMTPPrioritizer — full algorithm
│   │                                   (batched scoring, modes: full/class/arm/static)
│   ├── mr_pool.py                  ← ClassConditionedMRPool — per-class MR arms
│   ├── bayesian_optimizer.py       ← BayesianOptimizer — GP + EHVI
│   ├── score_cache.py              ← Disk-backed score cache (makes repeat runs instant)
│   ├── transformations.py          ← MR wrappers, TransformPipeline
│   ├── uncertainty.py              ← CUIUncertaintyScorer + helpers
│   └── interpretability.py        ← CUIInterpretabilityScorer + helpers
│
├── circuit_breaker/                ← Runtime circuit breaker (extension)
│   ├── core/
│   │   ├── circuit_breaker.py      ← CLOSED/OPEN/HALF-OPEN state machine
│   │   ├── states.py               ← CircuitState enum
│   │   └── threshold_manager.py   ← Per-class adaptive brittleness thresholds
│   ├── detectors/
│   │   └── brittleness_detector.py ← Fast runtime scoring (subset of MRs)
│   ├── adapters/
│   │   ├── model_wrapper.py        ← Model-agnostic wrapper
│   │   └── torchvision_adapter.py  ← ResNet/EfficientNet/ConvNeXt/VGG support
│   └── runtime/
│       └── inference_gate.py       ← High-level entry point for deployment
│
├── models/                         ← Model loaders
│   └── loaders.py                  ← ResNet-18, ResNet-50, ConvNeXt-Base,
│                                       EfficientNet-B0, VGG16 + checkpoint registry
│
├── datasets/                       ← Dataset loaders
│   ├── cifar10_loader.py           ← CIFAR-10 (auto-download)
│   ├── fmnist_loader.py            ← Fashion-MNIST (auto-download)
│   ├── isic2019_loader.py          ← ISIC2019 medical images (manual download)
│   └── custom_loader.py            ← Generic folder-of-images loader
│
├── checkpoints/                    ← Task-trained checkpoints (auto-generated)
│   ├── resnet18_cifar10.pth        ← ~92% CIFAR-10 accuracy
│
├── configs/                        ← YAML experiment configs
├── scripts/                        ← All runnable experiment scripts
│   ├── train_checkpoint.py         ← [NEW] Task-specific model training
│   ├── run_cifar10_experiment.py   ← Quick CIFAR-10 prioritization
│   ├── run_isic2019_experiment.py  ← ISIC2019 medical experiment
│   ├── run_circuit_breaker_demo.py ← Live circuit breaker demonstration
│   ├── run_comparison.py           ← CUI-MTP vs 6 baselines (paper Table 1)
│   ├── run_ablation.py             ← Ablation study (paper Section 3)
│   └── gradcam_visualizer.py       ← Grad-CAM qualitative case studies
│
├── tests/                          ← Pytest suite (49 tests)
│
├── prioritize_suite.py             ← Main CLI entry point
└── requirements.txt
```

---

## Setup

### Prerequisites
- Python **3.9 – 3.12** | pip

### 1. Clone and enter the project

```bash
git clone https://github.com/Aparna2116/MetamorphicTestingCircuitBreaker
cd MetamorphicTestingCircuitBreaker
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat

# Linux / macOS
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Install the package in editable mode

```bash
pip install -e .
```

### 5. (Optional) Install botorch for full EHVI Bayesian optimization

```bash
pip install botorch      # Full GP+EHVI (requires PyTorch >= 2.0)
# OR
pip install scikit-optimize  # Lighter GP surrogate alternative
```

> Without botorch or scikit-optimize, the optimizer falls back to quasi-random Sobol search (still finds good parameters, just less sample-efficient).

---

## Running the Tests

```bash
python -m pytest tests/ -v
```

Expected: **49 passed** in ~4 seconds.

```bash
# Individual test files
python -m pytest tests/test_circuit_breaker.py -v
python -m pytest tests/test_metamorphic_relations.py -v
python -m pytest tests/test_scoring.py -v
python -m pytest tests/test_prioritization.py -v

# With coverage report
python -m pytest tests/ --cov=core --cov=base_paper --cov=circuit_breaker --cov-report=term-missing
```

---

## Running the Project — All Commands

---

### A. Test Case Prioritization (CUI-MTP)

**What it does:** The main algorithm from the paper. Loads CIFAR-10, applies all 8 MRs to each image using **batched forward passes**, computes JSD uncertainty + Grad-CAM drift, learns per-class fusion weights via Bayesian optimization, ranks the test suite, and evaluates using APFD and RAUC.

**What it demonstrates:** The end-to-end CUI-MTP pipeline. You can see which images the model finds most brittle, the APFD gain over random ordering, and the top-K most suspicious test cases printed in a ranked table.

**Paper connection:** This is the complete implementation of the algorithm described in **Sections 2.1–2.5** of the paper. The APFD and RAUC scores correspond to the metrics in **Table 1** and **Fig. 2**.

> **First run:** If no checkpoint exists for the chosen arch+dataset pair, the script
> automatically trains one before proceeding (one-time setup, ~10–20 min on CPU).
> Subsequent runs load the checkpoint instantly.

```bash
# Recommended — auto-resolves checkpoint, trains one if not found
python prioritize_suite.py --dataset cifar10 --arch resnet18 --use-checkpoint --max-samples 500

# Fashion-MNIST
python prioritize_suite.py --dataset fmnist --arch resnet18 --use-checkpoint --max-samples 500

# Faster — skip Grad-CAM (uncertainty-only scoring, no I-score)
python prioritize_suite.py --dataset cifar10 --use-checkpoint --no-gradcam --max-samples 500

# With an explicit checkpoint path
python prioritize_suite.py --dataset cifar10 --arch resnet18 \
    --checkpoint checkpoints/resnet18_cifar10.pth --max-samples 500

# Change fusion weight alpha (0=pure interpretability, 1=pure uncertainty)
python prioritize_suite.py --use-checkpoint --alpha 0.7 --max-samples 200

# On GPU
python prioritize_suite.py --dataset cifar10 --use-checkpoint --device cuda --max-samples 1000

# Show top-30 instead of top-20
python prioritize_suite.py --use-checkpoint --top-k 30 --max-samples 300
```

**Example output:**
```
============================================================
  CUI-MTP Prioritization Results — CIFAR10
  Checkpoint : resnet18_cifar10.pth
============================================================
  Total test cases : 400
  Total faults     : 29 (7.2%)     ← realistic fault rate from trained model
  APFD             : 0.7831    ← Higher than random (0.5) = finds faults early
  RAUC             : 0.6204
  Runtime          : 18.3s         ← 5-10x faster due to batched scoring

  Top-20 Priority Test Cases:
  Rank   TestID   AdaptScore   CUIScore   Class        Fault?
  ------------------------------------------------------------
  1      87       3.4201       0.8812     cat          FAULT
  2      12       3.1048       0.7921     dog          FAULT
  ...
```

**Saved outputs:** `results/cifar10/prioritization_results.json`, `results/cifar10/prioritization_summary.csv`

---

### B. CUI-MTP vs All Baselines (Paper Comparison)

**What it does:** Runs CUI-MTP against all **6 oracle-free baselines** from the paper across multiple independent runs, computes APFD/RAUC for each method, then performs the **Wilcoxon signed-rank test** to assess statistical significance. Uses a **disk-backed score cache** so runs 2+ are near-instant.

**What it demonstrates:** Reproduces the comparative evaluation in the paper. You can directly observe whether CUI-MTP achieves higher APFD than DeepGini, EX2, QUOTE, DistXplore, SeedPrior, and Random ordering — and whether the improvement is statistically significant at p < 0.01.

**Paper connection:** Reproduces **Table 1** and **Fig. 2** results. The six baselines match exactly those evaluated in the paper's Section 3 "Experimental Setup":
- **DeepGini** (Shen et al., 2019) — Gini impurity of softmax output
- **EX2** (Ye et al., 2022) — entropy + confidence exploitation
- **QUOTE** (Chen et al., 2023) — entropy + distribution diversity
- **DistXplore** (Wang et al., 2023) — feature-space distance from training distribution
- **SeedPrior** (Zhi et al., 2023) — top-2 confidence gap
- **Random** — random ordering baseline

> **First run:** If no checkpoint exists, one is auto-trained before the experiment starts.
> Score results are cached to `results/comparison/.score_cache/` so runs 2–10 load
> from disk instantly.

```bash
# Recommended — 10 runs with task-trained checkpoint
python -m scripts.run_comparison --dataset cifar10 --arch resnet18 \
    --use-checkpoint --max-samples 300 --n-runs 10

# Paper's Fashion-MNIST benchmark
python -m scripts.run_comparison --dataset fmnist --arch resnet18 \
    --use-checkpoint --max-samples 300 --n-runs 10

# Full CUI-MTP with Bayesian optimization (20 BO iterations)
python -m scripts.run_comparison --use-checkpoint --cui-mode full --n-bo-iters 20 --n-runs 10

# Static alpha=0.5 (fastest, no BO calibration needed)
python -m scripts.run_comparison --use-checkpoint --cui-mode static --max-samples 300

# Without Grad-CAM (uncertainty-only comparison)
python -m scripts.run_comparison --use-checkpoint --no-gradcam --max-samples 500

# Closest to paper (30 runs on full test set — takes a while but results match paper)
python -m scripts.run_comparison --use-checkpoint --n-runs 30 --max-samples 0
```

**Example output:**
```
  Multi-Run Results — APFD
  ====================================================
  Method               Mean     Std      Min      Max
  ----------------------------------------------------
  CUI-MTP          0.7831   0.0142   0.7612   0.8021   <- paper's method
  DeepGini         0.6912   0.0198   0.6703   0.7201
  EX2              0.7124   0.0177   0.6891   0.7334
  QUOTE            0.6788   0.0211   0.6511   0.7021
  DistXplore       0.6543   0.0234   0.6198   0.6881
  SeedPrior        0.7043   0.0165   0.6821   0.7289
  Random           0.5011   0.0088   0.4891   0.5143

  Statistical Significance (Wilcoxon, alpha=0.01)
  ====================================================
  Baseline        Mean Delta  p-value  Sig?
  ------------------------------------------------------------
  DeepGini         +0.0919    0.0023   YES (p<0.01)
  ...
```

**Saved outputs:** `results/comparison/comparison_cifar10_resnet18.json`

---

### C. Ablation Study

**What it does:** Runs all **6 ablation variants** of CUI-MTP and compares their APFD/RAUC:
1. **U-only** — uncertainty scoring alone (α=1.0, no I-score)
2. **I-only** — interpretability scoring alone (α=0.0, no U-score)
3. **Global-α=0.5** — fixed equal weighting, no class adaptation
4. **Class-adapt** — per-class α adaptation only (no arm weights)
5. **Arm-adapt** — MR arm-weight adaptation only (fixed global α)
6. **Full CUI-MTP** — both class-level and arm-level adaptation

**What it demonstrates:** Isolates the contribution of each component. Shows that class adaptation improves over global α, and arm-level MR selection adds further gain. Confirms that combining both (full CUI-MTP) yields the best performance — supporting the paper's design choices.

**Paper connection:** Directly reproduces the **ablation study in Section 3** of the paper. The paper shows that removing either class-adaptation or arm-level adaptation degrades performance, validating each component's individual contribution.

> **First run:** If no checkpoint exists, one is auto-trained before the experiment starts.

```bash
# CIFAR-10 ablation with task-trained checkpoint (recommended)
python -m scripts.run_ablation --dataset cifar10 --arch resnet18 \
    --use-checkpoint --max-samples 300 --n-bo-iters 15

# Fashion-MNIST ablation
python -m scripts.run_ablation --dataset fmnist --arch resnet18 --use-checkpoint --max-samples 300

# Without Grad-CAM (only U-only vs Global-alpha=0.5 vs Class-adapt will be meaningful)
python -m scripts.run_ablation --use-checkpoint --no-gradcam --max-samples 300

# ResNet-50 (as used in paper's CIFAR-10 experiments)
python -m scripts.run_ablation --arch resnet50 --use-checkpoint --max-samples 300 --device cpu
```

**Example output:**
```
  Ablation Study Summary — cifar10 / resnet18
  ============================================================
  Variant                   APFD      RAUC
  ----------------------------------------
  U-only                  0.6912    0.5831
  I-only                  0.6543    0.5412
  Global-α=0.5            0.7124    0.6011
  Class-adapt             0.7489    0.6312    ← class-level helps
  Arm-adapt               0.7312    0.6198
  Full CUI-MTP            0.7831    0.6534    ← best: both adaptations
  ============================================================
```

**Saved outputs:** `results/ablation/ablation_results.json`

---

### D. Circuit Breaker Demo

**What it does:** Demonstrates the **runtime circuit breaker** — loads a ResNet-18, calibrates the brittleness thresholds on 200 calibration images, then processes test images one by one showing the live circuit state (CLOSED/OPEN/HALF-OPEN) and blocking unreliable predictions.

**What it demonstrates:** The software engineering extension on top of the paper. Shows how the CUI-MTP scoring logic can be adapted for **live production deployment** — the circuit breaker uses a fast subset of MRs to score each incoming image at inference time and trips when a model is repeatedly brittle, preventing unreliable predictions from reaching downstream consumers.

**Paper connection:** This is the project's **original extension** beyond the paper. It applies the paper's brittleness scoring (Section 2.2–2.3) in a runtime context rather than a test-time ranking context. The threshold calibration uses the same per-class adaptive normalization from **Section 2.4**.

```bash
# Default demo: calibrate on 200 images, test on 100
python -m scripts.run_circuit_breaker_demo

# Adjust sensitivity: trip after 3 consecutive brittle predictions
python -m scripts.run_circuit_breaker_demo --consecutive-failures 3

# Shorter timeout before circuit tries to recover (HALF-OPEN)
python -m scripts.run_circuit_breaker_demo --timeout 20

# Test with more samples
python -m scripts.run_circuit_breaker_demo --calibration-samples 300 --max-samples 80

# GPU
python -m scripts.run_circuit_breaker_demo --device cuda
```

**Example output:**
```
  ================================================================
  #     State        Class          Conf     Score    Label
  ----------------------------------------------------------------
  1     CLOSED       automobile     0.91     0.042    RELIABLE
  2     CLOSED       cat            0.64     0.198    RELIABLE
  3     CLOSED       cat            0.51     0.421    MARGINAL
  4     OPEN         BLOCKED        —        ∞        UNRELIABLE ← blocked!
  5     OPEN         BLOCKED        —        ∞        UNRELIABLE
  6     HALF-OPEN    bird           0.73     0.311    RELIABLE   ← probing
  7     CLOSED       ship           0.89     0.051    RELIABLE   ← recovered
  ----------------------------------------------------------------

  CIRCUIT BREAKER STATISTICS
  ================================================================
  Final state         : CLOSED
  Blocked predictions : 4 (8.0%)
  Mean brittleness    : 0.2341
  OPEN trips          : 1
```

---

### E. CIFAR-10 Experiment Script

**What it does:** Full CIFAR-10 experiment — loads data, runs CUI-MTP prioritization, saves a JSON results file and console summary. A quick self-contained experiment to verify the pipeline end-to-end.

**What it demonstrates:** The CIFAR-10 benchmark, which is one of the three datasets evaluated in the paper (alongside Fashion-MNIST and ISIC2019). Shows the fault detection curve over the ranked test suite.

**Paper connection:** Corresponds to the **CIFAR-10 rows** in the paper's Table 1 and Fig. 2a (ResNet-50) and Fig. 2b (ResNet-18).

```bash
# Recommended — with task-trained checkpoint
python -m scripts.run_cifar10_experiment --use-checkpoint --max-samples 500

# Without Grad-CAM (faster, uncertainty only)
python -m scripts.run_cifar10_experiment --use-checkpoint --no-gradcam --max-samples 500

# ResNet-50 (paper's CIFAR-10 backbone in Fig. 2a)
python -m scripts.run_cifar10_experiment --arch resnet50 --use-checkpoint --max-samples 300

# If installed via pip
run-cifar10 --use-checkpoint --max-samples 500
```

**Saved outputs:** `results/cifar10/cifar10_results.json`

---

### F. ISIC 2019 Experiment

**What it does:** Medical image prioritization on the ISIC 2019 skin lesion dataset (8 classes). Requires the dataset to be manually downloaded first.

**What it demonstrates:** The paper's medical imaging benchmark — the hardest of the three datasets, with class imbalance and subtle visual differences between lesion types. Tests whether the class-adaptive normalization is especially important here.

**Paper connection:** Corresponds to the **ISIC2019 rows** in the paper's Table 1 and **Fig. 2c–2d** (ConvNeXt-Base and ResNet-50). ConvNeXt-Base is the architecture that achieves the largest APFD improvement on this dataset.

```bash
# Download ISIC2019 from: https://challenge.isic-archive.com/data/
# Then run:
python -m scripts.run_isic2019_experiment \
    --data-dir /path/to/isic2019 \
    --arch resnet18 \
    --num-classes 8 \
    --max-samples 300

# ConvNeXt-Base (paper's primary ISIC2019 model)
python -m scripts.run_isic2019_experiment \
    --data-dir /path/to/isic2019 \
    --arch convnext_base \
    --num-classes 8 \
    --max-samples 300 \
    --device cuda   # ConvNeXt-Base is large, GPU strongly recommended

# If installed via pip
run-isic2019 --data-dir /path/to/isic2019
```

---

### G. API Usage in Your Own Code

#### Use the CUI-MTP Prioritizer

```python
from models.loaders import load_model, resolve_checkpoint
from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
from core.prioritization import CUIMTPPrioritizer
from core.score_cache import ScoreCache

# resolve_checkpoint auto-trains a checkpoint if one doesn't exist yet
checkpoint = resolve_checkpoint("resnet18", "cifar10")  # trains if missing!
model = load_model("resnet18", num_classes=10, checkpoint_path=checkpoint)
preprocess = get_cifar10_transform(train=False)

# Load calibration + test images
cal_images, cal_labels = load_cifar10(root="./data", split="test", max_samples=200)
test_images, test_labels = load_cifar10(root="./data", split="test", max_samples=500)

# Find the last conv layer for Grad-CAM
import torch.nn as nn
target_layer = None
for _, layer in reversed(list(model.named_modules())):
    if isinstance(layer, nn.Conv2d):
        target_layer = layer
        break

# (Optional) Disk-backed score cache — makes repeat runs near-instant
cache = ScoreCache(cache_dir="./results/score_cache", model=model)

# Create the prioritizer (full mode = class + arm adaptation + BO)
prioritizer = CUIMTPPrioritizer(
    model=model,
    num_classes=10,
    target_layer=target_layer,  # set None to skip Grad-CAM
    device="cpu",
    mode="full",        # or "class", "arm", "static"
    alpha=0.5,          # initial alpha (learned per-class during calibration)
    n_bo_iterations=20, # Bayesian optimization iterations
    score_cache=cache,  # persist scores across runs
)

# Calibrate (learns per-class alpha + MR arm weights via GP+EHVI)
prioritizer.calibrate(cal_images, preprocess, ground_truth_labels=cal_labels)

# Prioritize test suite
ranked = prioritizer.prioritize(test_images, preprocess, ground_truth_labels=test_labels)
cache.save()  # persist to disk for next run

# ranked is sorted by adaptive_priority_score descending
for item in ranked[:10]:
    print(f"Test #{item['test_id']:3d} | Score={item['adaptive_priority_score']:.4f} "
          f"| Class={item['predicted_class']} | Fault={item['is_fault']}")
```

#### Use the Circuit Breaker at Inference Time

```python
from models.loaders import load_model
from datasets.cifar10_loader import load_cifar10, get_cifar10_transform
from circuit_breaker.runtime.inference_gate import InferenceGate
from PIL import Image

model = load_model("resnet18", num_classes=10, pretrained=True)
preprocess = get_cifar10_transform(train=False)
cal_images, _ = load_cifar10(root="./data", split="test", max_samples=200)

gate = InferenceGate(
    model=model,
    preprocess_transform=preprocess,
    device="cpu",
    consecutive_failures_to_open=5,   # trip after 5 brittle predictions
    open_timeout_seconds=60.0,         # try recovery after 60s
)
gate.calibrate(cal_images)  # one-time calibration

# At inference time — replaces model.predict()
image = Image.open("your_image.jpg")
result = gate(image)

if result.is_blocked:
    print("⚠️ Model unstable — defer to human review")
else:
    print(f"Predicted: {result.prediction}, Confidence: {result.confidence:.2%}")
    print(f"Reliability: {result.reliability_label}")
```

#### Compare Against Baselines

```python
from base_paper.baselines import get_all_baselines
from base_paper.evaluation.metrics import compute_apfd
from base_paper.evaluation.stats import compare_all_baselines, print_significance_table

baselines = get_all_baselines(model, device="cpu")

baseline_apfd = {}
for bl in baselines:
    ranked = bl.prioritize(test_images, preprocess)
    faults = [item.get("is_fault", False) for item in ranked]
    apfd = compute_apfd(list(range(len(ranked))), faults)
    baseline_apfd[bl.name] = [apfd]  # wrap in list for multi-run API

# Compare (needs >= 2 runs for Wilcoxon test)
sig_results = compare_all_baselines([my_apfd_run1, my_apfd_run2], baseline_apfd)
print_significance_table(sig_results)
```

---

## The 8 Metamorphic Relations

All 8 MRs are **label-preserving**: semantically, the transformed image should still be classified the same way by a robust model. Violations (class changes or large confidence shifts) indicate potential model brittleness.

| MR | Name | Transformation | Typical α sensitivity | Paper Reference |
|----|------|----------------|----------------------|-----------------|
| MR1 | `Rotation` | Rotate ±15° | Medium | Section 2.1 |
| MR2 | `HorizontalFlip` | Mirror left-right | Low–Medium | Section 2.1 |
| MR3 | `Zoom` | Center crop + resize (80%) | High | Section 2.1 |
| MR4 | `Brightness` | Brightness ×1.5, Contrast ×1.2 | Low | Section 2.1 |
| MR5 | `GaussianNoise` | Additive noise σ=0.05 | High | Section 2.1 |
| MR6 | `GaussianBlur` | Gaussian blur radius=2 | Medium | Section 2.1 |
| MR7 | `Sharpening` | Unsharp mask ×2.0 | Low–Medium | Section 2.1 |
| MR8 | `Saturation` | Saturation ×0.5 | Low | Section 2.1 |

The **Class-Conditioned MR Pool** (`core/mr_pool.py`) learns which MRs are most informative per class during calibration — e.g., Zoom and Noise may be more revealing for the "cat" class while Rotation is more informative for "automobile".

---

## Key Metrics

| Metric | Formula | Interpretation | Paper Section |
|--------|---------|---------------|---------------|
| **APFD** | Area under fault detection curve | Higher = faults found earlier in ranked order. Random ≈ 0.5, perfect = 1.0 | Section 3 |
| **RAUC** | Rank-normalized AUC | AUC of Top-N error rate curve across budget levels | Section 3 |
| **CUI Score** | α·U + (1-α)·I | Combined uncertainty + interpretability | Section 2.4 |
| **Adaptive Priority Score** | CUI / class_mean | Class-normalized rank signal | Section 2.4 |
| **Brittleness Score** | JSD(p_orig, p_trans) | 0 = stable, 1 = completely unstable | Section 2.2 |
| **I-Drift** | 1 − cosine_sim(cam_orig, cam_trans) | Saliency map shift magnitude | Section 2.3 |
| **EHVI** | Expected Hypervolume Improvement | BO acquisition function — how much the new point expands the Pareto front | Section 2.5 |

---

## Troubleshooting

### `ModuleNotFoundError`
Activate your virtual environment first:
```bash
.venv\Scripts\Activate.ps1     # Windows
source .venv/bin/activate       # Linux/macOS
pip install -r requirements.txt
```

### CIFAR-10 / Fashion-MNIST won't download
Check internet connectivity. Data downloads to `./data/` automatically (~170MB for CIFAR-10, ~30MB for Fashion-MNIST).

### Out of memory
- Reduce `--max-samples` (e.g. `--max-samples 50`)
- Add `--no-gradcam` to skip memory-intensive Grad-CAM scoring
- Use CPU: `--device cpu`

### Bayesian optimizer warning: "Falling back to Sobol search"
Install `botorch` for full EHVI:
```bash
pip install botorch
```
Or install `scikit-optimize` for a lighter GP alternative:
```bash
pip install scikit-optimize
```
Sobol fallback still works but is less sample-efficient.

### CUDA errors
Force CPU: `--device cpu`

### Wilcoxon test: "not statistically significant"
This is expected with few runs (n<10) and small test sets. The paper used **30 independent runs** on the full CIFAR-10 test set (10,000 images). Increase `--n-runs` and `--max-samples` for meaningful significance testing.

### APFD is near 0.5 (random baseline level)
**Root cause:** The model being evaluated has not been trained on the target dataset. ImageNet-pretrained weights with a random classification head achieve ~10-30% accuracy on CIFAR-10 (near random), making the JSD and Grad-CAM scores meaningless noise.

**Fix:** Always use `--use-checkpoint` when running experiments:
```bash
# This will auto-train a checkpoint on first run if one doesn't exist
python prioritize_suite.py --dataset cifar10 --arch resnet18 --use-checkpoint
```
Or manually train a checkpoint first:
```bash
python -m scripts.train_checkpoint --dataset cifar10 --arch resnet18
# Then run with:
python prioritize_suite.py --dataset cifar10 --arch resnet18 --use-checkpoint
```
Expect ~92% CIFAR-10 test accuracy and fault rates of ~5-10% (vs ~70-90% with untrained weights).

### Slow runs (5-6 min per comparison run)
This was fixed in the current version. The pipeline now uses **batched forward passes** (one tensor op per MR over all images) instead of sequential per-image inference. Expected run time is now <1 min per run for 300 images.

If runs are still slow:
- First run computes all scores and saves them to a disk cache (`results/.score_cache/`). Subsequent runs load from cache instantly.
- Add `--no-gradcam` to skip Grad-CAM and use uncertainty-only scoring (faster).
- Use `--device cuda` if a GPU is available.

### "Auto-training failed" error
The auto-training step requires internet access (to download the dataset) and write access to `./checkpoints/`. If it fails, train manually:
```bash
python -m scripts.train_checkpoint --dataset cifar10 --arch resnet18
```
Check that `./data/` is writable for dataset download and `./checkpoints/` is writable for checkpoint saving.
