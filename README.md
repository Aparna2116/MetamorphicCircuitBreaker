# MetamorphicTestingCircuitBreaker

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-green)](tests/)

> **A research implementation of the Class-Adaptive Oracle-Free Metamorphic Test Case Prioritization Framework (UI-SumRank) extended with a runtime Metamorphic Circuit Breaker for deployed vision models.**

---

## 📖 About

This repository contains two layered research contributions for improving the reliability of vision-based deep neural networks:

### Layer 1 — Base Paper (UI-SumRank)
Implementation of:

> *"Class-adaptive oracle-free metamorphic test case prioritization framework for vision-based deep neural networks"*  
> *Scientific Reports, April 2026*

The framework prioritizes test cases **without requiring a test oracle** (ground truth labels) by combining:
- **U**: Uncertainty variation via Jensen-Shannon Divergence (JSD) on softmax outputs
- **I**: Interpretability variation via Grad-CAM cosine drift on saliency maps
- **UI-SumRank**: Class-adaptive rank aggregation that outperforms DeepGini, QuoTe, and Random baselines

### Layer 2 — Project Extension (Metamorphic Circuit Breaker)
Our research extension:

> *"Metamorphic Circuit Breaker: A Runtime Reliability Layer for Detecting Transform-Brittleness in Deployed Vision Models"*

Adapts the Software Engineering **Circuit Breaker** design pattern to ML:
- **CLOSED**: Model is trusted — predictions pass through
- **OPEN**: Model is brittle — predictions are blocked to protect downstream systems  
- **HALF-OPEN**: Recovery probe — limited predictions test stability before resetting

---

## 🏗️ Repository Structure

```
MetamorphicTestingCircuitBreaker/
│
├── base_paper/                     # Base paper implementation (UI-SumRank)
│   ├── metamorphic_relations/      # 8 image transformation MRs
│   │   ├── base_mr.py              # Abstract base class for all MRs
│   │   ├── geometric.py            # MR1_Rotation, MR2_HorizontalFlip, MR3_Zoom
│   │   ├── photometric.py          # MR4_Brightness, MR5_Noise, MR6_Blur, MR7_Sharp, MR8_Sat
│   │   └── registry.py             # MR discovery and management
│   ├── scoring/                    # Core scoring algorithms
│   │   ├── uncertainty.py          # JSD-based uncertainty scorer (U metric)
│   │   ├── interpretability.py     # Grad-CAM drift scorer (I metric)
│   │   └── ui_sumrank.py           # Combined UI-SumRank with class-adaptive normalization
│   ├── prioritization/             # Prioritization methods
│   │   ├── ui_sumrank_prioritizer.py  # Main method
│   │   ├── deep_gini.py            # DeepGini baseline
│   │   ├── quote.py                # QuoTe baseline
│   │   └── random_baseline.py      # Random baseline (lower bound)
│   ├── evaluation/                 # Evaluation metrics and visualization
│   │   ├── metrics.py              # APFD, RAUC computation
│   │   ├── statistical_tests.py    # Wilcoxon signed-rank tests
│   │   └── visualizer.py           # Fault detection curves, APFD plots
│   └── experiments/                # Full experiment runners
│       ├── cifar10_experiment.py   # CIFAR-10 reproduction
│       ├── isic2019_experiment.py  # ISIC2019 reproduction
│       └── class_adaptive_analysis.py
│
├── circuit_breaker/                # Runtime circuit breaker (our extension)
│   ├── core/
│   │   ├── states.py               # CircuitState enum (CLOSED/OPEN/HALF_OPEN)
│   │   ├── circuit_breaker.py      # Main state machine
│   │   └── threshold_manager.py    # Class-adaptive trip thresholds
│   ├── detectors/
│   │   └── brittleness_detector.py # Fast real-time brittleness scoring
│   ├── adapters/
│   │   ├── model_wrapper.py        # Model-agnostic prediction interface
│   │   └── torchvision_adapter.py  # Pre-configured torchvision model adapter
│   └── runtime/
│       └── inference_gate.py       # Primary deployment entry point
│
├── models/                         # Pre-trained model loaders
│   └── loaders.py                  # ResNet18, EfficientNet-B0, VGG16
│
├── datasets/                       # Dataset utilities
│   ├── cifar10_loader.py           # CIFAR-10 (auto-download)
│   ├── isic2019_loader.py          # ISIC2019 (manual download)
│   └── custom_loader.py            # Generic image folder loader
│
├── configs/                        # YAML configuration files
│   ├── base_experiment.yaml        # Common settings
│   ├── circuit_breaker.yaml        # CB-specific settings
│   ├── cifar10.yaml                # CIFAR-10 dataset config
│   └── isic2019.yaml               # ISIC2019 dataset config
│
├── tests/                          # Unit & integration tests (pytest)
│   ├── test_metamorphic_relations.py
│   ├── test_scoring.py
│   ├── test_circuit_breaker.py
│   └── test_evaluation.py
│
├── notebooks/                      # Jupyter demo notebooks
│   ├── 01_base_paper_demo.ipynb    # UI-SumRank walkthrough
│   ├── 02_circuit_breaker_demo.ipynb
│   └── 03_evaluation_analysis.ipynb
│
├── scripts/                        # CLI experiment runners
│   ├── run_cifar10_experiment.py
│   ├── run_isic2019_experiment.py
│   └── run_circuit_breaker_demo.py
│
├── docs/                           # Documentation
│   ├── architecture.md             # System architecture details
│   ├── base_paper_summary.md       # Base paper notes
│   ├── circuit_breaker_design.md   # CB design rationale
│   └── api_reference.md            # API documentation
│
├── results/                        # Experiment outputs (gitignored for large files)
│
├── README.md
├── CONTRIBUTING.md                 # Team contribution guide
├── CHANGELOG.md
├── requirements.txt
├── setup.py
└── LICENSE
```

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/Aparna2116/MetmorphicTestingCircuitBreaker.git
cd MetmorphicTestingCircuitBreaker
```

### 2. Set Up Environment

```bash
# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### 3. Run Tests

```bash
pytest tests/ -v
```

### 4. Run CIFAR-10 Experiment (Base Paper)

```bash
python scripts/run_cifar10_experiment.py
```

This will:
- Download CIFAR-10 automatically
- Run all 4 prioritization methods (UI-SumRank, DeepGini, QuoTe, Random)
- Generate APFD/RAUC scores and fault detection curve plots in `results/cifar10/`

### 5. Run Circuit Breaker Demo

```bash
python scripts/run_circuit_breaker_demo.py
```

---

## 🔬 Base Paper: UI-SumRank

### Metamorphic Relations

We implement **8 MRs** that preserve semantic content while exposing model brittleness:

| ID | Name | Transformation | Key Parameter |
|----|------|----------------|---------------|
| MR1 | Rotation | Rotate image | 15° angle |
| MR2 | HorizontalFlip | Mirror left-right | — |
| MR3 | Zoom | Center crop + resize | 0.8 factor |
| MR4 | Brightness | Brightness × contrast | 1.5×, 1.2× |
| MR5 | GaussianNoise | Additive noise | σ=0.05 |
| MR6 | GaussianBlur | Low-pass filter | r=2.0 |
| MR7 | Sharpening | Unsharp masking | 2.0× |
| MR8 | Saturation | Color saturation | 0.5× |

### UI-SumRank Algorithm

```
For each test input x:
  1. Apply all MRs: x' = MR(x)
  2. U(x) = max_MR JSD(f(x), f(x'))        # Uncertainty via JSD
  3. I(x) = max_MR cosine_dissim(CAM(x), CAM(x'))  # Interpretability via Grad-CAM drift
  4. Class-adaptive Z-score normalization per predicted class
  5. Rank_U = rank by U score; Rank_I = rank by I score
  6. Combined = Rank_U + Rank_I              # Sum-of-ranks aggregation
  7. Sort by Combined (descending) → prioritized order
```

### Using UI-SumRank Programmatically

```python
from circuit_breaker.adapters.torchvision_adapter import TorchvisionAdapter
from base_paper.prioritization.ui_sumrank_prioritizer import UISumRankPrioritizer
from datasets.cifar10_loader import load_cifar10

# Load model
adapter = TorchvisionAdapter('resnet18', num_classes=10)
model = adapter.model
preprocess = adapter.get_preprocess_transform()

# Load test data
images, labels = load_cifar10(split='test', max_samples=500)

# Prioritize
prioritizer = UISumRankPrioritizer(
    model=model,
    target_layer=adapter.grad_cam_layer,
    class_adaptive=True
)
ranked = prioritizer.rank(images, preprocess, ground_truth_labels=labels)

# Inspect results
for tc in ranked[:10]:
    print(f"idx={tc.index}, UI={tc.ui_score:.4f}, fault={tc.is_fault}")
```

---

## 🔌 Circuit Breaker Extension

### Quick Integration

```python
from circuit_breaker.runtime.inference_gate import InferenceGate
from circuit_breaker.adapters.torchvision_adapter import TorchvisionAdapter
from datasets.cifar10_loader import load_cifar10, CIFAR10_CLASSES

# Load your model
adapter = TorchvisionAdapter('resnet18', num_classes=10, class_names=CIFAR10_CLASSES)
preprocess = adapter.get_preprocess_transform()

# Create inference gate (wraps your model with the circuit breaker)
gate = InferenceGate(
    model=adapter.model,
    preprocess_transform=preprocess,
    device='cpu',
    consecutive_failures_to_open=3,
    open_timeout_seconds=60,
)

# Calibrate on clean data (one-time setup)
calibration_images, _ = load_cifar10(split='test', max_samples=200)
gate.calibrate(calibration_images)

# Use at inference time — just like calling your model!
from PIL import Image
test_image = Image.open("path/to/test.jpg").convert("RGB")
result = gate(test_image)

if result.is_blocked:
    print(f"⚠️  Prediction BLOCKED — model unreliable for this input")
    print(f"   Brittleness score: {result.brittleness_score:.4f}")
    print(f"   Circuit state: {result.circuit_state.name}")
else:
    print(f"✅ Prediction: class={result.prediction}, confidence={result.confidence:.1%}")
    print(f"   Brittleness score: {result.brittleness_score:.4f} (below threshold)")
```

### Circuit Breaker State Machine

```
         Consecutive failures ≥ N
CLOSED ─────────────────────────────→ OPEN
  ↑                                      │
  │ N successful probes            Timeout expires
  │                                      │
HALF-OPEN ←────────────────────────────←
  │
  │ Probe fails
  └───────────────────────────────────→ OPEN
```

### Observability

```python
stats = gate.get_statistics()
print(stats)
# {
#   "current_state": "CLOSED",
#   "total_predictions": 150,
#   "blocked_predictions": 12,
#   "block_rate": 0.08,
#   "mean_brittleness_score": 0.23,
#   "state_change_events": 3,
#   ...
# }
```

---

## 📊 Evaluation

### Running Full Comparison

```python
from base_paper.evaluation.metrics import evaluate_method
from base_paper.evaluation.visualizer import Visualizer

# After running all prioritizers...
results = [ui_result, gini_result, quote_result, random_result]

viz = Visualizer()
viz.plot_fault_detection_curves(results, save_path="results/fdc.png")
viz.plot_apfd_comparison(
    {r.method_name: [r.apfd] for r in results},
    save_path="results/apfd.png"
)
```

### Expected Results (CIFAR-10, ResNet-18)

| Method | APFD | RAUC |
|--------|------|------|
| **UI-SumRank** | **~0.75** | **~0.72** |
| DeepGini | ~0.68 | ~0.65 |
| QuoTe | ~0.67 | ~0.64 |
| Random | ~0.50 | ~0.50 |

*Note: Exact values depend on model, random seed, and sample size.*

---

## 🧪 Running Tests

```bash
# All tests
pytest tests/ -v

# Specific module
pytest tests/test_metamorphic_relations.py -v

# With coverage
pytest tests/ --cov=. --cov-report=html
```

---

## 🤝 Team & Contributing

This is a group research project. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before making changes.

### Branching Strategy

```
main          ← Production-ready
develop       ← Integration branch
feature/<x>   ← Feature branches (branch from develop)
fix/<x>       ← Bug fixes
experiment/<x> ← Experiment branches
```

### Commit Convention

```bash
git commit -m "feat(scoring): add cosine drift threshold"
git commit -m "fix(circuit_breaker): handle edge case in half-open state"
git commit -m "docs(readme): update quick start instructions"
```

---

## 📚 References

1. **Base Paper**: "Class-adaptive oracle-free metamorphic test case prioritization framework for vision-based deep neural networks", *Scientific Reports*, April 2026.

2. **DeepGini**: Feng et al., "DeepGini: Prioritizing Massive Tests to Enhance the Robustness of Deep Neural Networks", *ISSTA 2020*.

3. **Grad-CAM**: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks", *ICCV 2017*.

4. **Circuit Breaker Pattern**: Nygard, "Release It! Design and Deploy Production-Ready Software", 2007.

5. **ISIC2019 Dataset**: "ISIC 2019: Skin Lesion Analysis Towards Melanoma Detection", 2019.

---

## 📝 License

[MIT License](LICENSE) — Copyright © 2026 Aparna2116 and contributors.

---

## 📬 Contact

For questions about this project, open an [Issue](https://github.com/Aparna2116/MetmorphicTestingCircuitBreaker/issues) on GitHub.
