# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

## [0.1.0] — 2026-07-21

### Added
- Base paper implementation: UI-SumRank oracle-free metamorphic test case prioritization
- 8 metamorphic relations: Rotation, Flip, Brightness, Noise, Blur, Zoom, Sharpening, Saturation
- Uncertainty scorer using Jensen-Shannon Divergence
- Interpretability scorer using Grad-CAM cosine drift
- Combined UI-SumRank prioritizer with rank aggregation
- Baseline prioritizers: DeepGini, QuoTe, Random
- Evaluation metrics: APFD, RAUC, Wilcoxon statistical tests
- Experiment runners for CIFAR-10 and ISIC2019 datasets
- Circuit Breaker runtime layer (CLOSED / OPEN / HALF-OPEN states)
- Class-adaptive threshold manager
- Model-agnostic wrappers for torchvision models
- Inference gate for prediction filtering
- Pre-trained model loaders (ResNet18, EfficientNet-B0, VGG16)
- CIFAR-10, ISIC2019, and custom dataset loaders
- YAML configuration system
- Unit and integration test suite (pytest)
- Jupyter notebooks: base paper demo, circuit breaker demo, evaluation analysis
- Comprehensive documentation: architecture, API reference, contribution guide
