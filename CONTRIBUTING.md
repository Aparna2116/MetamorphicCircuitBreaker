# Contributing to MetamorphicTestingCircuitBreaker

Thank you for contributing to this group research project! This document explains our workflow and standards.

---

## 👥 Team Structure

| Role | Responsibility |
|------|----------------|
| **Base Paper Lead** | Implements and validates UI-SumRank, scoring, and evaluation |
| **Circuit Breaker Lead** | Implements runtime layer, state machine, and inference gate |
| **Evaluation Lead** | Runs experiments on CIFAR-10 / ISIC2019, statistical analysis |
| **Integration Lead** | Merges components, handles CI/CD, documentation |

---

## 🌿 Branching Strategy

We follow **Git Flow**:

```
main              ← Production-ready, tagged releases only
develop           ← Integration branch, all features merge here first
feature/<name>    ← New feature branches (branch off develop)
fix/<name>        ← Bug fix branches
experiment/<name> ← Experiment branches (may not merge)
```

### Branch Naming Examples
```bash
feature/gradcam-drift-scorer
feature/circuit-breaker-states
fix/jsd-numerical-stability
experiment/isic2019-class-analysis
```

---

## 🔄 Contribution Workflow

1. **Fork** → Clone → Create a feature branch off `develop`
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b feature/your-feature-name
   ```

2. **Code** → Write code following the style guide below

3. **Test** → Make sure all tests pass:
   ```bash
   pytest tests/ -v
   ```

4. **Commit** using Conventional Commits:
   ```bash
   git commit -m "feat(scoring): add GradCAM cosine drift scorer"
   git commit -m "fix(prioritization): handle edge case when all scores equal"
   git commit -m "docs(readme): update CIFAR-10 instructions"
   ```

5. **Push** and open a **Pull Request** to `develop`
   ```bash
   git push origin feature/your-feature-name
   ```

6. **PR Review**: At least one team member must review before merging

---

## 📐 Code Style

- **Formatter**: `black` (line length 88)
- **Linter**: `flake8`
- **Import sorter**: `isort`
- **Type hints**: Required for all public functions and classes

Run formatting before committing:
```bash
black .
isort .
flake8 . --max-line-length 88
```

---

## 🧪 Testing Requirements

- All new code must include unit tests in `tests/`
- Test file names must match: `test_<module_name>.py`
- Minimum 70% test coverage for new modules
- Run tests with:
  ```bash
  pytest tests/ -v --cov=. --cov-report=html
  ```

---

## 📝 Docstring Format

Use **Google-style** docstrings:

```python
def compute_jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon Divergence between two distributions.

    Args:
        p: First probability distribution (must sum to 1).
        q: Second probability distribution (must sum to 1).

    Returns:
        JSD value in range [0, 1]. 0 means identical distributions.

    Raises:
        ValueError: If distributions have different lengths.

    Example:
        >>> jsd = compute_jsd(np.array([0.9, 0.1]), np.array([0.5, 0.5]))
        >>> assert 0 <= jsd <= 1
    """
```

---

## 🗂️ Module Responsibilities

| Module | Owner | Description |
|--------|-------|-------------|
| `base_paper/metamorphic_relations/` | Base Paper Lead | Image transformation MRs |
| `base_paper/scoring/` | Base Paper Lead | JSD + GradCAM scoring |
| `base_paper/prioritization/` | Base Paper Lead | UI-SumRank + baselines |
| `base_paper/evaluation/` | Evaluation Lead | APFD, RAUC, stats |
| `base_paper/experiments/` | Evaluation Lead | Dataset experiments |
| `circuit_breaker/core/` | CB Lead | State machine |
| `circuit_breaker/detectors/` | CB Lead | Brittleness detection |
| `circuit_breaker/adapters/` | CB Lead | Model wrappers |
| `circuit_breaker/runtime/` | Integration Lead | Inference gate |
| `models/` | Integration Lead | Model loaders |
| `datasets/` | Evaluation Lead | Dataset utilities |
| `tests/` | All | Everyone must test their own code |

---

## ⚠️ Important Notes

- **Never commit large files** (model weights, raw datasets) — they are gitignored
- **Never commit secrets** (API keys, tokens)
- Update `CHANGELOG.md` when adding significant features
- Update `docs/` when changing public APIs
- Tag releases on `main` using semantic versioning: `v0.1.0`, `v0.2.0`, etc.

---

## 🐛 Reporting Issues

Use GitHub Issues with the following labels:
- `bug` — something is broken
- `enhancement` — new feature request
- `question` — needs discussion
- `experiment` — experiment-related task
