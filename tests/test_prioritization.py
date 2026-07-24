"""Tests for the CUI-MTP prioritizer."""

import torch
import torch.nn as nn

from core.prioritization import CUIMTPPrioritizer


class _TinyModel(nn.Module):
    """Tiny 2-class model for fast unit tests."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x.view(x.size(0), -1))


def test_constructor_basic():
    model = _TinyModel()
    p = CUIMTPPrioritizer(model=model, num_classes=2, device="cpu", mode="static", alpha=0.5)
    assert p.alpha == 0.5
    assert p.model is model
    assert p.mode == "static"


def test_constructor_alpha_validation():
    model = _TinyModel()
    try:
        CUIMTPPrioritizer(model=model, num_classes=2, alpha=1.5)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_constructor_mode_validation():
    model = _TinyModel()
    try:
        CUIMTPPrioritizer(model=model, num_classes=2, mode="invalid")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_modes_all_valid():
    model = _TinyModel()
    for mode in ("full", "class", "arm", "static"):
        p = CUIMTPPrioritizer(model=model, num_classes=2, mode=mode, alpha=0.5)
        assert p.mode == mode


def test_scored_test_case_fields():
    from core.prioritization import ScoredTestCase
    tc = ScoredTestCase(
        test_id=0,
        predicted_class=1,
        uncertainty_score=0.3,
        interpretability_score=0.2,
        alpha_used=0.5,
    )
    assert tc.cui_score == 0.0  # default
    d = tc.as_dict()
    assert "adaptive_priority_score" in d
    assert "test_id" in d
