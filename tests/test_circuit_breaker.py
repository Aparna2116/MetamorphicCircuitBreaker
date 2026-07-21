"""
Tests for Circuit Breaker State Machine
========================================
"""

import time
import pytest

from circuit_breaker.core.states import CircuitState, CircuitEvent
from circuit_breaker.core.threshold_manager import ThresholdManager


class TestCircuitState:
    def test_closed_is_not_blocking(self):
        assert not CircuitState.CLOSED.is_blocking

    def test_open_is_blocking(self):
        assert CircuitState.OPEN.is_blocking

    def test_half_open_is_not_blocking(self):
        assert not CircuitState.HALF_OPEN.is_blocking

    def test_state_labels(self):
        for state in CircuitState:
            assert isinstance(state.label, str)
            assert len(state.label) > 0


class TestThresholdManagerEdgeCases:
    def test_calibration_with_single_sample_class_uses_global(self):
        """Classes with < min_samples should use global fallback."""
        tm = ThresholdManager(mode="percentile", global_threshold=0.55)
        scores = np.array([0.3, 0.4, 0.5])  # 3 samples but min_samples=5
        classes = [0, 1, 2]  # Each class has only 1 sample
        import numpy as np
        tm.calibrate(np.array([0.3, 0.4, 0.5]), [0, 1, 2], min_samples_per_class=5)
        # Should fall back to global for all classes
        assert tm.get_threshold(0) == 0.55

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            ThresholdManager(mode="invalid_mode")

    def test_summary_before_calibration(self):
        tm = ThresholdManager()
        summary = tm.summary()
        assert "NOT calibrated" in summary

    def test_summary_after_calibration(self):
        import numpy as np
        tm = ThresholdManager()
        tm.calibrate(np.random.uniform(0, 1, 50), [0] * 50)
        summary = tm.summary()
        assert "Class" in summary
