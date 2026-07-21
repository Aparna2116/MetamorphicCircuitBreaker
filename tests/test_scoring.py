"""
Tests for Scoring Modules
==========================
"""

import pytest
import numpy as np
from base_paper.scoring.uncertainty import jsd
from base_paper.evaluation.metrics import compute_apfd, compute_rauc, evaluate_method
from circuit_breaker.core.threshold_manager import ThresholdManager


class TestJSD:
    def test_identical_distributions_gives_zero(self):
        p = np.array([0.7, 0.2, 0.1])
        assert abs(jsd(p, p)) < 1e-8

    def test_maximally_different_distributions(self):
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        score = jsd(p, q)
        assert score > 0.9  # Should be close to 1.0 (log2 scale)

    def test_jsd_is_symmetric(self):
        p = np.array([0.6, 0.3, 0.1])
        q = np.array([0.2, 0.5, 0.3])
        assert abs(jsd(p, q) - jsd(q, p)) < 1e-8

    def test_jsd_bounded(self):
        for _ in range(10):
            p = np.random.dirichlet(np.ones(5))
            q = np.random.dirichlet(np.ones(5))
            score = jsd(p, q)
            assert 0 <= score <= 1


class TestAPFD:
    def test_perfect_ordering_gives_high_apfd(self):
        n = 10
        fault_labels = [True, True, False, False, False, False, False, False, False, False]
        perfect_order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # Faults first
        apfd = compute_apfd(perfect_order, fault_labels)
        assert apfd > 0.8

    def test_reverse_ordering_gives_low_apfd(self):
        fault_labels = [True, True, False, False, False, False, False, False, False, False]
        reverse_order = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]  # Faults last
        apfd = compute_apfd(reverse_order, fault_labels)
        assert apfd < 0.4

    def test_no_faults_returns_neutral(self):
        fault_labels = [False] * 10
        order = list(range(10))
        apfd = compute_apfd(order, fault_labels)
        assert apfd == 0.5

    def test_apfd_range(self):
        for _ in range(20):
            n = 20
            fault_labels = np.random.choice([True, False], size=n).tolist()
            order = np.random.permutation(n).tolist()
            apfd = compute_apfd(order, fault_labels)
            assert 0 <= apfd <= 1

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_apfd([0, 1, 2], [True, False])


class TestRAUC:
    def test_rauc_range(self):
        for _ in range(20):
            n = 20
            fault_labels = np.random.choice([True, False], size=n).tolist()
            order = np.random.permutation(n).tolist()
            rauc = compute_rauc(order, fault_labels)
            assert 0 <= rauc <= 1


class TestThresholdManager:
    def test_percentile_calibration(self):
        scores = np.random.uniform(0, 1, 100)
        classes = [0] * 100
        tm = ThresholdManager(mode="percentile", percentile=0.8)
        thresholds = tm.calibrate(scores, classes)
        assert 0 in thresholds
        # 80th percentile should be between min and max
        assert scores.min() <= thresholds[0] <= scores.max()

    def test_mean_std_calibration(self):
        scores = np.random.normal(0.5, 0.1, 200)
        classes = ([0] * 100) + ([1] * 100)
        tm = ThresholdManager(mode="mean_std", k_std=2.0)
        thresholds = tm.calibrate(scores, classes)
        assert 0 in thresholds and 1 in thresholds

    def test_global_fallback_for_unseen_class(self):
        tm = ThresholdManager(global_threshold=0.6)
        tm.calibrate(np.array([0.3, 0.4, 0.5]), [0, 0, 0])
        # Class 99 not seen during calibration
        assert tm.get_threshold(99) == 0.6

    def test_is_above_threshold(self):
        tm = ThresholdManager(mode="percentile", percentile=0.8)
        scores = np.linspace(0, 1, 100)
        tm.calibrate(scores, [0] * 100)
        threshold = tm.get_threshold(0)
        assert tm.is_above_threshold(threshold + 0.01, 0)
        assert not tm.is_above_threshold(threshold - 0.01, 0)

    def test_manual_set_threshold(self):
        tm = ThresholdManager()
        tm.set_threshold(class_idx=5, threshold=0.75)
        assert tm.get_threshold(5) == 0.75
