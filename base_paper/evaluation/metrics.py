"""
Evaluation Metrics for Test Case Prioritization
================================================
Implements standard TCP (Test Case Prioritization) evaluation metrics:
    - APFD: Average Percentage of Faults Detected
    - RAUC: Rank-based Area Under Curve

Background:
    Both metrics measure how quickly a prioritization ordering finds faulty
    test cases. A perfect ordering detects all faults at the very beginning
    of the test suite, while random ordering achieves ~0.5 APFD.

    APFD ∈ [0, 1]: Higher is better.
    RAUC ∈ [0, 1]: Higher is better (normalized area under the fault detection curve).

Reference:
    Base paper Section 4: "Evaluation Methodology"
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class EvaluationResult:
    """Container for evaluation results of a prioritization method.

    Attributes:
        method_name: Name of the prioritization method.
        apfd: Average Percentage of Faults Detected.
        rauc: Rank-based Area Under Curve.
        num_faults: Total number of faults in the test suite.
        num_tests: Total number of test cases.
        fault_detection_curve: List of cumulative fault counts at each step.
        priority_order: The ordering used (list of original indices).
    """

    method_name: str
    apfd: float
    rauc: float
    num_faults: int
    num_tests: int
    fault_detection_curve: List[float] = field(default_factory=list)
    priority_order: List[int] = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"EvaluationResult(method='{self.method_name}', "
            f"APFD={self.apfd:.4f}, RAUC={self.rauc:.4f}, "
            f"faults={self.num_faults}/{self.num_tests})"
        )


def compute_apfd(
    priority_order: List[int],
    fault_labels: List[bool],
) -> float:
    """Compute Average Percentage of Faults Detected (APFD).

    APFD measures the weighted average of the fraction of test cases
    needed to detect each fault. Higher is better.

    Formula:
        APFD = 1 - (sum(T_f) / (n * m)) + 1/(2n)
        where T_f = position of f-th fault in priority ordering
              n   = total test cases in the suite (len(fault_labels))
              m   = total faults in the suite

    Args:
        priority_order: List of original test case indices in priority order.
            Index 0 = highest priority (tested first).
            May be a prefix (Top-N budget slice) shorter than fault_labels.
        fault_labels: Boolean array where True = faulty test case.
            Must be the full-suite array so that indices in priority_order
            can be used to look up individual fault status.

    Returns:
        APFD score in [0, 1]. Returns 0.5 if no faults exist.

    Raises:
        ValueError: If priority_order contains an index >= len(fault_labels).
    """
    n_suite = len(fault_labels)  # total suite size (denominator)
    if len(priority_order) > n_suite:
        raise ValueError(
            f"priority_order length ({len(priority_order)}) exceeds "
            f"fault_labels length ({n_suite}). priority_order must be a "
            f"prefix of indices into fault_labels."
        )

    n = n_suite  # use full suite size in APFD formula
    fault_labels_arr = np.asarray(fault_labels, dtype=bool)
    m = int(fault_labels_arr.sum())

    if m == 0:
        return 0.5  # No faults — undefined, return neutral

    # Find positions (1-indexed) of fault detections in the priority order
    fault_positions = []
    for rank_idx, original_idx in enumerate(priority_order):
        if original_idx >= n_suite:
            raise ValueError(
                f"priority_order contains index {original_idx} which is out "
                f"of bounds for fault_labels of length {n_suite}."
            )
        if fault_labels_arr[original_idx]:
            fault_positions.append(rank_idx + 1)  # 1-indexed

    # Faults not encountered within the budget are placed at n+1 (worst case)
    n_covered = len(fault_positions)
    n_missed = m - n_covered
    fault_positions.extend([n + 1] * n_missed)

    apfd = 1.0 - (sum(fault_positions) / (n * m)) + 1.0 / (2 * n)
    return float(np.clip(apfd, 0.0, 1.0))


def compute_rauc(
    priority_order: List[int],
    fault_labels: List[bool],
    normalize: bool = True,
) -> float:
    """Compute Rank-based Area Under Curve (RAUC).

    RAUC measures the area under the cumulative fault detection curve.
    It is the integral of the fraction of faults detected as a function
    of the fraction of test cases executed.

    Args:
        priority_order: List of original test case indices in priority order.
        fault_labels: Boolean array where True = faulty test case.
        normalize: If True, normalizes AUC to [0, 1] range.

    Returns:
        RAUC score in [0, 1]. Higher is better.
    """
    n = len(priority_order)
    fault_labels_arr = np.asarray(fault_labels, dtype=bool)
    m = int(fault_labels_arr.sum())

    if m == 0 or n == 0:
        return 0.5

    # Build cumulative fault detection curve
    cumulative_faults = []
    found = 0
    for original_idx in priority_order:
        if fault_labels_arr[original_idx]:
            found += 1
        cumulative_faults.append(found / m)  # Fraction of faults detected

    # Compute AUC using trapezoidal rule (np.trapz removed in NumPy 2.0)
    x = np.linspace(0, 1, n + 1)
    y = np.array([0.0] + cumulative_faults)
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    auc = float(_trapz(y, x))

    if normalize:
        # Normalize so that perfect = 1.0, random ≈ 0.5
        perfect_auc = 1.0 - (m / (2 * n))
        random_auc = 0.5
        if perfect_auc > random_auc:
            auc = (auc - random_auc) / (perfect_auc - random_auc)

    return float(np.clip(auc, 0.0, 1.0))


def build_fault_detection_curve(
    priority_order: List[int],
    fault_labels: List[bool],
) -> np.ndarray:
    """Build the full cumulative fault detection curve.

    Args:
        priority_order: Ordered list of original test indices.
        fault_labels: Boolean fault labels.

    Returns:
        numpy array of shape (N+1,) with cumulative fault fractions.
        Index 0 = 0 (before any tests), index N = 1 (all faults found).
    """
    fault_labels_arr = np.asarray(fault_labels, dtype=bool)
    m = int(fault_labels_arr.sum())
    if m == 0:
        return np.zeros(len(priority_order) + 1)

    curve = [0.0]
    found = 0
    for original_idx in priority_order:
        if fault_labels_arr[original_idx]:
            found += 1
        curve.append(found / m)
    return np.array(curve)


def evaluate_method(
    method_name: str,
    priority_order: List[int],
    fault_labels: List[bool],
) -> EvaluationResult:
    """Evaluate a prioritization method and return a full EvaluationResult.

    Args:
        method_name: Human-readable method name.
        priority_order: Prioritized ordering of test case indices.
        fault_labels: Boolean fault labels.

    Returns:
        EvaluationResult with APFD, RAUC, and detection curve.
    """
    apfd = compute_apfd(priority_order, fault_labels)
    rauc = compute_rauc(priority_order, fault_labels)
    curve = build_fault_detection_curve(priority_order, fault_labels)

    return EvaluationResult(
        method_name=method_name,
        apfd=apfd,
        rauc=rauc,
        num_faults=int(np.sum(fault_labels)),
        num_tests=len(fault_labels),
        fault_detection_curve=curve.tolist(),
        priority_order=list(priority_order),
    )
