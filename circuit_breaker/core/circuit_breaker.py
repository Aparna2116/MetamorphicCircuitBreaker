"""
Metamorphic Circuit Breaker — Core State Machine
=================================================
The main circuit breaker class that wraps a vision model and intercepts
predictions to detect transform-brittleness at runtime.

Design Pattern:
    Adapted from the Software Engineering Circuit Breaker pattern
    (see: Nygard, "Release It!", 2007).

States:
    CLOSED   → Normal operation. Score incoming predictions.
    OPEN     → Tripped. Block predictions. Wait for timeout to enter HALF-OPEN.
    HALF-OPEN → Recovery probe. Allow limited predictions. Re-evaluate.

Key Extension Points:
    - Override ``_compute_brittleness_score`` for custom scoring strategies
    - Override ``_should_trip`` for custom trip logic
    - Override ``_on_state_change`` for custom event handling (logging, alerts)
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from circuit_breaker.core.states import CircuitEvent, CircuitState
from circuit_breaker.core.threshold_manager import ThresholdManager

logger = logging.getLogger(__name__)


#: Fraction of threshold below which a prediction is considered "MARGINAL".
#: Configurable at module level; 0.8 means scores > 80% of threshold are marginal.
_MARGINAL_THRESHOLD_FRACTION: float = 0.8


@dataclass
class PredictionResult:
    """Container for a circuit-breaker-mediated prediction.

    Attributes:
        prediction: Model's predicted class index. None if circuit is OPEN.
        confidence: Model's confidence score (max softmax prob). None if blocked.
        brittleness_score: UI-SumRank brittleness score (0 = robust, 1 = brittle).
        circuit_state: State of the circuit when prediction was made.
        is_blocked: True if the circuit prevented the prediction.
        class_threshold: The threshold used for this prediction's class.
        timestamp: Unix timestamp of the prediction.
        metadata: Optional additional metadata dict.
        marginal_fraction: Fraction of threshold that defines the MARGINAL zone
            (default: 0.8, i.e. scores > 80% of threshold are "MARGINAL").
    """

    prediction: Optional[int]
    confidence: Optional[float]
    brittleness_score: float
    circuit_state: CircuitState
    is_blocked: bool
    class_threshold: float
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    marginal_fraction: float = field(default=_MARGINAL_THRESHOLD_FRACTION)

    @property
    def reliability_label(self) -> str:
        if self.is_blocked:
            return "UNRELIABLE (blocked)"
        elif self.brittleness_score > self.class_threshold * self.marginal_fraction:
            return "MARGINAL (near threshold)"
        else:
            return "RELIABLE"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction": self.prediction,
            "confidence": self.confidence,
            "brittleness_score": self.brittleness_score,
            "circuit_state": self.circuit_state.name,
            "is_blocked": self.is_blocked,
            "class_threshold": self.class_threshold,
            "timestamp": self.timestamp,
            "reliability_label": self.reliability_label,
            **self.metadata,
        }


class MetamorphicCircuitBreaker:
    """Runtime Metamorphic Circuit Breaker for vision model reliability.

    Wraps any vision model and intercepts predictions to detect
    transform-brittleness using UI-SumRank scoring. Unreliable predictions
    are blocked (circuit OPEN) to prevent propagation to downstream systems.

    Args:
        model: PyTorch vision model to wrap.
        brittleness_detector: BrittlenessDetector instance for scoring.
        threshold_manager: ThresholdManager for per-class trip thresholds.
        open_timeout_seconds: Time in OPEN state before probing recovery.
        half_open_max_probes: Max successful probes before resetting to CLOSED.
        consecutive_failures_to_open: Number of consecutive brittleness detections
            needed to trip the circuit from CLOSED to OPEN.

    Example:
        >>> detector = BrittlenessDetector(model, model.layer4[-1])
        >>> threshold = ThresholdManager(mode='percentile', percentile=0.8)
        >>> threshold.calibrate(calibration_scores, calibration_classes)
        >>> cb = MetamorphicCircuitBreaker(
        ...     model, detector, threshold,
        ...     open_timeout_seconds=60,
        ...     consecutive_failures_to_open=3
        ... )
        >>> result = cb.predict(image, preprocess)
        >>> if result.is_blocked:
        ...     print("Prediction unreliable — defer to human review")
        ... else:
        ...     print(f"Class: {result.prediction}, Confidence: {result.confidence:.2%}")
    """

    def __init__(
        self,
        model,
        brittleness_detector,
        threshold_manager: ThresholdManager,
        open_timeout_seconds: float = 60.0,
        half_open_max_probes: int = 3,
        consecutive_failures_to_open: int = 3,
        on_state_change: Optional[Callable[[CircuitState, CircuitState, str], None]] = None,
        max_history: int = 10_000,
    ) -> None:
        self.model = model
        self.detector = brittleness_detector
        self.threshold_manager = threshold_manager
        self.open_timeout_seconds = open_timeout_seconds
        self.half_open_max_probes = half_open_max_probes
        self.consecutive_failures_to_open = consecutive_failures_to_open
        self._on_state_change_callback = on_state_change
        self.max_history = max_history

        # Thread-safety lock — protects all state mutations
        self._lock = threading.Lock()

        # State machine
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._open_since: Optional[float] = None
        self._half_open_probes: int = 0
        self._half_open_successes: int = 0

        # History & observability
        self._prediction_history: List[PredictionResult] = []
        self._state_change_log: List[Dict] = []

    @property
    def state(self) -> CircuitState:
        """Current circuit state (refreshes timeout check on access)."""
        with self._lock:
            self._check_timeout()
            return self._state

    def predict(
        self,
        image: Image.Image,
        preprocess_transform: callable,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PredictionResult:
        """Make a circuit-breaker-mediated prediction.

        Args:
            image: Input PIL image.
            preprocess_transform: Preprocessing pipeline for the model.
            metadata: Optional dict of additional context to attach to result.

        Returns:
            PredictionResult containing prediction (or None if blocked),
            brittleness score, and circuit state.
        """
        with self._lock:
            self._check_timeout()
            current_state = self._state

            # OPEN state: block all predictions
            if current_state == CircuitState.OPEN:
                result = PredictionResult(
                    prediction=None,
                    confidence=None,
                    brittleness_score=float("inf"),
                    circuit_state=current_state,
                    is_blocked=True,
                    class_threshold=self.threshold_manager.global_threshold,
                    metadata=metadata or {},
                )
                self._append_history(result)
                logger.warning("Circuit OPEN — prediction blocked.")
                return result

        # CLOSED or HALF-OPEN: run model inference OUTSIDE the lock
        # (inference can be slow; holding the lock during inference would
        # block all concurrent requests unnecessarily)
        model_output = self.detector.get_prediction(image, preprocess_transform)
        predicted_class = int(model_output["class"])
        confidence = float(model_output["confidence"])

        brittleness_score = self.detector.score(image, preprocess_transform)
        threshold = self.threshold_manager.get_threshold(predicted_class)
        is_brittle = self.threshold_manager.is_above_threshold(
            brittleness_score, predicted_class
        )

        with self._lock:
            # Re-check state after inference (may have changed while running)
            current_state = self._state
            if current_state == CircuitState.HALF_OPEN:
                result = self._handle_half_open(
                    predicted_class, confidence, brittleness_score,
                    threshold, is_brittle, metadata
                )
            elif current_state == CircuitState.CLOSED:
                result = self._handle_closed(
                    predicted_class, confidence, brittleness_score,
                    threshold, is_brittle, metadata
                )
            else:
                # Became OPEN during inference — block this result
                result = PredictionResult(
                    prediction=None,
                    confidence=None,
                    brittleness_score=brittleness_score,
                    circuit_state=CircuitState.OPEN,
                    is_blocked=True,
                    class_threshold=threshold,
                    metadata=metadata or {},
                )

            self._append_history(result)
        return result

    def _handle_closed(
        self,
        predicted_class: int,
        confidence: float,
        brittleness_score: float,
        threshold: float,
        is_brittle: bool,
        metadata: Optional[Dict],
    ) -> PredictionResult:
        """Handle prediction in CLOSED state."""
        if is_brittle:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.consecutive_failures_to_open:
                self._transition(CircuitState.OPEN, "Consecutive brittleness threshold exceeded")
                return PredictionResult(
                    prediction=None,
                    confidence=None,
                    brittleness_score=brittleness_score,
                    circuit_state=CircuitState.OPEN,
                    is_blocked=True,
                    class_threshold=threshold,
                    metadata=metadata or {},
                )
        else:
            self._consecutive_failures = 0

        return PredictionResult(
            prediction=predicted_class,
            confidence=confidence,
            brittleness_score=brittleness_score,
            circuit_state=CircuitState.CLOSED,
            is_blocked=False,
            class_threshold=threshold,
            metadata=metadata or {},
        )

    def _handle_half_open(
        self,
        predicted_class: int,
        confidence: float,
        brittleness_score: float,
        threshold: float,
        is_brittle: bool,
        metadata: Optional[Dict],
    ) -> PredictionResult:
        """Handle prediction in HALF-OPEN state."""
        self._half_open_probes += 1

        if is_brittle:
            # Probe failed → go back to OPEN
            self._consecutive_failures = 0
            self._half_open_probes = 0
            self._half_open_successes = 0
            self._transition(CircuitState.OPEN, "Half-open probe failed — returning to OPEN")
            return PredictionResult(
                prediction=None,
                confidence=None,
                brittleness_score=brittleness_score,
                circuit_state=CircuitState.OPEN,
                is_blocked=True,
                class_threshold=threshold,
                metadata=metadata or {},
            )
        else:
            self._half_open_successes += 1
            if self._half_open_successes >= self.half_open_max_probes:
                # Enough successful probes → reset to CLOSED
                self._consecutive_failures = 0
                self._half_open_probes = 0
                self._half_open_successes = 0
                self._transition(CircuitState.CLOSED, "Recovery confirmed — resetting to CLOSED")

        return PredictionResult(
            prediction=predicted_class,
            confidence=confidence,
            brittleness_score=brittleness_score,
            circuit_state=self._state,
            is_blocked=False,
            class_threshold=threshold,
            metadata=metadata or {},
        )

    def _append_history(self, result: "PredictionResult") -> None:
        """Append a result to prediction history, capping at max_history."""
        self._prediction_history.append(result)
        if len(self._prediction_history) > self.max_history:
            # Drop oldest entries (keep a ring-buffer of the latest max_history)
            self._prediction_history = self._prediction_history[-self.max_history :]

    def _check_timeout(self) -> None:
        """Check if OPEN timeout has expired and transition to HALF-OPEN."""
        if (
            self._state == CircuitState.OPEN
            and self._open_since is not None
            and (time.time() - self._open_since) >= self.open_timeout_seconds
        ):
            self._transition(CircuitState.HALF_OPEN, "Timeout expired — entering HALF-OPEN probe")

    def _transition(self, new_state: CircuitState, reason: str = "") -> None:
        """Perform state transition with logging."""
        old_state = self._state
        if old_state == new_state:
            return

        self._state = new_state

        if new_state == CircuitState.OPEN:
            self._open_since = time.time()
        elif new_state == CircuitState.CLOSED:
            self._open_since = None

        event = {
            "from": old_state.name,
            "to": new_state.name,
            "reason": reason,
            "timestamp": time.time(),
        }
        self._state_change_log.append(event)
        logger.info(f"Circuit Breaker: {old_state.name} → {new_state.name} | {reason}")

        if self._on_state_change_callback:
            self._on_state_change_callback(old_state, new_state, reason)

    def reset(self) -> None:
        """Manually reset the circuit breaker to CLOSED state."""
        with self._lock:
            self._consecutive_failures = 0
            self._half_open_probes = 0
            self._half_open_successes = 0
            self._open_since = None
            self._transition(CircuitState.CLOSED, "Manual reset")

    def get_statistics(self) -> Dict[str, Any]:
        """Return observability statistics about the circuit breaker.

        Calls ``_check_timeout()`` first to ensure the returned state
        reflects any expired OPEN timeouts (avoids stale state reporting).

        Returns:
            Dict with total predictions, blocked count, trip events, etc.
        """
        self._check_timeout()  # Refresh state before reading
        total = len(self._prediction_history)
        blocked = sum(1 for r in self._prediction_history if r.is_blocked)
        scores = [r.brittleness_score for r in self._prediction_history
                  if r.brittleness_score != float("inf")]

        return {
            "current_state": self._state.name,
            "total_predictions": total,
            "blocked_predictions": blocked,
            "pass_through_predictions": total - blocked,
            "block_rate": blocked / total if total > 0 else 0.0,
            "mean_brittleness_score": float(np.mean(scores)) if scores else 0.0,
            "max_brittleness_score": float(np.max(scores)) if scores else 0.0,
            "consecutive_failures": self._consecutive_failures,
            "state_change_events": len(self._state_change_log),
            "trip_events": [e for e in self._state_change_log
                           if e["to"] == CircuitState.OPEN.name],
        }

    @property
    def prediction_history(self) -> List[PredictionResult]:
        return list(self._prediction_history)

    @property
    def state_change_log(self) -> List[Dict]:
        return list(self._state_change_log)

    def __repr__(self) -> str:
        return (
            f"MetamorphicCircuitBreaker("
            f"state={self._state.name}, "
            f"failures={self._consecutive_failures}, "
            f"threshold_to_open={self.consecutive_failures_to_open})"
        )
