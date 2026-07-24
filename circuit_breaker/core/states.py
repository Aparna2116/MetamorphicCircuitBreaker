"""
Circuit Breaker States
=======================
Defines the three states of the Metamorphic Circuit Breaker,
adapted from the software engineering circuit breaker pattern.

States:
    CLOSED  → Normal operation. Model predictions are trusted and passed through.
    OPEN    → Circuit tripped. Predictions are blocked / flagged as unreliable.
    HALF_OPEN → Recovery probe state. Limited predictions are allowed to test
               whether the model has become reliable for this type of input.
"""

from enum import Enum, auto


class CircuitState(Enum):
    """States of the Metamorphic Circuit Breaker.

    Attributes:
        CLOSED: Normal operation — predictions are trusted.
        OPEN: Circuit tripped — predictions are blocked/flagged.
        HALF_OPEN: Recovery probe — limited predictions pass through.
    """

    CLOSED = auto()
    OPEN = auto()
    HALF_OPEN = auto()

    def __repr__(self) -> str:
        return f"CircuitState.{self.name}"

    @property
    def is_blocking(self) -> bool:
        """Returns True if this state blocks predictions."""
        return self == CircuitState.OPEN

    @property
    def label(self) -> str:
        """Human-readable state label."""
        labels = {
            CircuitState.CLOSED: "✅ CLOSED (trusted)",
            CircuitState.OPEN: "🔴 OPEN (unreliable — blocked)",
            CircuitState.HALF_OPEN: "🟡 HALF-OPEN (probing recovery)",
        }
        return labels[self]


class CircuitEvent(Enum):
    """Events that trigger circuit state transitions.

    Attributes:
        BRITTLENESS_DETECTED: UI score exceeded threshold → trip to OPEN.
        PROBE_SUCCESS: Half-open probe passed → reset to CLOSED.
        PROBE_FAILURE: Half-open probe failed → return to OPEN.
        RESET: Manual reset → force CLOSED.
        TIMEOUT: OPEN timeout expired → transition to HALF_OPEN.
    """

    BRITTLENESS_DETECTED = auto()
    PROBE_SUCCESS = auto()
    PROBE_FAILURE = auto()
    RESET = auto()
    TIMEOUT = auto()
