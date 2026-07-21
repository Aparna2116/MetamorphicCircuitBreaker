"""
Metamorphic Circuit Breaker — Runtime Reliability Layer
========================================================
Implements the Circuit Breaker design pattern adapted for machine learning,
preventing unreliable vision model predictions from propagating to users.
"""
from circuit_breaker.core.circuit_breaker import MetamorphicCircuitBreaker
from circuit_breaker.core.states import CircuitState
from circuit_breaker.core.threshold_manager import ThresholdManager

__all__ = ["MetamorphicCircuitBreaker", "CircuitState", "ThresholdManager"]
