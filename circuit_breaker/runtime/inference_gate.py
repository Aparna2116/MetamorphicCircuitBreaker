"""
Inference Gate
===============
High-level runtime interface that combines the circuit breaker and model wrapper
into a single predict() call. This is the primary entry point for deployment.

Usage:
    Replace your existing model.predict(image) calls with:
        gate = InferenceGate(model, adapter, threshold_manager)
        result = gate(image)
        if result.is_blocked:
            # Handle unreliable prediction
        else:
            # Use result.prediction safely
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from circuit_breaker.core.circuit_breaker import MetamorphicCircuitBreaker, PredictionResult
from circuit_breaker.core.states import CircuitState
from circuit_breaker.core.threshold_manager import ThresholdManager
from circuit_breaker.detectors.brittleness_detector import BrittlenessDetector

logger = logging.getLogger(__name__)


class InferenceGate:
    """High-level runtime inference gate wrapping the circuit breaker.

    This is the primary user-facing class for deploying the circuit breaker
    in production environments. Provides a simple callable interface that
    replaces direct model inference calls.

    Args:
        model: PyTorch model to protect.
        preprocess_transform: Preprocessing pipeline for the model.
        threshold_manager: Calibrated ThresholdManager instance.
        device: Torch device.
        fast_mrs: MR names for brittleness scoring (fast subset).
        open_timeout_seconds: Timeout before entering HALF-OPEN recovery.
        consecutive_failures_to_open: Trips needed to open circuit.
        on_blocked: Optional callback when a prediction is blocked.
            Signature: callback(image, reason) -> Any

    Example:
        >>> gate = InferenceGate(
        ...     model=resnet,
        ...     preprocess_transform=preprocess,
        ...     threshold_manager=calibrated_tm,
        ...     device='cuda'
        ... )
        >>> # Calibrate thresholds first (one-time setup)
        >>> gate.calibrate(calibration_images)
        >>>
        >>> # Use at inference time
        >>> result = gate(test_image)
        >>> if not result.is_blocked:
        ...     print(f"Safe prediction: class {result.prediction}")
    """

    def __init__(
        self,
        model: nn.Module,
        preprocess_transform: Callable,
        threshold_manager: Optional[ThresholdManager] = None,
        device: str = "cpu",
        fast_mrs: Optional[List[str]] = None,
        open_timeout_seconds: float = 60.0,
        consecutive_failures_to_open: int = 3,
        on_blocked: Optional[Callable] = None,
    ) -> None:
        self.preprocess = preprocess_transform
        self.on_blocked = on_blocked

        # Initialize components
        self.detector = BrittlenessDetector(model, device, fast_mrs)
        self.threshold_manager = threshold_manager or ThresholdManager(
            mode="percentile", percentile=0.8, global_threshold=0.5
        )
        self.circuit_breaker = MetamorphicCircuitBreaker(
            model=model,
            brittleness_detector=self.detector,
            threshold_manager=self.threshold_manager,
            open_timeout_seconds=open_timeout_seconds,
            consecutive_failures_to_open=consecutive_failures_to_open,
            on_state_change=self._on_state_change,
        )

    def __call__(
        self,
        image: Image.Image,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PredictionResult:
        """Run inference through the circuit breaker.

        Args:
            image: Input PIL image.
            metadata: Optional context dict to attach to the result.

        Returns:
            PredictionResult. Check result.is_blocked before using result.prediction.
        """
        result = self.circuit_breaker.predict(image, self.preprocess, metadata)
        if result.is_blocked and self.on_blocked:
            self.on_blocked(image, "Circuit OPEN — prediction blocked")
        return result

    def calibrate(
        self,
        calibration_images: List[Image.Image],
        verbose: bool = True,
    ) -> None:
        """Calibrate class-adaptive thresholds on a representative sample.

        Should be called once with clean (reliable) calibration data before
        deploying the gate on production inputs.

        Args:
            calibration_images: List of representative PIL images.
            verbose: Show progress bar.
        """
        from tqdm import tqdm

        logger.info(f"Calibrating InferenceGate on {len(calibration_images)} images...")
        scores = []
        predicted_classes = []

        iterator = (
            tqdm(calibration_images, desc="Calibrating thresholds")
            if verbose
            else calibration_images
        )
        for img in iterator:
            score = self.detector.score(img, self.preprocess)
            pred = self.detector.get_prediction(img, self.preprocess)
            scores.append(score)
            predicted_classes.append(pred["class"])

        self.threshold_manager.calibrate(np.array(scores), predicted_classes)
        logger.info("Calibration complete.")
        logger.info(self.threshold_manager.summary())

    def _on_state_change(
        self,
        old_state: CircuitState,
        new_state: CircuitState,
        reason: str,
    ) -> None:
        """Internal callback for state change events."""
        logger.warning(
            f"[InferenceGate] Circuit state changed: {old_state.name} → {new_state.name} | {reason}"
        )

    @property
    def state(self) -> CircuitState:
        """Current circuit state."""
        return self.circuit_breaker.state

    def get_statistics(self) -> Dict[str, Any]:
        """Return circuit breaker statistics."""
        return self.circuit_breaker.get_statistics()

    def reset(self) -> None:
        """Manually reset the circuit breaker to CLOSED."""
        self.circuit_breaker.reset()
