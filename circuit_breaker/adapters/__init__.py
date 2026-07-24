"""Adapters module."""
from circuit_breaker.adapters.model_wrapper import ModelWrapper
from circuit_breaker.adapters.torchvision_adapter import TorchvisionAdapter
__all__ = ["ModelWrapper", "TorchvisionAdapter"]
