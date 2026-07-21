"""
Abstract Base Class for Metamorphic Relations
=============================================
Defines the contract that all MR implementations must follow.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image


class MetamorphicRelation(ABC):
    """Abstract base class for all metamorphic relations (MRs).

    A metamorphic relation specifies how an input image should be transformed
    and what the expected behavioral relationship is between the model's output
    on the original and transformed inputs.

    Subclasses must implement:
        - ``apply``: the actual transformation
        - ``verify_relation``: checks if the MR property holds for given outputs

    Attributes:
        name (str): Human-readable name of the MR.
        description (str): Brief description of the transformation.
        params (dict): Transformation parameters.
        is_label_preserving (bool): Whether the transformation preserves the
            ground-truth label (invariance MR vs. metamorphic MR).
    """

    def __init__(
        self,
        name: str,
        description: str,
        params: Optional[Dict[str, Any]] = None,
        is_label_preserving: bool = True,
    ) -> None:
        self.name = name
        self.description = description
        self.params = params or {}
        self.is_label_preserving = is_label_preserving

    @abstractmethod
    def apply(self, image: Image.Image) -> Image.Image:
        """Apply the metamorphic transformation to the input image.

        Args:
            image: Input PIL image to transform.

        Returns:
            Transformed PIL image.
        """
        raise NotImplementedError

    def apply_batch(self, images: list) -> list:
        """Apply transformation to a batch of PIL images.

        Args:
            images: List of PIL images.

        Returns:
            List of transformed PIL images.
        """
        return [self.apply(img) for img in images]

    def verify_relation(
        self,
        original_output: np.ndarray,
        transformed_output: np.ndarray,
        tolerance: float = 1e-3,
    ) -> bool:
        """Verify whether the metamorphic relation holds for given outputs.

        For label-preserving MRs, this checks that the predicted class remains
        the same. Override in subclasses for more nuanced relation checking.

        Args:
            original_output: Softmax probabilities for original input.
            transformed_output: Softmax probabilities for transformed input.
            tolerance: Numerical tolerance for comparison.

        Returns:
            True if the relation holds, False otherwise (potential MR violation
            indicating a possible fault in the model).
        """
        if self.is_label_preserving:
            orig_class = np.argmax(original_output)
            trans_class = np.argmax(transformed_output)
            return orig_class == trans_class
        # Default: always satisfied (override for specific checks)
        return True

    def get_violation_score(
        self,
        original_output: np.ndarray,
        transformed_output: np.ndarray,
    ) -> float:
        """Compute a continuous violation score (higher = more violated).

        This is used for soft ranking rather than hard pass/fail decisions.

        Args:
            original_output: Softmax probabilities for original input.
            transformed_output: Softmax probabilities for transformed input.

        Returns:
            Violation score in [0, 1]. 0 means relation fully satisfied.
        """
        # Default: difference in predicted class probability
        orig_class = np.argmax(original_output)
        return abs(
            float(original_output[orig_class]) - float(transformed_output[orig_class])
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', params={self.params})"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize MR configuration to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "params": self.params,
            "is_label_preserving": self.is_label_preserving,
            "class": self.__class__.__name__,
        }
