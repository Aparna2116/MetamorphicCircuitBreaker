"""
Core Transformations Module
============================
High-level wrappers and utilities around the base_paper metamorphic relations,
providing convenient interfaces for applying and composing image transformations
used in test case prioritization and circuit breaker scoring.

This module bridges the base_paper.metamorphic_relations package and the
higher-level prioritization / scoring pipeline in core/.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation
from base_paper.metamorphic_relations.geometric import (
    MR1_Rotation,
    MR2_HorizontalFlip,
    MR3_Zoom,
)
from base_paper.metamorphic_relations.photometric import (
    MR4_Brightness,
    MR5_GaussianNoise,
    MR6_GaussianBlur,
    MR7_Sharpening,
    MR8_Saturation,
)
from base_paper.metamorphic_relations.registry import MRRegistry


# ---------------------------------------------------------------------------
# Pre-configured MR sets
# ---------------------------------------------------------------------------

#: Fast subset used by the circuit breaker (low latency at inference time).
FAST_MR_NAMES = ["MR1_Rotation", "MR4_Brightness", "MR5_GaussianNoise"]

#: Full set of all 8 base-paper MRs for offline experiment runs.
ALL_MR_NAMES = [
    "MR1_Rotation",
    "MR2_HorizontalFlip",
    "MR3_Zoom",
    "MR4_Brightness",
    "MR5_GaussianNoise",
    "MR6_GaussianBlur",
    "MR7_Sharpening",
    "MR8_Saturation",
]


def get_default_registry() -> MRRegistry:
    """Return an MRRegistry pre-populated with all 8 base-paper MRs.

    Returns:
        MRRegistry with default MRs registered.
    """
    return MRRegistry(use_defaults=True)


def get_fast_mrs() -> List[MetamorphicRelation]:
    """Return the fast MR subset used for circuit breaker runtime scoring.

    Uses only geometric + noise MRs that are computationally cheap,
    so they can be applied at inference time without noticeable latency.

    Returns:
        List of three MetamorphicRelation instances.
    """
    registry = get_default_registry()
    return [registry.get(name) for name in FAST_MR_NAMES]


def get_all_mrs() -> List[MetamorphicRelation]:
    """Return all 8 base-paper MRs.

    Returns:
        List of all eight MetamorphicRelation instances.
    """
    registry = get_default_registry()
    return registry.get_all()


def apply_transform(
    image: Image.Image,
    mr: MetamorphicRelation,
) -> Image.Image:
    """Apply a single metamorphic relation to an image.

    Args:
        image: Input PIL image.
        mr: MetamorphicRelation to apply.

    Returns:
        Transformed PIL image.
    """
    return mr.apply(image)


def apply_all_transforms(
    image: Image.Image,
    mrs: Optional[List[MetamorphicRelation]] = None,
) -> Dict[str, Image.Image]:
    """Apply multiple MRs to a single image and return a mapping of name → result.

    Args:
        image: Input PIL image.
        mrs: List of MRs to apply. Defaults to all 8 base-paper MRs.

    Returns:
        Dict mapping MR name to the transformed PIL image.
    """
    if mrs is None:
        mrs = get_all_mrs()
    return {mr.name: mr.apply(image) for mr in mrs}


class TransformPipeline:
    """Chainable transformation pipeline for composing multiple MRs.

    Applies MRs sequentially (output of one becomes input of next).

    Args:
        mrs: Ordered list of MetamorphicRelation instances.

    Example:
        >>> pipeline = TransformPipeline([MR1_Rotation(angle=10), MR6_GaussianBlur(radius=1)])
        >>> result = pipeline.apply(image)
    """

    def __init__(self, mrs: List[MetamorphicRelation]) -> None:
        if not mrs:
            raise ValueError("TransformPipeline requires at least one MR.")
        self.mrs = mrs

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply all MRs in sequence.

        Args:
            image: Input PIL image.

        Returns:
            Transformed PIL image after all MRs applied.
        """
        result = image
        for mr in self.mrs:
            result = mr.apply(result)
        return result

    def apply_batch(self, images: List[Image.Image]) -> List[Image.Image]:
        """Apply pipeline to a list of images.

        Args:
            images: List of PIL images.

        Returns:
            List of transformed PIL images.
        """
        return [self.apply(img) for img in images]

    def __repr__(self) -> str:
        names = [mr.name for mr in self.mrs]
        return f"TransformPipeline({' → '.join(names)})"


def build_mr_from_config(mr_name: str, **params: Any) -> MetamorphicRelation:
    """Instantiate a named MR with custom parameters.

    Args:
        mr_name: One of the 8 standard MR class names, e.g. 'MR1_Rotation'.
        **params: Keyword parameters forwarded to the MR constructor.

    Returns:
        Configured MetamorphicRelation instance.

    Raises:
        ValueError: If mr_name is not recognized.

    Example:
        >>> mr = build_mr_from_config("MR1_Rotation", angle=30.0)
    """
    _MR_CLASS_MAP = {
        "MR1_Rotation": MR1_Rotation,
        "MR2_HorizontalFlip": MR2_HorizontalFlip,
        "MR3_Zoom": MR3_Zoom,
        "MR4_Brightness": MR4_Brightness,
        "MR5_GaussianNoise": MR5_GaussianNoise,
        "MR6_GaussianBlur": MR6_GaussianBlur,
        "MR7_Sharpening": MR7_Sharpening,
        "MR8_Saturation": MR8_Saturation,
    }
    if mr_name not in _MR_CLASS_MAP:
        raise ValueError(
            f"Unknown MR name '{mr_name}'. Available: {list(_MR_CLASS_MAP.keys())}"
        )
    return _MR_CLASS_MAP[mr_name](**params)


def check_mr_violation(
    original_probs: np.ndarray,
    transformed_probs: np.ndarray,
    mr: MetamorphicRelation,
) -> Tuple[bool, float]:
    """Check whether a metamorphic relation is violated for given outputs.

    Args:
        original_probs: Softmax probabilities for the original input.
        transformed_probs: Softmax probabilities for the transformed input.
        mr: The MetamorphicRelation being tested.

    Returns:
        Tuple of (is_violated: bool, violation_score: float).
        violation_score is in [0, 1] where 0 = no violation, 1 = full violation.
    """
    holds = mr.verify_relation(original_probs, transformed_probs)
    score = mr.get_violation_score(original_probs, transformed_probs)
    return (not holds), float(np.clip(score, 0.0, 1.0))
