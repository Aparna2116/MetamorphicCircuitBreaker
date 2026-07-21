"""
Metamorphic Relations Module
============================
Abstract base class and concrete implementations of image metamorphic relations
(MRs) used for oracle-free testing of vision DNNs.

A metamorphic relation defines a pair (x, x') where x' = transform(x) and
the expected behavior relationship between f(x) and f(x') is known a priori
without a ground-truth oracle.
"""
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

__all__ = [
    "MetamorphicRelation",
    "MR1_Rotation",
    "MR2_HorizontalFlip",
    "MR3_Zoom",
    "MR4_Brightness",
    "MR5_GaussianNoise",
    "MR6_GaussianBlur",
    "MR7_Sharpening",
    "MR8_Saturation",
    "MRRegistry",
]
