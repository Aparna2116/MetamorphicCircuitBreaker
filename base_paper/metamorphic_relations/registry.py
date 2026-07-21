"""
Metamorphic Relation Registry
==============================
Centralized registry for discovering and managing all MR implementations.
Supports registration of custom MRs and retrieval by name or tag.
"""

from typing import Dict, List, Optional, Type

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


# Default set of MRs from the base paper
_DEFAULT_MRS = [
    MR1_Rotation(angle=15.0),
    MR2_HorizontalFlip(),
    MR3_Zoom(zoom_factor=0.8),
    MR4_Brightness(brightness_factor=1.5, contrast_factor=1.2),
    MR5_GaussianNoise(mean=0.0, std=0.05),
    MR6_GaussianBlur(radius=2.0),
    MR7_Sharpening(sharpness_factor=2.0),
    MR8_Saturation(saturation_factor=0.5),
]


class MRRegistry:
    """Registry for metamorphic relations.

    Allows dynamic registration and retrieval of MRs by name.
    Comes pre-populated with all 8 MRs from the base paper.

    Example:
        >>> registry = MRRegistry()
        >>> all_mrs = registry.get_all()
        >>> rotation_mr = registry.get("MR1_Rotation")
        >>> registry.register(MyCustomMR())
    """

    def __init__(self, use_defaults: bool = True) -> None:
        self._registry: Dict[str, MetamorphicRelation] = {}
        if use_defaults:
            for mr in _DEFAULT_MRS:
                self.register(mr)

    def register(self, mr: MetamorphicRelation) -> None:
        """Register a metamorphic relation.

        Args:
            mr: MetamorphicRelation instance to register.

        Raises:
            ValueError: If an MR with the same name is already registered.
        """
        if mr.name in self._registry:
            raise ValueError(
                f"MR '{mr.name}' is already registered. "
                "Use a unique name or call unregister() first."
            )
        self._registry[mr.name] = mr

    def unregister(self, name: str) -> None:
        """Unregister an MR by name.

        Args:
            name: Name of the MR to remove.

        Raises:
            KeyError: If the MR name is not found.
        """
        if name not in self._registry:
            raise KeyError(f"MR '{name}' not found in registry.")
        del self._registry[name]

    def get(self, name: str) -> MetamorphicRelation:
        """Retrieve a registered MR by name.

        Args:
            name: Registered name of the MR.

        Returns:
            The MetamorphicRelation instance.

        Raises:
            KeyError: If the name is not registered.
        """
        if name not in self._registry:
            raise KeyError(
                f"MR '{name}' not found. Available MRs: {list(self._registry.keys())}"
            )
        return self._registry[name]

    def get_all(self) -> List[MetamorphicRelation]:
        """Get all registered MRs.

        Returns:
            List of all MetamorphicRelation instances in registration order.
        """
        return list(self._registry.values())

    def get_label_preserving(self) -> List[MetamorphicRelation]:
        """Get only label-preserving MRs.

        Returns:
            List of MRs where is_label_preserving == True.
        """
        return [mr for mr in self._registry.values() if mr.is_label_preserving]

    def list_names(self) -> List[str]:
        """List all registered MR names.

        Returns:
            List of MR name strings.
        """
        return list(self._registry.keys())

    def __len__(self) -> int:
        return len(self._registry)

    def __repr__(self) -> str:
        return f"MRRegistry({list(self._registry.keys())})"
