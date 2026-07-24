"""
Geometric Metamorphic Relations
================================
MRs based on spatial/geometric transformations of images.
These preserve semantic content and are thus label-preserving
for most image classification tasks.

MRs defined here:
    - MR1_Rotation:      Small angle rotation
    - MR2_HorizontalFlip: Horizontal mirroring
    - MR3_Zoom:          Center crop and resize (zoom in)
"""

from typing import Optional
import numpy as np
from PIL import Image

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation


class MR1_Rotation(MetamorphicRelation):
    """MR1: Small-Angle Rotation.

    Rotates the image by a small angle. A robust model should produce
    the same class prediction (invariance property).

    Relation:
        ∀x: predict(rotate(x, θ)) == predict(x)  for small θ

    Args:
        angle: Rotation angle in degrees (default: 15).
        expand: Whether to expand the output image to hold the rotated image.
        fill_color: Color to fill the background after rotation.
    """

    def __init__(
        self,
        angle: float = 15.0,
        expand: bool = False,
        fill_color: int = 0,
    ) -> None:
        super().__init__(
            name="MR1_Rotation",
            description=f"Rotate image by {angle} degrees",
            params={"angle": angle, "expand": expand, "fill_color": fill_color},
            is_label_preserving=True,
        )
        self.angle = angle
        self.expand = expand
        self.fill_color = fill_color

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply rotation transformation.

        Args:
            image: Input PIL image.

        Returns:
            Rotated PIL image.
        """
        return image.rotate(
            self.angle,
            expand=self.expand,
            fillcolor=self.fill_color,
            resample=Image.Resampling.BILINEAR,
        )


class MR2_HorizontalFlip(MetamorphicRelation):
    """MR2: Horizontal Flip.

    Flips the image horizontally (mirror). Label-preserving for most
    symmetric classes (cats, dogs, vehicles). May NOT be label-preserving
    for asymmetric classes (e.g., digits in MNIST). Use class-adaptive
    filtering to exclude non-symmetric classes.

    Relation:
        ∀x ∈ symmetric_classes: predict(hflip(x)) == predict(x)

    Args:
        class_symmetric: Optional list of class indices considered symmetric.
            If None, assumes all classes are symmetric.
    """

    def __init__(self, class_symmetric: Optional[list] = None) -> None:
        super().__init__(
            name="MR2_HorizontalFlip",
            description="Horizontal (left-right) flip of the image",
            params={"class_symmetric": class_symmetric},
            is_label_preserving=True,
        )
        self.class_symmetric = class_symmetric

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply horizontal flip transformation.

        Args:
            image: Input PIL image.

        Returns:
            Horizontally flipped PIL image.
        """
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    def is_applicable_for_class(self, class_idx: int) -> bool:
        """Check if this MR is applicable for a given class.

        Args:
            class_idx: Integer class index.

        Returns:
            True if MR is applicable (class is symmetric).
        """
        if self.class_symmetric is None:
            return True
        return class_idx in self.class_symmetric


class MR3_Zoom(MetamorphicRelation):
    """MR3: Center Crop Zoom.

    Crops the center of the image and resizes back to original dimensions.
    Simulates camera zoom-in. A robust model should maintain predictions
    when the object is still visible and centered.

    Relation:
        ∀x: predict(zoom(x, factor)) == predict(x)  for moderate factors

    Args:
        zoom_factor: Fraction of original image to keep (default: 0.8).
            0.8 means crop to 80% of width/height, then resize back.
    """

    def __init__(self, zoom_factor: float = 0.8) -> None:
        if not 0.1 <= zoom_factor < 1.0:
            raise ValueError("zoom_factor must be in range [0.1, 1.0)")
        super().__init__(
            name="MR3_Zoom",
            description=f"Center crop and resize (zoom factor={zoom_factor})",
            params={"zoom_factor": zoom_factor},
            is_label_preserving=True,
        )
        self.zoom_factor = zoom_factor

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply center crop zoom transformation.

        Args:
            image: Input PIL image.

        Returns:
            Zoomed PIL image (same size as input).
        """
        w, h = image.size
        crop_w = int(w * self.zoom_factor)
        crop_h = int(h * self.zoom_factor)
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2
        right = left + crop_w
        bottom = top + crop_h
        cropped = image.crop((left, top, right, bottom))
        return cropped.resize((w, h), Image.Resampling.LANCZOS)
