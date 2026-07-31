"""
Photometric Metamorphic Relations
===================================
MRs based on pixel-level appearance changes (color, intensity, noise).
These preserve spatial structure and should be label-preserving.

MRs defined here:
    - MR4_Brightness:     Brightness/contrast adjustment
    - MR5_GaussianNoise:  Additive Gaussian noise
    - MR6_GaussianBlur:   Gaussian blur (low-pass filter)
    - MR7_Sharpening:     Unsharp masking (high-pass enhancement)
    - MR8_Saturation:     Color saturation adjustment
"""

from typing import Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from base_paper.metamorphic_relations.base_mr import MetamorphicRelation


class MR4_Brightness(MetamorphicRelation):
    """MR4: Brightness/Contrast Adjustment.

    Adjusts image brightness using PIL's ImageEnhance. A factor > 1 increases
    brightness; < 1 decreases it. Robust models should maintain predictions
    under mild brightness shifts (simulating lighting changes).

    Relation:
        ∀x: predict(brightness(x, α)) == predict(x)  for α ∈ [0.6, 1.4]

    Args:
        brightness_factor: Multiplier for brightness (default: 1.5).
        contrast_factor: Multiplier for contrast (default: 1.2).
    """

    def __init__(
        self,
        brightness_factor: float = 1.5,
        contrast_factor: float = 1.2,
    ) -> None:
        super().__init__(
            name="MR4_Brightness",
            description=f"Brightness×{brightness_factor}, Contrast×{contrast_factor}",
            params={
                "brightness_factor": brightness_factor,
                "contrast_factor": contrast_factor,
            },
            is_label_preserving=True,
        )
        self.brightness_factor = brightness_factor
        self.contrast_factor = contrast_factor

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply brightness and contrast adjustment.

        Args:
            image: Input PIL image.

        Returns:
            Brightness/contrast adjusted PIL image.
        """
        image = ImageEnhance.Brightness(image).enhance(self.brightness_factor)
        image = ImageEnhance.Contrast(image).enhance(self.contrast_factor)
        return image


class MR5_GaussianNoise(MetamorphicRelation):
    """MR5: Additive Gaussian Noise.

    Adds zero-mean Gaussian noise to the image. This simulates sensor noise
    and mild corruption. Robust models should maintain predictions.

    Relation:
        ∀x: predict(x + ε) == predict(x)  where ε ~ N(0, σ²)

    Args:
        mean: Mean of Gaussian noise distribution (default: 0.0).
        std: Standard deviation of noise (default: 0.05, relative to [0,1]).
        seed: Fixed random seed for reproducibility. A fresh RNG is created
            from this seed on every apply() call so the noise pattern is
            identical regardless of how many times this MR has previously
            been applied (stateless design — no cross-run RNG bleed).
    """

    def __init__(
        self,
        mean: float = 0.0,
        std: float = 0.05,
        seed: int = 42,
    ) -> None:
        super().__init__(
            name="MR5_GaussianNoise",
            description=f"Additive Gaussian noise (mean={mean}, std={std})",
            params={"mean": mean, "std": std, "seed": seed},
            is_label_preserving=True,
        )
        self.mean = mean
        self.std = std
        # Store seed only — do NOT keep a stateful RNG object here.
        # A fresh RNG is created from this seed inside apply() so the
        # noise pattern is deterministic and independent of call history.
        self._seed = seed
        # Keep self.rng as a public alias for backward-compatibility
        # (read-only; advancing it externally has no effect on apply()).
        self.rng = np.random.default_rng(seed)

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply additive Gaussian noise (stateless — deterministic per call).

        A fresh RNG is seeded from ``self._seed`` on every invocation so the
        same noise pattern is added regardless of how many times this method
        has been called before (fixes cross-run RNG state bleed).

        Args:
            image: Input PIL image.

        Returns:
            Noisy PIL image (clipped to valid range).
        """
        img_array = np.array(image, dtype=np.float32) / 255.0
        # Create a fresh, stateless RNG every call — identical noise every time.
        rng = np.random.default_rng(self._seed)
        noise = rng.normal(self.mean, self.std, img_array.shape).astype(np.float32)
        noisy = np.clip(img_array + noise, 0.0, 1.0)
        return Image.fromarray((noisy * 255).astype(np.uint8))


class MR6_GaussianBlur(MetamorphicRelation):
    """MR6: Gaussian Blur.

    Applies Gaussian blur (low-pass filter) to the image. Simulates
    out-of-focus or motion blur. Robust models should maintain predictions
    under mild blur.

    Relation:
        ∀x: predict(blur(x, σ)) == predict(x)  for mild σ

    Args:
        radius: Blur radius (default: 2). Higher = more blur.
    """

    def __init__(self, radius: float = 2.0) -> None:
        super().__init__(
            name="MR6_GaussianBlur",
            description=f"Gaussian blur with radius={radius}",
            params={"radius": radius},
            is_label_preserving=True,
        )
        self.radius = radius

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply Gaussian blur.

        Args:
            image: Input PIL image.

        Returns:
            Blurred PIL image.
        """
        return image.filter(ImageFilter.GaussianBlur(radius=self.radius))


class MR7_Sharpening(MetamorphicRelation):
    """MR7: Image Sharpening (Unsharp Masking).

    Enhances image edges and fine details using unsharp masking.
    Simulates sharpened camera output or post-processing. A robust
    model should be insensitive to sharpness level.

    Relation:
        ∀x: predict(sharpen(x, α)) == predict(x)  for moderate α

    Args:
        sharpness_factor: Enhancement factor (default: 2.0).
            1.0 = original, 2.0 = double sharpness.
    """

    def __init__(self, sharpness_factor: float = 2.0) -> None:
        super().__init__(
            name="MR7_Sharpening",
            description=f"Unsharp masking, sharpness factor={sharpness_factor}",
            params={"sharpness_factor": sharpness_factor},
            is_label_preserving=True,
        )
        self.sharpness_factor = sharpness_factor

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply sharpening enhancement.

        Args:
            image: Input PIL image.

        Returns:
            Sharpened PIL image.
        """
        return ImageEnhance.Sharpness(image).enhance(self.sharpness_factor)


class MR8_Saturation(MetamorphicRelation):
    """MR8: Color Saturation Adjustment.

    Adjusts the color saturation using PIL's ImageEnhance. Simulates
    different camera color profiles or display settings. A robust model
    should maintain predictions under moderate saturation changes.

    Relation:
        ∀x: predict(saturate(x, α)) == predict(x)  for α ∈ [0.5, 2.0]

    Args:
        saturation_factor: Multiplier for saturation (default: 0.5).
            0.0 = grayscale, 1.0 = original, >1.0 = oversaturated.
    """

    def __init__(self, saturation_factor: float = 0.5) -> None:
        super().__init__(
            name="MR8_Saturation",
            description=f"Color saturation × {saturation_factor}",
            params={"saturation_factor": saturation_factor},
            is_label_preserving=True,
        )
        self.saturation_factor = saturation_factor

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply saturation adjustment.

        Args:
            image: Input PIL image.

        Returns:
            Saturation-adjusted PIL image.
        """
        return ImageEnhance.Color(image).enhance(self.saturation_factor)
