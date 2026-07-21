"""
Tests for Metamorphic Relations
================================
"""

import pytest
import numpy as np
from PIL import Image

from base_paper.metamorphic_relations.geometric import MR1_Rotation, MR2_HorizontalFlip, MR3_Zoom
from base_paper.metamorphic_relations.photometric import (
    MR4_Brightness, MR5_GaussianNoise, MR6_GaussianBlur, MR7_Sharpening, MR8_Saturation
)
from base_paper.metamorphic_relations.registry import MRRegistry


@pytest.fixture
def sample_image():
    """Create a simple test image."""
    return Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))


class TestGeometricMRs:
    def test_rotation_output_size(self, sample_image):
        mr = MR1_Rotation(angle=15.0)
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_rotation_angle_zero_is_identity(self, sample_image):
        mr = MR1_Rotation(angle=0.0)
        result = mr.apply(sample_image)
        assert np.allclose(np.array(result), np.array(sample_image))

    def test_hflip_output_size(self, sample_image):
        mr = MR2_HorizontalFlip()
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_hflip_double_is_identity(self, sample_image):
        mr = MR2_HorizontalFlip()
        result = mr.apply(mr.apply(sample_image))
        assert np.allclose(np.array(result), np.array(sample_image))

    def test_zoom_output_size(self, sample_image):
        mr = MR3_Zoom(zoom_factor=0.8)
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_zoom_invalid_factor(self):
        with pytest.raises(ValueError):
            MR3_Zoom(zoom_factor=1.5)  # Invalid: must be < 1

    def test_zoom_factor_range(self):
        for factor in [0.5, 0.7, 0.9]:
            mr = MR3_Zoom(zoom_factor=factor)
            assert mr.zoom_factor == factor


class TestPhotometricMRs:
    def test_brightness_output_size(self, sample_image):
        mr = MR4_Brightness(brightness_factor=1.5)
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_gaussian_noise_output_size(self, sample_image):
        mr = MR5_GaussianNoise(std=0.05)
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_gaussian_noise_clipping(self, sample_image):
        mr = MR5_GaussianNoise(std=0.5)  # Large noise
        result = mr.apply(sample_image)
        arr = np.array(result)
        assert arr.min() >= 0 and arr.max() <= 255

    def test_blur_output_size(self, sample_image):
        mr = MR6_GaussianBlur(radius=2.0)
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_sharpening_output_size(self, sample_image):
        mr = MR7_Sharpening(sharpness_factor=2.0)
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_saturation_output_size(self, sample_image):
        mr = MR8_Saturation(saturation_factor=0.5)
        result = mr.apply(sample_image)
        assert result.size == sample_image.size

    def test_saturation_zero_gives_grayscale(self, sample_image):
        """Saturation=0 should produce a gray image (R==G==B)."""
        mr = MR8_Saturation(saturation_factor=0.0)
        result = mr.apply(sample_image)
        arr = np.array(result)
        # R, G, B channels should be equal for pure grayscale
        assert np.allclose(arr[:, :, 0], arr[:, :, 1], atol=2)


class TestMRRegistry:
    def test_default_registry_has_8_mrs(self):
        registry = MRRegistry(use_defaults=True)
        assert len(registry) == 8

    def test_empty_registry(self):
        registry = MRRegistry(use_defaults=False)
        assert len(registry) == 0

    def test_register_and_retrieve(self):
        registry = MRRegistry(use_defaults=False)
        mr = MR1_Rotation(angle=10.0)
        registry.register(mr)
        retrieved = registry.get("MR1_Rotation")
        assert retrieved.name == "MR1_Rotation"

    def test_duplicate_registration_raises(self):
        registry = MRRegistry(use_defaults=False)
        registry.register(MR1_Rotation())
        with pytest.raises(ValueError):
            registry.register(MR1_Rotation())

    def test_get_nonexistent_raises(self):
        registry = MRRegistry(use_defaults=False)
        with pytest.raises(KeyError):
            registry.get("NonExistentMR")

    def test_get_label_preserving(self):
        registry = MRRegistry(use_defaults=True)
        lp_mrs = registry.get_label_preserving()
        assert all(mr.is_label_preserving for mr in lp_mrs)

    def test_list_names(self):
        registry = MRRegistry(use_defaults=True)
        names = registry.list_names()
        assert "MR1_Rotation" in names
        assert "MR8_Saturation" in names
