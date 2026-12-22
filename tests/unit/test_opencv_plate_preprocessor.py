"""Tests for independently configured enhancement operations."""

from typing import cast

import numpy as np
import pytest

from anpr.application.exceptions import InvalidInputError, MediaProcessingError
from anpr.application.interfaces import ImagePreprocessor
from anpr.application.models import ImageArray, validate_plate_image
from anpr.infrastructure.preprocessing.opencv import OpenCVPlatePreprocessor


def test_resize_preserves_aspect_ratio_and_source_pixels() -> None:
    image = np.arange(10 * 30 * 3, dtype=np.uint8).reshape(10, 30, 3)
    original = image.copy()
    preprocessor: ImagePreprocessor = OpenCVPlatePreprocessor(target_height=30, max_width=120)
    enhanced = preprocessor.preprocess(image)
    assert enhanced.shape == (30, 90)
    assert enhanced.dtype == np.uint8
    assert np.array_equal(image, original)


def test_width_limit_preserves_aspect_ratio() -> None:
    image = np.zeros((10, 40, 3), dtype=np.uint8)
    preprocessor = OpenCVPlatePreprocessor(target_height=100, max_width=80, grayscale=False)
    assert preprocessor.preprocess(image).shape == (20, 80, 3)


def test_unchanged_bgr_image_does_not_require_copy() -> None:
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    preprocessor = OpenCVPlatePreprocessor(target_height=10, max_width=30, grayscale=False)
    assert preprocessor.preprocess(image) is image


def test_optional_enhancements_return_valid_grayscale() -> None:
    image = np.arange(16 * 40, dtype=np.uint8).reshape(16, 40)
    original = image.copy()
    preprocessor = OpenCVPlatePreprocessor(
        target_height=32,
        max_width=128,
        clahe=True,
        denoise=True,
        sharpen=True,
        adaptive_threshold=True,
    )
    result = preprocessor.preprocess(image)
    validate_plate_image(result)
    assert result.shape == (32, 80)
    assert set(np.unique(result)) <= {0, 255}
    assert np.array_equal(image, original)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        np.zeros((0, 4), dtype=np.uint8),
        np.zeros((3, 4, 4), dtype=np.uint8),
        np.zeros((3, 4), dtype=np.float32),
    ],
)
def test_invalid_plate_inputs(invalid: object) -> None:
    processor = OpenCVPlatePreprocessor(target_height=64, max_width=128)
    with pytest.raises(InvalidInputError):
        processor.preprocess(cast(ImageArray, invalid))


def test_adaptive_threshold_rejects_impossibly_small_crop() -> None:
    processor = OpenCVPlatePreprocessor(target_height=1, max_width=1, adaptive_threshold=True)
    with pytest.raises(MediaProcessingError, match="too small"):
        processor.preprocess(np.zeros((10, 10), dtype=np.uint8))
