"""Original-resolution crop geometry and input ownership tests."""

from typing import cast

import numpy as np
import pytest

from anpr.application.exceptions import InvalidInputError
from anpr.application.models import ImageArray
from anpr.application.plate_extraction import extract_plate
from anpr.domain.models import BoundingBox


def test_original_resolution_crop_is_a_view() -> None:
    image = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    original = image.copy()
    crop = extract_plate(image, BoundingBox(5, 4, 20, 12), 0.0)
    assert np.array_equal(crop, image[4:12, 5:20])
    assert np.shares_memory(crop, image)
    assert np.array_equal(image, original)


def test_padding_is_applied_per_side() -> None:
    image = np.zeros((40, 50, 3), dtype=np.uint8)
    crop = extract_plate(image, BoundingBox(10, 10, 30, 20), 0.2)
    assert crop.shape == (14, 28, 3)


def test_padding_and_partially_outside_box_are_clipped() -> None:
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    assert extract_plate(image, BoundingBox(0, 0, 10, 8), 0.5).shape == (10, 12, 3)
    assert extract_plate(image, BoundingBox(9, 8, 18, 16), 0.0).shape == (2, 3, 3)


def test_completely_outside_box_is_rejected() -> None:
    with pytest.raises(InvalidInputError, match="outside"):
        extract_plate(np.zeros((5, 5, 3), dtype=np.uint8), BoundingBox(5, 5, 8, 8), 1.0)


@pytest.mark.parametrize("padding", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_crop_padding(padding: float) -> None:
    with pytest.raises(InvalidInputError, match="padding"):
        extract_plate(np.zeros((5, 5, 3), dtype=np.uint8), BoundingBox(0, 0, 3, 3), padding)


def test_invalid_image_and_box_are_rejected() -> None:
    with pytest.raises(InvalidInputError):
        extract_plate(cast(ImageArray, np.zeros((0, 5, 3))), BoundingBox(0, 0, 1, 1), 0.0)
    with pytest.raises(InvalidInputError, match="BoundingBox"):
        extract_plate(np.zeros((5, 5, 3), dtype=np.uint8), cast(BoundingBox, None), 0.0)
