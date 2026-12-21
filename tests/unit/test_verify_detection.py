"""Offline tests for verification image reading, annotation, and isolated output."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr.application.exceptions import InvalidInputError
from anpr.application.models import ImageArray
from anpr.domain.models import BoundingBox, Detection
from scripts.verify_detection import annotate_image, read_image, save_verification_images


@pytest.fixture
def image() -> ImageArray:
    return np.full((40, 60, 3), 32, dtype=np.uint8)


@pytest.fixture
def image_file(tmp_path: Path, image: ImageArray) -> Path:
    path = tmp_path / "sample-é.png"
    success, encoded = cv2.imencode(".png", image)
    assert success
    path.write_bytes(encoded.tobytes())
    return path


def test_read_image_preserves_pixels(image_file: Path, image: ImageArray) -> None:
    decoded = read_image(image_file, max_bytes=1024 * 1024, max_pixels=10_000)
    assert np.array_equal(decoded, image)


def test_read_image_rejects_oversized_file(image_file: Path) -> None:
    with pytest.raises(InvalidInputError, match="size limit"):
        read_image(image_file, max_bytes=1, max_pixels=10_000)


def test_read_image_rejects_oversized_dimensions(image_file: Path) -> None:
    with pytest.raises(InvalidInputError, match="pixel limit"):
        read_image(image_file, max_bytes=1024 * 1024, max_pixels=100)


@pytest.mark.parametrize("filename", ["missing.png", "not-an-image.txt"])
def test_read_image_requires_supported_local_file(tmp_path: Path, filename: str) -> None:
    path = tmp_path / filename
    if path.suffix == ".txt":
        path.write_text("not an image", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="supported local image"):
        read_image(path, max_bytes=1024, max_pixels=10_000)


def test_read_image_rejects_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "invalid.png"
    path.write_bytes(b"invalid image data")
    with pytest.raises(InvalidInputError):
        read_image(path, max_bytes=1024, max_pixels=10_000)


def test_annotation_does_not_mutate_source(image: ImageArray) -> None:
    original = image.copy()
    detections = [Detection(BoundingBox(5, 5, 40, 25), 0.8)]

    annotated = annotate_image(image, detections)

    assert np.array_equal(image, original)
    assert not np.array_equal(annotated, original)


def test_verification_outputs_are_isolated_and_crops_match(
    tmp_path: Path, image: ImageArray
) -> None:
    original = image.copy()
    detections = [Detection(BoundingBox(5, 10, 35, 25), 0.8)]

    first = save_verification_images(image, detections, tmp_path)
    second = save_verification_images(image, detections, tmp_path)

    assert first != second
    for directory in (first, second):
        assert (directory / "annotated.png").is_file()
        crop = read_image(directory / "plate_001.png", max_bytes=1024 * 1024, max_pixels=10_000)
        assert np.array_equal(crop, original[10:25, 5:35])
    assert np.array_equal(image, original)
