"""EasyOCR English plate recognizer with geometry-based reading order."""

import logging
import math
import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from pathlib import Path
from statistics import median
from string import ascii_uppercase, digits
from time import perf_counter
from typing import Protocol, cast

import cv2
import torch

from anpr.application.exceptions import ModelInitializationError, RecognitionError
from anpr.application.models import ImageArray, validate_plate_image
from anpr.domain.models import OCRResult
from anpr.infrastructure.device import resolve_device

logger = logging.getLogger(__name__)
PLATE_CHARACTERS = ascii_uppercase + digits


class _Reader(Protocol):
    """Narrow typed boundary around EasyOCR's dynamically typed reader."""

    def readtext(self, image: ImageArray, **options: object) -> Sequence[object]: ...

    def recognize(self, image: ImageArray, **options: object) -> Sequence[object]: ...


def _create_reader(
    model_directory: Path, device: str, download_enabled: bool, *, recognition_only: bool = False
) -> _Reader:
    module = import_module("easyocr")
    reader_factory = cast(Callable[..., _Reader], module.Reader)
    return reader_factory(
        ["en"],
        gpu=False if device == "cpu" else device,
        model_storage_directory=str(model_directory),
        user_network_directory=str(model_directory / "user_network"),
        download_enabled=download_enabled,
        detector=not recognition_only,
        verbose=False,
    )


@dataclass(frozen=True, slots=True)
class _TextRegion:
    text: str
    confidence: float
    left: float
    center_y: float
    height: float

    @property
    def character_count(self) -> int:
        return sum(character in PLATE_CHARACTERS for character in self.text)


def _region_from_prediction(prediction: object) -> _TextRegion | None:
    if not isinstance(prediction, (tuple, list)) or len(prediction) != 3:
        raise RecognitionError("EasyOCR returned a malformed text region")
    points, text, confidence = prediction
    if not isinstance(text, str):
        raise RecognitionError("EasyOCR returned an invalid text value")
    if not any(character in PLATE_CHARACTERS for character in text):
        return None
    if isinstance(confidence, bool) or not isinstance(confidence, Real):
        raise RecognitionError("EasyOCR returned an invalid confidence value")
    confidence_value = float(confidence)
    if not 0.0 <= confidence_value <= 1.0:
        raise RecognitionError("EasyOCR returned an invalid confidence value")
    if not isinstance(points, (tuple, list)) or len(points) != 4:
        raise RecognitionError("EasyOCR returned invalid text geometry")
    coordinates: list[tuple[float, float]] = []
    for point in points:
        if (
            not isinstance(point, (tuple, list))
            or len(point) != 2
            or not all(isinstance(value, Real) and math.isfinite(value) for value in point)
        ):
            raise RecognitionError("EasyOCR returned invalid text coordinates")
        coordinates.append((float(point[0]), float(point[1])))
    xs, ys = zip(*coordinates, strict=True)
    height = max(ys) - min(ys)
    if height <= 0 or max(xs) <= min(xs):
        raise RecognitionError("EasyOCR returned a degenerate text region")
    return _TextRegion(text, confidence_value, min(xs), (min(ys) + max(ys)) / 2, height)


def _combine_regions(predictions: Sequence[object]) -> OCRResult | None:
    """Group vertically aligned regions, then read each row from left to right."""
    regions = [
        region for item in predictions if (region := _region_from_prediction(item)) is not None
    ]
    if not regions:
        return None

    lines: list[list[_TextRegion]] = []
    for region in sorted(regions, key=lambda item: (item.center_y, item.left)):
        if lines:
            line_center = median(item.center_y for item in lines[-1])
            line_height = median(item.height for item in lines[-1])
            if abs(region.center_y - line_center) <= 0.5 * max(region.height, line_height):
                lines[-1].append(region)
                continue
        lines.append([region])

    raw_text = "\n".join(
        " ".join(item.text for item in sorted(line, key=lambda item: item.left)) for line in lines
    )
    # Weight each regional confidence by its recognized alphanumeric character count.
    confidence = sum(item.confidence * item.character_count for item in regions) / sum(
        item.character_count for item in regions
    )
    return OCRResult(raw_text, confidence)


class EasyOCRPlateRecognizer:
    """Reuse one English EasyOCR reader and return standardized raw OCR results."""

    def __init__(
        self,
        model_directory: Path,
        *,
        device: str,
        download_enabled: bool = False,
        recognition_only: bool = False,
    ) -> None:
        started = perf_counter()
        self._device = str(resolve_device(device))
        self._recognition_only = recognition_only
        try:
            if recognition_only:
                self._reader = _create_reader(
                    model_directory.resolve(), self._device, download_enabled, recognition_only=True
                )
            else:
                self._reader = _create_reader(
                    model_directory.resolve(), self._device, download_enabled
                )
        except (
            OSError,
            RuntimeError,
            ValueError,
            ImportError,
            AssertionError,
            pickle.UnpicklingError,
        ) as exc:
            logger.error(
                "EasyOCR model initialization failed",
                extra={"context": {"error_type": type(exc).__name__}},
            )
            raise ModelInitializationError(
                "Unable to initialize the English EasyOCR reader"
            ) from exc
        logger.info(
            "EasyOCR reader initialized",
            extra={
                "context": {
                    "device": self._device,
                    "initialization_ms": (perf_counter() - started) * 1000,
                }
            },
        )

    @property
    def device(self) -> str:
        return self._device

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        """Return raw text in reading order and preserve low scores for the retry policy."""
        validate_plate_image(plate_image)
        started = perf_counter()
        try:
            with torch.inference_mode():
                options = dict(
                    decoder="greedy",
                    allowlist=PLATE_CHARACTERS,
                    detail=1,
                    paragraph=False,
                    batch_size=1,
                    workers=0,
                    contrast_ths=0.0,
                )
                if self._recognition_only:
                    predictions = self._reader.recognize(plate_image, **options)
                else:
                    predictions = self._reader.readtext(plate_image, min_size=3, **options)
            if not isinstance(predictions, (tuple, list)):
                raise RecognitionError("EasyOCR returned an invalid recognition result")
            result = _combine_regions(predictions)
        except (RuntimeError, OSError, ValueError, cv2.error) as exc:
            logger.error(
                "EasyOCR inference failed", extra={"context": {"error_type": type(exc).__name__}}
            )
            raise RecognitionError("EasyOCR plate recognition failed") from exc
        logger.debug(
            "Plate recognition completed",
            extra={
                "context": {
                    "device": self._device,
                    "recognized": result is not None,
                    "confidence": result.confidence if result is not None else None,
                    "recognition_ms": (perf_counter() - started) * 1000,
                }
            },
        )
        return result
