"""Immutable ANPR records with explicit coordinate, confidence, and time conventions."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import PureWindowsPath
from sys import float_info

from anpr.domain.exceptions import InvalidDomainDataError


def _validate_confidence(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise InvalidDomainDataError(f"{field_name} must be a finite number between 0 and 1")


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """A non-empty rectangle in original-frame pixel coordinates.

    The origin is the top-left pixel. The x1 and y1 edges are inclusive.
    The x2 and y2 edges are exclusive, matching image slicing conventions. Coordinates
    are non-negative integers. The detector clips them to the frame dimensions.
    """

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        coordinates = (self.x1, self.y1, self.x2, self.y2)
        if any(type(coordinate) is not int for coordinate in coordinates):
            raise InvalidDomainDataError("bounding box coordinates must be integers")
        if self.x1 < 0 or self.y1 < 0:
            raise InvalidDomainDataError("bounding box coordinates must be non-negative")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise InvalidDomainDataError("bounding box must have positive width and height")

    @property
    def width(self) -> int:
        """Return the rectangle width in pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Return the rectangle height in pixels."""
        return self.y2 - self.y1


@dataclass(frozen=True, slots=True)
class Detection:
    """A plate detection with an original-frame bounding box and confidence in [0, 1]."""

    bounding_box: BoundingBox
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.bounding_box, BoundingBox):
            raise InvalidDomainDataError("detection requires a BoundingBox")
        _validate_confidence(self.confidence, "detection confidence")


@dataclass(frozen=True, slots=True)
class OCRResult:
    """Recognized raw text and confidence in [0, 1], before normalization."""

    raw_text: str
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.raw_text, str) or not self.raw_text.strip():
            raise InvalidDomainDataError("recognized text must contain non-whitespace characters")
        _validate_confidence(self.confidence, "OCR confidence")


@dataclass(frozen=True, slots=True)
class FrameMetadata:
    """Source metadata shared by image and video observations.

    Images have a source filename and no frame number or video timestamp.
    Video frame numbers are one-based indices in the original, unsampled video.
    Video timestamps are elapsed seconds from the start when available.
    """

    source_filename: str
    frame_number: int | None = None
    video_timestamp_seconds: float | None = None

    def __post_init__(self) -> None:
        filename = self.source_filename
        if (
            not isinstance(filename, str)
            or not filename.strip()
            or filename in {".", ".."}
            or PureWindowsPath(filename).name != filename
            or any(ord(character) < 32 for character in filename)
        ):
            raise InvalidDomainDataError("source filename must be a non-empty filename")

        if self.frame_number is not None and (
            type(self.frame_number) is not int or self.frame_number < 1
        ):
            raise InvalidDomainDataError("video frame number must be a positive integer")

        timestamp = self.video_timestamp_seconds
        if timestamp is not None:
            if self.frame_number is None:
                raise InvalidDomainDataError("video timestamp requires a video frame number")
            if (
                isinstance(timestamp, bool)
                or not isinstance(timestamp, (int, float))
                or not 0.0 <= timestamp <= float_info.max
            ):
                raise InvalidDomainDataError("video timestamp must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class PlateEvent:
    """An accepted registration observation with detection and source details.

    The registration number uses uppercase alphanumeric characters without
    separators. Registration-format policies are applied before construction.
    The processing timestamp is timezone-aware with a UTC offset of zero.
    """

    registration_number: str
    detection: Detection
    ocr_confidence: float
    metadata: FrameMetadata
    processed_at_utc: datetime

    def __post_init__(self) -> None:
        number = self.registration_number
        if not isinstance(number, str) or not number.isalnum() or number != number.upper():
            raise InvalidDomainDataError("registration number must be uppercase and alphanumeric")
        if not isinstance(self.detection, Detection):
            raise InvalidDomainDataError("plate event requires a Detection")
        _validate_confidence(self.ocr_confidence, "OCR confidence")
        if not isinstance(self.metadata, FrameMetadata):
            raise InvalidDomainDataError("plate event requires FrameMetadata")
        timestamp = self.processed_at_utc
        if not isinstance(timestamp, datetime) or timestamp.utcoffset() != timedelta(0):
            raise InvalidDomainDataError("processing timestamp must be timezone-aware UTC")
