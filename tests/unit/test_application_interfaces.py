"""Tests for frame data and structural contracts using lightweight providers."""

from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from anpr.application.exceptions import (
    DetectionError,
    ExportError,
    InvalidInputError,
    MediaProcessingError,
    ModelInitializationError,
    RecognitionError,
)
from anpr.application.interfaces import (
    FrameSource,
    ImagePreprocessor,
    PlateDetector,
    PlateRecognizer,
    ResultExporter,
)
from anpr.application.models import Frame, ImageArray
from anpr.domain.exceptions import ANPRError, InvalidDomainDataError
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult, PlateEvent


class StubDetector:
    def __init__(self, detections: Sequence[Detection]) -> None:
        self.detections = detections

    def detect(self, image: ImageArray) -> Sequence[Detection]:
        return self.detections


class StubRecognizer:
    def __init__(self, result: OCRResult | None) -> None:
        self.result = result

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        return self.result


class IdentityPreprocessor:
    def preprocess(self, plate_image: ImageArray) -> ImageArray:
        return plate_image


class StubFrameSource:
    def __init__(self) -> None:
        self.closed = False
        self.frames_read = 0

    @contextmanager
    def open(self, path: Path) -> Iterator[Iterator[Frame]]:
        self.closed = False
        iterator = self._frames(path)
        try:
            yield iterator
        finally:
            iterator.close()
            self.closed = True

    def _frames(self, path: Path) -> Generator[Frame, None, None]:
        for frame_number in range(1, 4):
            self.frames_read += 1
            yield Frame(
                np.zeros((4, 5, 3), dtype=np.uint8),
                FrameMetadata(path.name, frame_number, (frame_number - 1) * 0.1),
            )


class CountingExporter:
    def __init__(self) -> None:
        self.count = 0
        self.last_event: PlateEvent | None = None

    def export(self, events: Iterable[PlateEvent]) -> None:
        for event in events:
            self.count += 1
            self.last_event = event


@pytest.fixture
def image() -> ImageArray:
    return np.zeros((4, 5, 3), dtype=np.uint8)


def test_frame_contains_image_and_metadata(image: ImageArray) -> None:
    metadata = FrameMetadata("sample.jpg")
    frame = Frame(image, metadata)

    assert frame.image is image
    assert frame.metadata is metadata


@pytest.mark.parametrize(
    "invalid_image",
    [
        np.zeros((4, 5), dtype=np.uint8),
        np.zeros((4, 5, 4), dtype=np.uint8),
        np.zeros((0, 5, 3), dtype=np.uint8),
        np.zeros((4, 0, 3), dtype=np.uint8),
        np.zeros((4, 5, 3), dtype=np.float32),
        None,
    ],
)
def test_frame_rejects_invalid_images(invalid_image: object) -> None:
    with pytest.raises(InvalidInputError, match="uint8 BGR image"):
        Frame(cast(ImageArray, invalid_image), FrameMetadata("sample.jpg"))


def test_frame_requires_metadata(image: ImageArray) -> None:
    with pytest.raises(InvalidInputError, match="FrameMetadata"):
        Frame(image, cast(FrameMetadata, None))


def test_vision_interfaces_accept_standardized_data(image: ImageArray) -> None:
    detection = Detection(BoundingBox(0, 0, 5, 4), 0.95)
    ocr = OCRResult("TEST123", 0.8)
    detector: PlateDetector = StubDetector((detection,))
    preprocessor: ImagePreprocessor = IdentityPreprocessor()
    recognizer: PlateRecognizer = StubRecognizer(ocr)

    assert detector.detect(image) == (detection,)
    assert preprocessor.preprocess(image) is image
    assert recognizer.recognize(image) is ocr


def test_vision_interfaces_represent_empty_results(image: ImageArray) -> None:
    detector: PlateDetector = StubDetector(())
    recognizer: PlateRecognizer = StubRecognizer(None)

    assert not detector.detect(image)
    assert recognizer.recognize(image) is None


def test_frame_source_iterator_is_lazy_and_closes_on_early_exit() -> None:
    stub = StubFrameSource()
    source: FrameSource = stub

    with source.open(Path("sample.mp4")) as frames:
        assert stub.frames_read == 0
        frame = next(frames)
        assert frame.metadata == FrameMetadata("sample.mp4", 1, 0.0)
        assert stub.frames_read == 1
        assert not stub.closed

    assert stub.closed
    assert stub.frames_read == 1


def test_frame_source_releases_resources_on_error() -> None:
    stub = StubFrameSource()
    source: FrameSource = stub

    with pytest.raises(MediaProcessingError), source.open(Path("sample.mp4")) as frames:
        next(frames)
        raise MediaProcessingError("Example processing failure")

    assert stub.closed


def test_export_interface_accepts_iterables_and_empty_results() -> None:
    event = PlateEvent(
        "TEST123",
        Detection(BoundingBox(0, 0, 5, 4), 0.9),
        0.8,
        FrameMetadata("sample.jpg"),
        datetime(2026, 1, 1, tzinfo=UTC),
    )
    counter = CountingExporter()
    exporter: ResultExporter = counter

    exporter.export(iter(()))
    assert counter.count == 0
    exporter.export(item for item in (event,))
    assert counter.count == 1
    assert counter.last_event is event


@pytest.mark.parametrize(
    "exception_type",
    [
        InvalidDomainDataError,
        InvalidInputError,
        ModelInitializationError,
        DetectionError,
        RecognitionError,
        MediaProcessingError,
        ExportError,
    ],
)
def test_application_failures_share_exception_hierarchy(exception_type: type[ANPRError]) -> None:
    with pytest.raises(ANPRError):
        raise exception_type("Example failure")
