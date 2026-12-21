"""Tests for immutable domain entities and their invariants."""

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta, timezone
from typing import cast

import pytest

from anpr.domain.exceptions import InvalidDomainDataError
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult, PlateEvent


@pytest.fixture
def plate_event() -> PlateEvent:
    return PlateEvent(
        registration_number="TEST123",
        detection=Detection(BoundingBox(10, 20, 70, 40), 0.9),
        ocr_confidence=0.8,
        metadata=FrameMetadata("sample.mp4", frame_number=7, video_timestamp_seconds=0.25),
        processed_at_utc=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
    )


def test_bounding_box_dimensions() -> None:
    box = BoundingBox(10, 20, 70, 40)

    assert box.width == 60
    assert box.height == 20
    assert BoundingBox(0, 0, 1, 1).width == 1
    assert BoundingBox(0, 0, 1, 1).height == 1


@pytest.mark.parametrize(
    "coordinates",
    [
        (-1, 0, 5, 5),
        (0, -1, 5, 5),
        (5, 0, 5, 5),
        (0, 5, 5, 5),
        (6, 0, 5, 5),
        (0, 6, 5, 5),
        (0, 0, -1, 5),
        (0, 0, 5, -1),
        (0.5, 0, 5, 5),
        (0, 0, 5.5, 5),
        (True, 0, 5, 5),
        ("0", 0, 5, 5),
    ],
)
def test_invalid_bounding_boxes(coordinates: tuple[object, object, object, object]) -> None:
    with pytest.raises(InvalidDomainDataError):
        BoundingBox(*cast(tuple[int, int, int, int], coordinates))


def test_detection_and_ocr_construction() -> None:
    box = BoundingBox(0, 0, 80, 20)
    detection = Detection(box, confidence=0.85)
    ocr_result = OCRResult(raw_text=" ab12\ncd3456 ", confidence=0.75)

    assert detection.bounding_box is box
    assert detection.confidence == 0.85
    assert ocr_result.raw_text == " ab12\ncd3456 "
    assert ocr_result.confidence == 0.75


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_valid_confidence_values(confidence: float, plate_event: PlateEvent) -> None:
    assert Detection(BoundingBox(0, 0, 1, 1), confidence).confidence == confidence
    assert OCRResult("TEST123", confidence).confidence == confidence
    assert replace(plate_event, ocr_confidence=confidence).ocr_confidence == confidence


@pytest.mark.parametrize(
    "value", [-0.001, 1.001, float("nan"), float("inf"), -float("inf"), True, "0.5", None]
)
def test_invalid_confidence_values(value: object, plate_event: PlateEvent) -> None:
    confidence = cast(float, value)
    with pytest.raises(InvalidDomainDataError, match="confidence"):
        Detection(BoundingBox(0, 0, 1, 1), confidence)
    with pytest.raises(InvalidDomainDataError, match="confidence"):
        OCRResult("TEST123", confidence)
    with pytest.raises(InvalidDomainDataError, match="confidence"):
        replace(plate_event, ocr_confidence=confidence)


@pytest.mark.parametrize("raw_text", ["", " \n\t", None, 123])
def test_ocr_requires_non_empty_text(raw_text: object) -> None:
    with pytest.raises(InvalidDomainDataError, match="recognized text"):
        OCRResult(cast(str, raw_text), 0.8)


def test_image_metadata() -> None:
    metadata = FrameMetadata("sample.jpg")

    assert metadata.source_filename == "sample.jpg"
    assert metadata.frame_number is None
    assert metadata.video_timestamp_seconds is None


def test_video_metadata_preserves_original_frame_numbers() -> None:
    first_frame = FrameMetadata("sample.mp4", frame_number=1, video_timestamp_seconds=0.0)
    sampled_frame = FrameMetadata("sample.mp4", frame_number=7, video_timestamp_seconds=0.25)

    assert first_frame.video_timestamp_seconds == 0.0
    assert sampled_frame.frame_number == 7
    assert sampled_frame.video_timestamp_seconds == 0.25


def test_video_timestamp_can_be_unavailable() -> None:
    metadata = FrameMetadata("sample.mp4", frame_number=10)

    assert metadata.frame_number == 10
    assert metadata.video_timestamp_seconds is None


@pytest.mark.parametrize(
    "filename", ["", "  ", ".", "..", "subdir/sample.mp4", "C:\\sample.mp4", "bad\x00name", None]
)
def test_invalid_source_filenames(filename: object) -> None:
    with pytest.raises(InvalidDomainDataError, match="source filename"):
        FrameMetadata(cast(str, filename))


@pytest.mark.parametrize("number", [0, -1, 1.5, True, "1"])
def test_invalid_video_frame_numbers(number: object) -> None:
    with pytest.raises(InvalidDomainDataError, match="frame number"):
        FrameMetadata("sample.mp4", frame_number=cast(int, number))


def test_image_metadata_cannot_have_video_timestamp() -> None:
    with pytest.raises(InvalidDomainDataError, match="requires a video frame number"):
        FrameMetadata("sample.jpg", video_timestamp_seconds=0.0)


@pytest.mark.parametrize(
    "timestamp", [-0.1, float("nan"), float("inf"), -float("inf"), True, "0.5", 10**400]
)
def test_invalid_video_timestamps(timestamp: object) -> None:
    with pytest.raises(InvalidDomainDataError, match="video timestamp"):
        FrameMetadata("sample.mp4", frame_number=1, video_timestamp_seconds=cast(float, timestamp))


def test_plate_event_composes_detection_and_metadata(plate_event: PlateEvent) -> None:
    assert plate_event.registration_number == "TEST123"
    assert plate_event.detection.bounding_box == BoundingBox(10, 20, 70, 40)
    assert plate_event.detection.confidence == 0.9
    assert plate_event.ocr_confidence == 0.8
    assert plate_event.metadata == FrameMetadata("sample.mp4", 7, 0.25)
    assert plate_event.processed_at_utc.utcoffset() == timedelta(0)


def test_plate_event_can_represent_an_image(plate_event: PlateEvent) -> None:
    event = replace(plate_event, metadata=FrameMetadata("sample.jpg"))

    assert event.metadata.frame_number is None
    assert event.metadata.video_timestamp_seconds is None


@pytest.mark.parametrize("number", ["", " ", "test123", "TEST 123", "TEST-123", "TEST\n123", None])
def test_plate_event_requires_normalized_registration(
    number: object, plate_event: PlateEvent
) -> None:
    with pytest.raises(InvalidDomainDataError, match="registration number"):
        replace(plate_event, registration_number=cast(str, number))


@pytest.mark.parametrize(
    "timestamp",
    [
        datetime(2026, 1, 1),
        datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        "2026-01-01T12:00:00Z",
        None,
    ],
)
def test_invalid_processing_timestamp(timestamp: object, plate_event: PlateEvent) -> None:
    with pytest.raises(InvalidDomainDataError, match="processing timestamp"):
        replace(plate_event, processed_at_utc=cast(datetime, timestamp))


def test_entities_validate_composed_objects(plate_event: PlateEvent) -> None:
    with pytest.raises(InvalidDomainDataError, match="BoundingBox"):
        Detection(cast(BoundingBox, None), 0.9)
    with pytest.raises(InvalidDomainDataError, match="Detection"):
        replace(plate_event, detection=cast(Detection, None))
    with pytest.raises(InvalidDomainDataError, match="FrameMetadata"):
        replace(plate_event, metadata=cast(FrameMetadata, None))


def test_domain_entities_are_immutable(plate_event: PlateEvent) -> None:
    entities = [
        (plate_event.detection.bounding_box, "x1"),
        (plate_event.detection, "confidence"),
        (OCRResult("TEST123", 0.8), "raw_text"),
        (plate_event.metadata, "source_filename"),
        (plate_event, "registration_number"),
    ]
    for entity, field_name in entities:
        with pytest.raises(FrozenInstanceError):
            setattr(entity, field_name, None)
