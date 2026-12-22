"""Test the complete streamed processing path with deterministic fake vision providers."""

from collections.abc import Iterator, Sequence
from datetime import UTC, datetime

import numpy as np

from anpr.application.consensus import ConsensusPolicy
from anpr.application.models import Frame, ImageArray
from anpr.application.registration_decision import DecisionStatus, RecognitionDecisionPolicy
from anpr.application.registration_recognition import RegistrationRecognitionService
from anpr.application.tracking import IoUPlateTracker, TrackingPolicy
from anpr.application.video_processing import AnalyzedFrame, FinalizedTrack, VideoProcessor
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult


class FakeDetector:
    def detect(self, image: ImageArray) -> Sequence[Detection]:
        if not image.any():
            return []
        return [Detection(BoundingBox(0, 0, 8, 6), 0.9)]


class FakeReader:
    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        return OCRResult("MH12AB1234", 0.99)


def frames(times: list[tuple[float, bool]]) -> Iterator[Frame]:
    for number, (timestamp, present) in enumerate(times, start=1):
        yield Frame(
            np.full((10, 12, 3), int(present), dtype=np.uint8),
            FrameMetadata("local.mp4", number, timestamp),
        )


def processor() -> VideoProcessor:
    return VideoProcessor(
        FakeDetector(),
        RegistrationRecognitionService(FakeReader(), RecognitionDecisionPolicy(), 0.05),
        lambda: IoUPlateTracker(TrackingPolicy(max_gap_seconds=0.5)),
        ConsensusPolicy(),
        history_size=3,
        duplicate_window_seconds=5,
    )


def test_streaming_track_flush_duplicate_and_review_preservation() -> None:
    service = processor()
    timeline = [
        (0, True),
        (0.1, True),
        (0.2, False),
        (0.3, True),
        (0.4, True),
        (1, False),
        (2, True),
        (2.1, True),
        (3, False),
        (8, True),
        (8.1, True),
    ]
    result = list(service.process("source-id", frames(timeline)))
    frame_results = [item for item in result if isinstance(item, AnalyzedFrame)]
    tracks = [item for item in result if isinstance(item, FinalizedTrack)]
    assert len(frame_results) == len(timeline)
    assert sum(item.ocr_calls for item in frame_results) == 8
    assert [item.track_id for item in tracks] == [1, 2, 3]
    assert [item.observation_count for item in tracks] == [4, 2, 2]
    assert [len(item.history) for item in tracks] == [3, 2, 2]
    assert [item.duplicate_of for item in tracks] == [None, 1, None]
    assert all(item.consensus.status is DecisionStatus.REVIEW_REQUIRED for item in tracks)
    assert all(item.to_event(datetime.now(UTC)) is None for item in tracks)
    second = [
        item
        for item in service.process("other-source", frames([(0, True)]))
        if isinstance(item, FinalizedTrack)
    ]
    assert len(second) == 1 and second[0].track_id == 1 and second[0].duplicate_of is None


def test_long_track_uses_bounded_history() -> None:
    results = processor().process("long", frames([(i / 10, True) for i in range(500)]))
    track = None
    for item in results:
        if isinstance(item, FinalizedTrack):
            track = item
    assert track is not None and track.observation_count == 500
    assert len(track.history) == 3 and track.consensus.support == 3
    assert track.first_seen.frame_number == 1 and track.last_seen.frame_number == 500
