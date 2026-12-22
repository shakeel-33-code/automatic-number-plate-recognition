"""Test the complete streamed processing path with deterministic fake vision providers."""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np

from anpr.application.consensus import MAX_TRACK_CANDIDATES, ConsensusPolicy, ConsensusReason
from anpr.application.deduplication import DuplicateSuppressor
from anpr.application.interfaces import PlateDetector, PlateRecognizer
from anpr.application.models import Frame, ImageArray
from anpr.application.registration_decision import DecisionStatus, RecognitionDecisionPolicy
from anpr.application.registration_recognition import RegistrationRecognitionService
from anpr.application.reporting import ReportRecord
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


def processor(
    reader: PlateRecognizer | None = None,
    *,
    history_size: int = 3,
    detector: PlateDetector | None = None,
) -> VideoProcessor:
    return VideoProcessor(
        detector if detector is not None else FakeDetector(),
        RegistrationRecognitionService(
            reader if reader is not None else FakeReader(), RecognitionDecisionPolicy(), 0.05
        ),
        lambda: IoUPlateTracker(TrackingPolicy(max_gap_seconds=0.5)),
        ConsensusPolicy(),
        history_size=history_size,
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
    assert [item.track_id for item in tracks] == [1, 3]
    assert [item.observation_count for item in tracks] == [6, 2]
    assert [len(item.history) for item in tracks] == [3, 2]
    assert [item.fragment_count for item in tracks] == [2, 1]
    assert [item.suppressed_fragments for item in tracks] == [1, 0]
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
    assert len(track.history) == 3 and track.consensus.support == 500
    assert track.first_seen.frame_number == 1 and track.last_seen.frame_number == 500


class SequenceReader:
    def __init__(self, reads: Sequence[OCRResult | None]) -> None:
        self.reads = iter(reads)

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        return next(self.reads)


def _visits(service: VideoProcessor, timeline: list[tuple[float, bool]]) -> list[FinalizedTrack]:
    return [
        item
        for item in service.process("test-source", frames(timeline))
        if isinstance(item, FinalizedTrack)
    ]


def test_early_read_survives_unreadable_diagnostic_window() -> None:
    service = processor(
        SequenceReader([OCRResult("MH12AB1234", 0.96)] * 10 + [None] * 24), history_size=24
    )
    [visit] = _visits(service, [(index / 10, True) for index in range(34)])
    assert all(item.registration.selected is None for item in visit.history)
    assert visit.consensus.support == 10
    assert visit.consensus.representative is not None
    assert visit.consensus.representative.metadata.frame_number == 1
    assert visit.consensus.status is DecisionStatus.REVIEW_REQUIRED


def test_early_conflict_survives_new_registration_window() -> None:
    reads = [OCRResult("MH12AB1234", 0.96)] * 10 + [OCRResult("DL4SA5678", 0.97)] * 24
    [visit] = _visits(
        processor(SequenceReader(reads), history_size=24),
        [(index / 10, True) for index in range(len(reads))],
    )
    assert ConsensusReason.CONFLICT in visit.consensus.reasons
    assert [(item.text, item.frames) for item in visit.consensus.candidates] == [
        ("DL4SA5678", 24),
        ("MH12AB1234", 10),
    ]
    assert visit.consensus.representative is not None
    assert visit.consensus.representative.metadata.frame_number == 11


def test_competing_reads_on_long_track_have_bounded_evidence() -> None:
    high = OCRResult("MH12AB9999", 0.99)
    reads = [high] * 10 + [OCRResult(f"MH12AB{index:04d}", 0.7) for index in range(1, 601)]
    [visit] = _visits(
        processor(SequenceReader(reads), history_size=24),
        [(index / 10, True) for index in range(len(reads))],
    )
    assert visit.observation_count == len(reads)
    assert len(visit.history) == 24
    assert len(visit.consensus.candidates) == MAX_TRACK_CANDIDATES
    assert visit.consensus.candidates[0].text == high.raw_text and visit.consensus.support == 10
    assert ConsensusReason.CONFLICT in visit.consensus.reasons
    assert ConsensusReason.EVIDENCE_LIMIT_REACHED in visit.consensus.reasons


def test_later_fragment_adds_stronger_actual_evidence_before_publication() -> None:
    reads = [OCRResult("MH12AB1234", 0.70)] + [OCRResult("MH12AB1234", 0.99)] * 6 + [None] * 60
    timeline = [(0.0, True), (0.9, False)] + [
        (1.5 + index / 10, True) for index in range(len(reads) - 1)
    ]
    [visit] = _visits(processor(SequenceReader(reads)), timeline)
    record = ReportRecord.from_track(visit)
    assert record is not None
    assert record.track_id == 1
    assert record.metadata.frame_number == 3 and record.ocr_confidence == 0.99
    assert record.first_seen_seconds == 0.0 and record.last_seen_seconds == timeline[-1][0]
    assert record.observation_count == len(reads) and record.consensus_support == 7
    assert visit.fragment_count == 2


def test_simultaneous_tracks_with_same_read_remain_separate() -> None:
    class TwoPlates:
        def detect(self, image: ImageArray) -> Sequence[Detection]:
            return [
                Detection(BoundingBox(0, 0, 6, 6), 0.9),
                Detection(BoundingBox(7, 0, 12, 6), 0.9),
            ]

    visits = _visits(processor(detector=TwoPlates()), [(0, True), (0.1, True), (0.2, True)])
    assert [visit.track_id for visit in visits] == [1, 2]
    assert [visit.consensus.support for visit in visits] == [3, 3]
    assert all(visit.fragment_count == 1 for visit in visits)


def test_pending_visit_capacity_preserves_rows_and_source_boundaries() -> None:
    [visit] = _visits(processor(), [(0.0, True)])
    buffer = DuplicateSuppressor(5, capacity=2)
    policy = ConsensusPolicy()
    different_sources = [replace(visit, source_id=source) for source in ("one", "two", "three")]
    assert list(buffer.add(different_sources[0], policy, 3)) == []
    assert list(buffer.add(different_sources[1], policy, 3)) == []
    assert list(buffer.add(different_sources[2], policy, 3)) == different_sources[:1]
    assert list(buffer.finish()) == different_sources[1:]
