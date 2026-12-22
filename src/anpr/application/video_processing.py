"""Stream sampled frame analyses and consolidated track results to callers."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

from anpr.application.consensus import (
    ConsensusPolicy,
    ConsensusReason,
    TrackConsensus,
    TrackObservation,
)
from anpr.application.deduplication import DuplicateSuppressor
from anpr.application.exceptions import InvalidInputError
from anpr.application.interfaces import PlateDetector
from anpr.application.models import Frame
from anpr.application.registration_recognition import RegistrationRecognitionService
from anpr.application.tracking import PlateTracker
from anpr.domain.models import FrameMetadata, PlateEvent


@dataclass(frozen=True, slots=True)
class TrackedPlate:
    """One detection, its own read, and the current track-level evidence."""

    observation: TrackObservation
    consensus: TrackConsensus


@dataclass(frozen=True, slots=True, eq=False)
class AnalyzedFrame:
    """Sampled frame analysis. A consumer may use the frame for immediate visualization."""

    frame: Frame
    plates: tuple[TrackedPlate, ...]
    detection_ms: float
    ocr_ms: float
    ocr_calls: int
    processing_ms: float


@dataclass(frozen=True, slots=True)
class FinalizedTrack:
    """Exportable track record with bounded diagnostic history and deduplication provenance."""

    source_id: str
    track_id: int
    first_seen: FrameMetadata
    last_seen: FrameMetadata
    observation_count: int
    history: tuple[TrackObservation, ...]
    consensus: TrackConsensus
    duplicate_of: int | None

    def to_event(self, processed_at_utc: datetime) -> PlateEvent | None:
        """Return an accepted event only for an unsuppressed track."""
        if self.duplicate_of is not None:
            return None
        return self.consensus.to_event(processed_at_utc)


@dataclass(slots=True)
class _TrackHistory:
    first_seen: FrameMetadata
    observations: deque[TrackObservation]
    count: int = 0

    def add(self, observation: TrackObservation) -> None:
        self.observations.append(observation)
        self.count += 1


class VideoProcessor:
    """Coordinate frame-level operations while leaving resource ownership with the caller."""

    def __init__(
        self,
        detector: PlateDetector,
        recognition: RegistrationRecognitionService,
        tracker_factory: Callable[[], PlateTracker],
        consensus: ConsensusPolicy,
        *,
        history_size: int = 24,
        duplicate_window_seconds: float = 5.0,
        duplicate_factory: Callable[[], DuplicateSuppressor] | None = None,
    ) -> None:
        if history_size < consensus.minimum_support:
            raise InvalidInputError("Track history must accommodate the minimum consensus support")
        self._detector = detector
        self._recognition = recognition
        self._tracker_factory = tracker_factory
        self._consensus = consensus
        self._history_size = history_size
        self._duplicate_factory = duplicate_factory or (
            lambda: DuplicateSuppressor(duplicate_window_seconds)
        )

    def process(
        self, source_id: str, frames: Iterable[Frame]
    ) -> Iterator[AnalyzedFrame | FinalizedTrack]:
        """Process sampled frames; finalize expired tracks and flush at normal stream end."""
        tracker = self._tracker_factory()
        duplicates = self._duplicate_factory()
        histories: dict[int, _TrackHistory] = {}
        for frame in frames:
            started = perf_counter()
            detections = self._detector.detect(frame.image)
            detection_ms = (perf_counter() - started) * 1000
            update = tracker.update(frame.metadata, detections)
            ended = tuple(
                self._finalize(source_id, track_id, histories.pop(track_id), duplicates)
                for track_id in update.expired_ids
            )
            plates = []
            ocr_calls = 0
            ocr_ms = 0.0
            for association in update.associations:
                track_id, detection = association.track_id, association.detection
                outcome = self._recognition.recognize(frame.image, detection.bounding_box)
                ocr_calls += 1
                ocr_ms += outcome.initial.ocr_ms
                if outcome.refinement is not None:
                    ocr_calls += 1
                    ocr_ms += outcome.refinement.ocr_ms
                observation = TrackObservation(
                    track_id, frame.metadata, detection, outcome.decision
                )
                history = histories.get(track_id)
                if history is None:
                    history = _TrackHistory(frame.metadata, deque(maxlen=self._history_size))
                    histories[track_id] = history
                history.add(observation)
                plates.append(
                    TrackedPlate(observation, self._consensus.select(tuple(history.observations)))
                )
            analyzed = AnalyzedFrame(
                frame,
                tuple(plates),
                detection_ms,
                ocr_ms,
                ocr_calls,
                (perf_counter() - started) * 1000,
            )
            yield from ended
            yield analyzed
        for track_id in tracker.finish():
            yield self._finalize(source_id, track_id, histories.pop(track_id), duplicates)

    def _finalize(
        self, source_id: str, track_id: int, history: _TrackHistory, duplicates: DuplicateSuppressor
    ) -> FinalizedTrack:
        observations = tuple(history.observations)
        vote = self._consensus.select(observations)
        last_seen = observations[-1].metadata
        duplicate = None
        if len(vote.candidates) == 1 and ConsensusReason.CONFLICT not in vote.reasons:
            duplicate = duplicates.record(
                source_id,
                track_id,
                vote.candidates[0].text,
                history.first_seen.video_timestamp_seconds,
                last_seen.video_timestamp_seconds,
                status=vote.status,
            )
        return FinalizedTrack(
            source_id,
            track_id,
            history.first_seen,
            last_seen,
            history.count,
            observations,
            vote,
            duplicate,
        )
