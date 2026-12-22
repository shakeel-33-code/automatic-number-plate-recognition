"""Stream sampled frame analyses and consolidated track results to callers."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

from anpr.application.consensus import (
    ConsensusPolicy,
    TrackConsensus,
    TrackEvidence,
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
    """Exportable visit with a canonical track and bounded diagnostic history."""

    source_id: str
    track_id: int
    first_seen: FrameMetadata
    last_seen: FrameMetadata
    observation_count: int
    history: tuple[TrackObservation, ...]
    consensus: TrackConsensus
    duplicate_of: int | None
    fragment_count: int = 1

    @property
    def within_track_observations(self) -> int:
        return self.observation_count - self.fragment_count

    @property
    def suppressed_fragments(self) -> int:
        return self.fragment_count - 1 + (self.duplicate_of is not None)

    def to_event(self, processed_at_utc: datetime) -> PlateEvent | None:
        """Return an accepted event only for an unsuppressed track."""
        if self.duplicate_of is not None:
            return None
        return self.consensus.to_event(processed_at_utc)


@dataclass(slots=True)
class _TrackHistory:
    first_seen: FrameMetadata
    observations: deque[TrackObservation]
    evidence: TrackEvidence
    count: int = 0

    def add(self, observation: TrackObservation) -> None:
        self.observations.append(observation)
        self.evidence.add(observation)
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
        """Process frames and publish visits after the duplicate window closes."""
        tracker = self._tracker_factory()
        duplicates = self._duplicate_factory()
        histories: dict[int, _TrackHistory] = {}
        for frame in frames:
            started = perf_counter()
            detections = self._detector.detect(frame.image)
            detection_ms = (perf_counter() - started) * 1000
            update = tracker.update(frame.metadata, detections)
            ended: list[FinalizedTrack] = []
            for track_id in update.expired_ids:
                track = self._finalize(source_id, track_id, histories.pop(track_id))
                ended.extend(duplicates.add(track, self._consensus, self._history_size))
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
                    history = _TrackHistory(
                        frame.metadata,
                        deque(maxlen=self._history_size),
                        TrackEvidence(self._consensus.minimum_confidence),
                    )
                    histories[track_id] = history
                history.add(observation)
                plates.append(TrackedPlate(observation, self._consensus.evaluate(history.evidence)))
            analyzed = AnalyzedFrame(
                frame,
                tuple(plates),
                detection_ms,
                ocr_ms,
                ocr_calls,
                (perf_counter() - started) * 1000,
            )
            yield from ended
            now = frame.metadata.video_timestamp_seconds
            if now is not None:
                # An active track may have started within an older visit's window.
                watermark = min(
                    (
                        timestamp
                        for history in histories.values()
                        if (timestamp := history.first_seen.video_timestamp_seconds) is not None
                    ),
                    default=now,
                )
                yield from duplicates.expire(watermark)
            yield analyzed
        for track_id in tracker.finish():
            track = self._finalize(source_id, track_id, histories.pop(track_id))
            yield from duplicates.add(track, self._consensus, self._history_size)
        yield from duplicates.finish()

    def _finalize(self, source_id: str, track_id: int, history: _TrackHistory) -> FinalizedTrack:
        observations = tuple(history.observations)
        return FinalizedTrack(
            source_id,
            track_id,
            history.first_seen,
            observations[-1].metadata,
            history.count,
            observations,
            self._consensus.evaluate(history.evidence),
            None,
        )
