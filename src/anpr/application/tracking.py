"""Source-scoped tracking contract and deterministic IoU association."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from anpr.application.exceptions import InvalidInputError, MediaProcessingError
from anpr.domain.geometry import intersection_over_union
from anpr.domain.models import Detection, FrameMetadata


@dataclass(frozen=True, slots=True)
class TrackAssociation:
    """One source-local track identifier and its current detection."""

    track_id: int
    detection: Detection


@dataclass(frozen=True, slots=True)
class TrackingUpdate:
    """Assignments in detector order and finalizable track IDs in ascending order."""

    associations: tuple[TrackAssociation, ...]
    expired_ids: tuple[int, ...]


class PlateTracker(Protocol):
    """Associate detections across ordered frames of exactly one source."""

    def update(self, metadata: FrameMetadata, detections: Sequence[Detection]) -> TrackingUpdate:
        """Consume every processed frame, including frames without detections."""
        ...

    def finish(self) -> tuple[int, ...]:
        """Close the source and return remaining IDs for finalization."""
        ...


@dataclass(frozen=True, slots=True)
class TrackingPolicy:
    """Threshold and memory limits for a source-local tracker."""

    iou_threshold: float = 0.30
    max_gap_seconds: float = 0.75
    max_gap_source_frames: int = 30
    max_active_tracks: int = 128

    def __post_init__(self) -> None:
        if not 0 < self.iou_threshold <= 1:
            raise InvalidInputError("Tracking IoU threshold must be in (0, 1]")
        if not isfinite(self.max_gap_seconds) or self.max_gap_seconds <= 0:
            raise InvalidInputError("Tracking time gap must be positive and finite")
        if min(self.max_gap_source_frames, self.max_active_tracks) < 1:
            raise InvalidInputError("Tracking frame gap and capacity must be positive")


class IoUPlateTracker:
    """Match each detection to the last seen box of at most one active track."""

    def __init__(self, policy: TrackingPolicy) -> None:
        self._policy = policy
        self._active: dict[int, tuple[Detection, FrameMetadata]] = {}
        self._previous: FrameMetadata | None = None
        self._next_id = 1
        self._finished = False

    def update(self, metadata: FrameMetadata, detections: Sequence[Detection]) -> TrackingUpdate:
        """Expire stale tracks, then assign global best available IoU pairs greedily."""
        if self._finished:
            raise InvalidInputError("Cannot update a finished source tracker")
        self._validate_order(metadata)
        if len(detections) > self._policy.max_active_tracks:
            raise MediaProcessingError("Detections exceed configured tracking capacity")

        expired = tuple(
            track_id
            for track_id, (_, last) in self._active.items()
            if self._expired(last, metadata)
        )
        pairs: list[tuple[float, int, int]] = []
        for track_id, (previous, last) in self._active.items():
            if self._expired(last, metadata):
                continue
            for index, detection in enumerate(detections):
                overlap = intersection_over_union(previous.bounding_box, detection.bounding_box)
                if overlap >= self._policy.iou_threshold:
                    pairs.append((-overlap, track_id, index))

        assignments: dict[int, int] = {}
        used: set[int] = set()
        for _, track_id, index in sorted(pairs):
            if index not in assignments and track_id not in used:
                assignments[index] = track_id
                used.add(track_id)

        new_tracks = len(detections) - len(assignments)
        if len(self._active) - len(expired) + new_tracks > self._policy.max_active_tracks:
            raise MediaProcessingError("Active tracks exceed configured tracking capacity")
        for track_id in expired:
            del self._active[track_id]
        self._previous = metadata

        associated = []
        for index, detection in enumerate(detections):
            assigned_id = assignments.get(index)
            if assigned_id is None:
                assigned_id = self._next_id
                self._next_id += 1
            self._active[assigned_id] = (detection, metadata)
            associated.append(TrackAssociation(assigned_id, detection))
        return TrackingUpdate(tuple(associated), expired)

    def finish(self) -> tuple[int, ...]:
        """Flush active IDs once. The next source uses its own tracker."""
        self._finished = True
        active = tuple(self._active)
        self._active.clear()
        return active

    def _expired(self, last: FrameMetadata, current: FrameMetadata) -> bool:
        before, now = last.video_timestamp_seconds, current.video_timestamp_seconds
        if before is not None and now is not None:
            return now - before > self._policy.max_gap_seconds
        assert last.frame_number is not None and current.frame_number is not None
        return current.frame_number - last.frame_number > self._policy.max_gap_source_frames

    def _validate_order(self, current: FrameMetadata) -> None:
        previous = self._previous
        if current.frame_number is None:
            raise InvalidInputError("Plate tracking requires video frame metadata")
        if previous is None:
            return
        assert previous.frame_number is not None
        if (
            current.source_filename != previous.source_filename
            or current.frame_number <= previous.frame_number
        ):
            raise InvalidInputError("Tracking requires ordered frames from one source")
        before, now = previous.video_timestamp_seconds, current.video_timestamp_seconds
        if before is not None and now is not None and now < before:
            raise InvalidInputError("Video timestamps cannot move backwards during tracking")
