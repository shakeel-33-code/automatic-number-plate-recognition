"""Provider-independent projections of recognition decisions for reporting."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import TypedDict

from anpr.application.registration_decision import DecisionStatus, RegistrationDecision
from anpr.application.video_processing import FinalizedTrack
from anpr.domain.exceptions import InvalidDomainDataError
from anpr.domain.models import Detection, FrameMetadata, PlateEvent
from anpr.domain.registration import FormatStatus


@dataclass(frozen=True, slots=True)
class ReportRecord:
    """One image detection or unsuppressed finalized track, with observed OCR evidence."""

    metadata: FrameMetadata
    status: DecisionStatus
    registration: str | None
    detection_confidence: float | None
    ocr_confidence: float | None
    processed_at_utc: datetime | None = None
    track_id: int | None = None
    first_seen_seconds: float | None = None
    last_seen_seconds: float | None = None
    observation_count: int = 1
    consensus_support: int | None = None
    raw_text: str | None = None
    primary_raw_text: str | None = None
    retry_raw_text: str | None = None
    corrections: tuple[str, ...] = ()
    validation: FormatStatus | None = None
    reasons: tuple[str, ...] = ()
    competing_candidates: tuple[str, ...] = ()
    source_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, DecisionStatus):
            raise InvalidDomainDataError("Reporting record requires a recognition decision status")
        if self.observation_count < 1 or (
            self.consensus_support is not None
            and not 0 <= self.consensus_support <= self.observation_count
        ):
            raise InvalidDomainDataError("Invalid reporting observation counts")
        if self.track_id is not None and (self.track_id < 1 or self.metadata.frame_number is None):
            raise InvalidDomainDataError("Track reporting requires video metadata")
        for timestamp in (self.first_seen_seconds, self.last_seen_seconds):
            if timestamp is not None and (not isfinite(timestamp) or timestamp < 0):
                raise InvalidDomainDataError("Track timestamps must be finite and non-negative")
        if (
            self.first_seen_seconds is not None
            and self.last_seen_seconds is not None
            and self.first_seen_seconds > self.last_seen_seconds
        ):
            raise InvalidDomainDataError("Track observation timestamps must be ordered")
        for confidence in (self.detection_confidence, self.ocr_confidence):
            if confidence is not None and (
                isinstance(confidence, bool) or not 0 <= confidence <= 1
            ):
                raise InvalidDomainDataError("Reporting confidence must be in [0, 1]")
        if self.processed_at_utc is not None and self.processed_at_utc.utcoffset() != timedelta(0):
            raise InvalidDomainDataError("Reporting timestamp must be timezone-aware UTC")
        if self.status is DecisionStatus.ACCEPTED and (
            not self.registration
            or self.detection_confidence is None
            or self.ocr_confidence is None
        ):
            raise InvalidDomainDataError(
                "Accepted reporting records require a recognized candidate"
            )

    @property
    def source_type(self) -> str:
        return "video" if self.metadata.frame_number is not None else "image"

    @classmethod
    def from_event(cls, event: PlateEvent) -> "ReportRecord":
        """Adapt the existing accepted-only export contract without inventing OCR evidence."""
        return cls(
            event.metadata,
            DecisionStatus.ACCEPTED,
            event.registration_number,
            event.detection.confidence,
            event.ocr_confidence,
            event.processed_at_utc,
        )

    @classmethod
    def from_image(
        cls,
        metadata: FrameMetadata,
        detection: Detection,
        decision: RegistrationDecision,
        processed_at_utc: datetime | None = None,
        *,
        source_id: str | None = None,
    ) -> "ReportRecord":
        """Project the actual image decision and its two OCR attempts."""
        if metadata.frame_number is not None:
            raise InvalidDomainDataError("Image reporting requires image metadata")
        return cls(
            metadata,
            decision.status,
            _normalized(decision),
            detection.confidence,
            decision.selected.ocr.confidence if decision.selected else None,
            processed_at_utc,
            reasons=tuple(decision.reasons),
            source_id=source_id,
            **_evidence(decision),
        )

    @classmethod
    def from_track(
        cls,
        track: FinalizedTrack,
        processed_at_utc: datetime | None = None,
        *,
        source_id: str | None = None,
    ) -> "ReportRecord | None":
        """Project the final consensus and skip already-suppressed fragmented tracks."""
        if track.duplicate_of is not None:
            return None
        vote = track.consensus
        observation = vote.representative
        decision = observation.registration if observation else None
        evidence = _evidence(decision)
        reasons = tuple(dict.fromkeys((*vote.reasons, *(decision.reasons if decision else ()))))
        return cls(
            observation.metadata if observation else track.last_seen,
            vote.status,
            _normalized(decision),
            observation.detection.confidence if observation else None,
            decision.selected.ocr.confidence if decision and decision.selected else None,
            processed_at_utc,
            track.track_id,
            track.first_seen.video_timestamp_seconds,
            track.last_seen.video_timestamp_seconds,
            track.observation_count,
            vote.support,
            **evidence,
            reasons=reasons,
            competing_candidates=tuple(candidate.text for candidate in vote.candidates[1:]),
            source_id=source_id,
        )


def _normalized(decision: RegistrationDecision | None) -> str | None:
    return decision.selected.normalized_text if decision and decision.selected else None


class _Evidence(TypedDict):
    raw_text: str | None
    primary_raw_text: str | None
    retry_raw_text: str | None
    corrections: tuple[str, ...]
    validation: FormatStatus | None


def _evidence(decision: RegistrationDecision | None) -> _Evidence:
    selected = decision.selected if decision else None
    primary = decision.primary if decision else None
    retry = decision.retry if decision else None
    return {
        "raw_text": selected.ocr.raw_text if selected else None,
        "primary_raw_text": primary.ocr.raw_text if primary else None,
        "retry_raw_text": retry.ocr.raw_text if retry else None,
        "corrections": tuple(candidate.text for candidate in decision.corrections)
        if decision
        else (),
        "validation": selected.validation.status if selected else None,
    }


@dataclass(frozen=True, slots=True)
class VideoCompletionWarning:
    """A completed decode disagreed with a container's advisory frame count."""

    source_filename: str
    source_id: str | None
    decode_end: str
    reported_frames: int
    decoded_frames: int

    @property
    def message(self) -> str:
        identity = f" [{self.source_id}]" if self.source_id is not None else ""
        return (
            f"{self.source_filename}{identity}: decoded {self.decoded_frames} frames, "
            f"container reported {self.reported_frames} (advisory)"
        )


@dataclass(frozen=True, slots=True)
class ProcessingSummary:
    """Measured processing facts. None denotes information unavailable from the source."""

    run_id: str
    started_at_utc: datetime | None = None
    completed_at_utc: datetime | None = None
    execution_seconds: float | None = None
    source_files: int | None = None
    images: int | None = None
    videos: int | None = None
    decoded_frames: int | None = None
    sampled_frames: int | None = None
    detections: int | None = None
    detection_calls: int | None = None
    ocr_calls: int | None = None
    unique_tracks: int | None = None
    observations_consolidated: int | None = None
    duplicate_tracks_suppressed: int | None = None
    detection_ms: float | None = None
    ocr_ms: float | None = None
    processing_fps: float | None = None
    detection_model: str | None = None
    ocr_provider: str | None = None
    inference_device: str | None = None
    detection_confidence: float | None = None
    input_resolution: int | None = None
    frame_sampling_interval: int | None = None
    expected_recognitions: int | None = None
    expected_accepted: int | None = None
    expected_review: int | None = None
    expected_rejected: int | None = None
    expected_unreadable: int | None = None
    timing_basis: str | None = None
    video_completion_warnings: tuple[VideoCompletionWarning, ...] = ()

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise InvalidDomainDataError("Reporting run identifier must be non-empty")
        for timestamp in (self.started_at_utc, self.completed_at_utc):
            if timestamp is not None and timestamp.utcoffset() != timedelta(0):
                raise InvalidDomainDataError("Processing timestamps must be timezone-aware UTC")
        if (
            self.started_at_utc
            and self.completed_at_utc
            and self.started_at_utc > self.completed_at_utc
        ):
            raise InvalidDomainDataError("Processing completion precedes start")
        for number in (self.execution_seconds, self.detection_ms, self.ocr_ms, self.processing_fps):
            if number is not None and (not isfinite(number) or number < 0):
                raise InvalidDomainDataError("Processing measures must be finite and non-negative")
        counts = (
            self.source_files,
            self.images,
            self.videos,
            self.decoded_frames,
            self.sampled_frames,
            self.detections,
            self.detection_calls,
            self.ocr_calls,
            self.unique_tracks,
            self.observations_consolidated,
            self.duplicate_tracks_suppressed,
            self.expected_recognitions,
            self.expected_accepted,
            self.expected_review,
            self.expected_rejected,
            self.expected_unreadable,
        )
        if any(number is not None and (type(number) is not int or number < 0) for number in counts):
            raise InvalidDomainDataError("Processing counts must be non-negative integers")
        if (
            self.source_files is not None
            and self.images is not None
            and self.videos is not None
            and self.source_files != self.images + self.videos
        ):
            raise InvalidDomainDataError("Source counts do not reconcile")
        if (
            self.sampled_frames is not None
            and self.decoded_frames is not None
            and self.sampled_frames > self.decoded_frames
        ):
            raise InvalidDomainDataError("Sampled frames cannot exceed decoded video frames")
        if self.detection_confidence is not None and not 0 <= self.detection_confidence <= 1:
            raise InvalidDomainDataError("Recorded confidence must be in [0, 1]")
        for number in (self.input_resolution, self.frame_sampling_interval):
            if number is not None and (type(number) is not int or number < 1):
                raise InvalidDomainDataError(
                    "Recorded size and sampling interval must be positive integers"
                )
