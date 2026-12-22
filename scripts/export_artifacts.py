"""Read existing verification artifacts once and expose typed report records and statistics."""

import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict, TypeVar

from pydantic import TypeAdapter

from anpr.application.registration_decision import DecisionStatus
from anpr.application.registration_recognition import RegistrationOutcome
from anpr.application.reporting import ProcessingSummary, ReportRecord, VideoCompletionWarning
from anpr.application.video_processing import FinalizedTrack
from anpr.domain.models import Detection, FrameMetadata

_DETECTION = TypeAdapter(Detection)
_OUTCOME = TypeAdapter(RegistrationOutcome)
_TRACK = TypeAdapter(FinalizedTrack)


def _load(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object in verification artifacts")
    return result


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            result = json.loads(line)
            if not isinstance(result, dict):
                raise ValueError("Expected a JSON object in verification records")
            yield result


def _utc(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _processed_at(row: dict[str, Any]) -> datetime | None:
    value = row.get("processed_at_utc")
    if value is None and row.get("accepted_event") is not None:
        value = row["accepted_event"]["processed_at_utc"]
    return _utc(value)


@dataclass(frozen=True, slots=True)
class RecordedDetectorConfig:
    """Explicit metadata verified from a historical report when its JSON lacks these fields."""

    model: str | None = None
    confidence: float | None = None
    resolution: int | None = None


NO_RECORDED_CONFIG = RecordedDetectorConfig()


class _OutcomeCounts(TypedDict):
    expected_recognitions: int
    expected_accepted: int
    expected_review: int
    expected_rejected: int
    expected_unreadable: int


def _counts(statuses: dict[str, int]) -> _OutcomeCounts:
    return {
        "expected_recognitions": sum(statuses.values()),
        "expected_accepted": statuses.get(DecisionStatus.ACCEPTED, 0),
        "expected_review": statuses.get(DecisionStatus.REVIEW_REQUIRED, 0),
        "expected_rejected": statuses.get(DecisionStatus.REJECTED, 0),
        "expected_unreadable": statuses.get(DecisionStatus.UNREADABLE, 0),
    }


class _ModelMetadata(TypedDict):
    detection_model: str | None
    ocr_provider: str | None
    inference_device: str | None
    detection_confidence: float | None
    input_resolution: int | None


def _model_metadata(summary: dict[str, Any], legacy: RecordedDetectorConfig) -> _ModelMetadata:
    return {
        "detection_model": summary.get("detection_model", legacy.model),
        "ocr_provider": summary.get("ocr_provider"),
        "inference_device": summary.get("detector_device"),
        "detection_confidence": summary.get("detection_confidence", legacy.confidence),
        "input_resolution": summary.get("input_resolution", legacy.resolution),
    }


class ArtifactReport:
    """One-shot stream of private existing image and video decisions, with final statistics."""

    def __init__(
        self,
        image_runs: Sequence[Path],
        video_sources: Sequence[Path],
        legacy: RecordedDetectorConfig = NO_RECORDED_CONFIG,
    ) -> None:
        paths = [path.resolve() for path in (*image_runs, *video_sources)]
        if not paths or len(paths) != len(set(paths)):
            raise ValueError(
                "Provide a non-empty set of distinct verification artifact directories"
            )
        self._image_runs = tuple(image_runs)
        self._video_sources = tuple(video_sources)
        self._legacy = legacy
        self._summaries: list[ProcessingSummary] = []
        self._started = False
        self._finished = False

    def records(self) -> Iterator[ReportRecord]:
        if self._started:
            raise ValueError("Artifact reporting streams can only be consumed once")
        self._started = True
        for directory in self._image_runs:
            yield from self._images(directory)
        for directory in self._video_sources:
            yield from self._videos(directory)
        self._finished = True

    def _images(self, directory: Path) -> Iterator[ReportRecord]:
        summary = _load(directory / "summary.json")
        statuses: Counter[str] = Counter()
        images = ocr_calls = 0
        ocr_ms = 0.0
        detection_ms: float | None = 0.0
        for row in _jsonl(directory / "decisions.jsonl"):
            images += 1
            metadata = FrameMetadata(row["source_filename"])
            if detection_ms is not None:
                detection_ms = detection_ms + row["detection_ms"] if "detection_ms" in row else None
            for plate in row["plates"]:
                outcome = _OUTCOME.validate_python(plate["recognition"])
                detection = _DETECTION.validate_python(plate["detection"])
                statuses[outcome.decision.status] += 1
                if (plate.get("accepted_event") is not None) != (
                    outcome.decision.status is DecisionStatus.ACCEPTED
                ):
                    raise ValueError("Image decision and accepted event disagree")
                ocr_calls += 1 + (outcome.refinement is not None)
                ocr_ms += outcome.initial.ocr_ms + (
                    outcome.refinement.ocr_ms if outcome.refinement else 0.0
                )
                yield ReportRecord.from_image(
                    metadata,
                    detection,
                    outcome.decision,
                    _processed_at(plate),
                    source_id=row.get("source_id"),
                )
        if images != summary["images"] or statuses != Counter(summary["statuses"]):
            raise ValueError("Image artifact records disagree with their processing summary")
        self._summaries.append(
            ProcessingSummary(
                run_id=directory.name,
                started_at_utc=_utc(summary.get("started_at_utc")),
                completed_at_utc=_utc(summary.get("completed_at_utc")),
                execution_seconds=summary.get("elapsed_seconds"),
                source_files=images,
                images=images,
                videos=0,
                decoded_frames=0,
                sampled_frames=0,
                detections=sum(statuses.values()),
                detection_calls=images,
                ocr_calls=ocr_calls,
                unique_tracks=0,
                observations_consolidated=0,
                duplicate_tracks_suppressed=0,
                detection_ms=detection_ms,
                ocr_ms=ocr_ms,
                **_model_metadata(summary, self._legacy),
                **_counts(dict(statuses)),
            )
        )

    def _videos(self, directory: Path) -> Iterator[ReportRecord]:
        summary = _load(directory / "summary.json")
        parent = _load(directory.parent / "summary.json")
        count, duplicates, observations = 0, 0, 0
        statuses: Counter[str] = Counter()
        for row in _jsonl(directory / "tracks.jsonl"):
            track = _TRACK.validate_python(row)
            count += track.fragment_count
            observations += track.within_track_observations
            duplicates += track.suppressed_fragments
            record = ReportRecord.from_track(
                track,
                _processed_at(row),
                source_id=summary.get("source_id"),
            )
            if record is None:
                continue
            if (row.get("accepted_event") is not None) != (
                record.status is DecisionStatus.ACCEPTED
            ):
                raise ValueError("Video consensus and accepted event disagree")
            statuses[record.status] += 1
            yield record
        if (
            count != summary["tracks"]
            or duplicates != summary["duplicate_tracks_suppressed"]
            or observations != summary["observations_consolidated"]
            or statuses != Counter(summary["final_statuses"])
            or sum(statuses.values()) != summary["consolidated_records"]
            or statuses[DecisionStatus.ACCEPTED] != summary["accepted_events"]
        ):
            raise ValueError("Video track records disagree with their processing summary")
        detection_calls = summary["detection_calls"]
        ocr_calls = summary["ocr_calls"]
        decode = summary["decode"]
        reported = decode.get("reported_frames")
        decoded = decode["decoded_frames"]
        warnings: tuple[VideoCompletionWarning, ...] = ()
        if reported is not None and reported != decoded:
            warnings = (
                VideoCompletionWarning(
                    summary["source"],
                    summary.get("source_id"),
                    decode["end"],
                    reported,
                    decoded,
                ),
            )
        self._summaries.append(
            ProcessingSummary(
                run_id=directory.parent.name,
                started_at_utc=_utc(summary.get("started_at_utc")),
                completed_at_utc=_utc(summary.get("completed_at_utc")),
                execution_seconds=summary["elapsed_seconds"],
                source_files=1,
                images=0,
                videos=1,
                decoded_frames=summary["decode"]["decoded_frames"],
                sampled_frames=summary["decode"]["sampled_frames"],
                detections=summary["detections"],
                detection_calls=detection_calls,
                ocr_calls=ocr_calls,
                unique_tracks=count,
                observations_consolidated=observations,
                duplicate_tracks_suppressed=duplicates,
                detection_ms=summary["mean_detection_ms"] * detection_calls
                if detection_calls
                else 0.0,
                ocr_ms=summary["mean_ocr_ms"] * ocr_calls if ocr_calls else 0.0,
                processing_fps=summary["processing_fps"],
                video_completion_warnings=warnings,
                **_model_metadata(parent, self._legacy),
                frame_sampling_interval=summary["sampling_interval"],
                **_counts(dict(statuses)),
            )
        )

    def summary(self) -> ProcessingSummary:
        if not self._finished:
            raise ValueError("Statistics require successful consumption of the artifact stream")
        rows = self._summaries
        elapsed = _sum([row.execution_seconds for row in rows])
        images = _sum([row.images for row in rows])
        sampled = _sum([row.sampled_frames for row in rows])
        starts = [row.started_at_utc for row in rows if row.started_at_utc is not None]
        ends = [row.completed_at_utc for row in rows if row.completed_at_utc is not None]
        return ProcessingSummary(
            run_id=", ".join(dict.fromkeys(row.run_id for row in rows)),
            started_at_utc=min(starts) if len(starts) == len(rows) else None,
            completed_at_utc=max(ends) if len(ends) == len(rows) else None,
            execution_seconds=elapsed,
            source_files=_sum([row.source_files for row in rows]),
            images=images,
            videos=_sum([row.videos for row in rows]),
            decoded_frames=_sum([row.decoded_frames for row in rows]),
            sampled_frames=sampled,
            detections=_sum([row.detections for row in rows]),
            detection_calls=_sum([row.detection_calls for row in rows]),
            ocr_calls=_sum([row.ocr_calls for row in rows]),
            unique_tracks=_sum([row.unique_tracks for row in rows]),
            observations_consolidated=_sum([row.observations_consolidated for row in rows]),
            duplicate_tracks_suppressed=_sum([row.duplicate_tracks_suppressed for row in rows]),
            detection_ms=_sum([row.detection_ms for row in rows]),
            ocr_ms=_sum([row.ocr_ms for row in rows]),
            processing_fps=sampled / elapsed
            if images == 0 and sampled is not None and elapsed
            else None,
            detection_model=_common([row.detection_model for row in rows]),
            ocr_provider=_common([row.ocr_provider for row in rows]),
            inference_device=_common([row.inference_device for row in rows]),
            detection_confidence=_common([row.detection_confidence for row in rows]),
            input_resolution=_common([row.input_resolution for row in rows]),
            frame_sampling_interval=_common(
                [row.frame_sampling_interval for row in rows if row.videos]
            ),
            expected_recognitions=_sum([row.expected_recognitions for row in rows]),
            expected_accepted=_sum([row.expected_accepted for row in rows]),
            expected_review=_sum([row.expected_review for row in rows]),
            expected_rejected=_sum([row.expected_rejected for row in rows]),
            expected_unreadable=_sum([row.expected_unreadable for row in rows]),
            timing_basis="Sum of recorded source-processing wall times "
            "(excludes model initialization and annotation)",
            video_completion_warnings=tuple(
                warning for row in rows for warning in row.video_completion_warnings
            ),
        )


_Number = TypeVar("_Number", int, float)
_Value = TypeVar("_Value")


def _sum(values: Sequence[_Number | None]) -> _Number | None:
    known = [value for value in values if value is not None]
    return sum(known) if len(known) == len(values) else None


def _common(values: Sequence[_Value | None]) -> _Value | None:
    return values[0] if values and all(value == values[0] for value in values) else None
