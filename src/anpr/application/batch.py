"""Batch orchestration over complete source results and the reporting contract."""

from collections import Counter
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from anpr.application.exceptions import RecognitionUnavailableError
from anpr.application.interfaces import ReportExporter
from anpr.application.registration_decision import DecisionStatus
from anpr.application.reporting import ProcessingSummary, ReportRecord, VideoCompletionWarning
from anpr.domain.exceptions import ANPRError


@dataclass(slots=True)
class SourceStatistics:
    """Counters for a single successfully processed source."""

    video: bool
    decoded_frames: int = 0
    sampled_frames: int = 0
    detections: int = 0
    detection_calls: int = 0
    ocr_calls: int = 0
    tracks: int = 0
    observations_consolidated: int = 0
    duplicate_tracks: int = 0
    detection_ms: float = 0.0
    ocr_ms: float = 0.0
    duration_seconds: float = 0.0
    statuses: Counter[DecisionStatus] = field(default_factory=Counter)
    decode_end: str | None = None
    source_fps: float | None = None
    decoded_duration_seconds: float | None = None
    source_id: str | None = None
    reported_frames: int | None = None

    def completion_warning(self, source_filename: str) -> VideoCompletionWarning | None:
        if (
            self.video
            and self.decode_end is not None
            and self.reported_frames is not None
            and self.decoded_frames != self.reported_frames
        ):
            return VideoCompletionWarning(
                source_filename,
                self.source_id,
                self.decode_end,
                self.reported_frames,
                self.decoded_frames,
            )
        return None


@dataclass(frozen=True, slots=True)
class CompletedSource:
    records: Iterable[ReportRecord]
    statistics: SourceStatistics


@dataclass(frozen=True, slots=True)
class FailedInput:
    source: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class SourceProgress:
    index: int
    total: int
    source: str
    stage: str
    sampled: int = 0
    decoded: int = 0
    reported: int | None = None
    detections: int = 0
    ocr_calls: int = 0
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class RunMetadata:
    run_id: str
    model: str
    provider: str
    device: str
    confidence: float
    resolution: int
    sampling: int


class BatchProcessor:
    """Commit complete sources into a single streamed report, isolating recoverable failures."""

    def __init__(
        self,
        source: Callable[[Path, int], AbstractContextManager[CompletedSource]],
        exporter: ReportExporter,
        metadata: RunMetadata,
        progress: Callable[[SourceProgress], None],
    ) -> None:
        self._source = source
        self._exporter = exporter
        self._metadata = metadata
        self._progress = progress
        self.succeeded: list[tuple[str, SourceStatistics]] = []
        self.attempted_inputs = 0
        self.failures: list[FailedInput] = []
        self.skipped: tuple[str, ...] = ()
        self.interrupted = False
        self.started_at = datetime.now(UTC)
        self._started = perf_counter()
        self.final_summary: ProcessingSummary | None = None

    def process(self, paths: Sequence[Path]) -> ProcessingSummary:
        """Consume a run once. Report only fully processed source records."""
        records = self._records(paths)
        try:
            self._exporter.export_report(records, self._summary)
        finally:
            records.close()
        assert self.final_summary is not None
        return self.final_summary

    def _records(self, paths: Sequence[Path]) -> Generator[ReportRecord, None, None]:
        for index, path in enumerate(paths, 1):
            self._progress(SourceProgress(index, len(paths), path.name, "started"))
            self.attempted_inputs = index
            with ExitStack() as stack:
                try:
                    complete = stack.enter_context(self._source(path, index))
                except KeyboardInterrupt:
                    self.skipped = tuple(str(item) for item in paths[index - 1 :])
                    if not self.succeeded:
                        raise
                    self.interrupted = True
                    break
                except (ANPRError, OSError) as exc:
                    self.failures.append(FailedInput(str(path), type(exc).__name__, str(exc)))
                    self._progress(SourceProgress(index, len(paths), path.name, "failed"))
                    if isinstance(exc, RecognitionUnavailableError):
                        # Repeating requests against a quarantined worker cannot recover the run.
                        self.skipped = tuple(str(item) for item in paths[index:])
                        if not self.succeeded:
                            raise
                        break
                    continue
                # Errors while reading a committed result spool are fatal export errors.
                yield from complete.records
                self.succeeded.append((str(path), complete.statistics))
                self._progress(
                    SourceProgress(
                        index,
                        len(paths),
                        path.name,
                        "completed",
                        detections=complete.statistics.detections,
                    )
                )

    def _summary(self) -> ProcessingSummary:
        stats = [item for _, item in self.succeeded]
        counts: Counter[DecisionStatus] = Counter()
        for item in stats:
            counts.update(item.statuses)
        images = sum(not item.video for item in stats)
        videos = len(stats) - images
        elapsed = sum(item.duration_seconds for item in stats)
        sampled = sum(item.sampled_frames for item in stats)
        self.final_summary = ProcessingSummary(
            run_id=self._metadata.run_id,
            started_at_utc=self.started_at,
            completed_at_utc=datetime.now(UTC),
            execution_seconds=perf_counter() - self._started,
            source_files=len(stats),
            images=images,
            videos=videos,
            decoded_frames=sum(item.decoded_frames for item in stats),
            sampled_frames=sampled,
            detections=sum(item.detections for item in stats),
            detection_calls=sum(item.detection_calls for item in stats),
            ocr_calls=sum(item.ocr_calls for item in stats),
            unique_tracks=sum(item.tracks for item in stats),
            observations_consolidated=sum(item.observations_consolidated for item in stats),
            duplicate_tracks_suppressed=sum(item.duplicate_tracks for item in stats),
            detection_ms=sum(item.detection_ms for item in stats),
            ocr_ms=sum(item.ocr_ms for item in stats),
            processing_fps=(images + sampled) / elapsed if elapsed else None,
            detection_model=self._metadata.model,
            ocr_provider=self._metadata.provider,
            inference_device=self._metadata.device,
            detection_confidence=self._metadata.confidence,
            input_resolution=self._metadata.resolution,
            frame_sampling_interval=self._metadata.sampling,
            expected_recognitions=sum(counts.values()),
            expected_accepted=counts[DecisionStatus.ACCEPTED],
            expected_review=counts[DecisionStatus.REVIEW_REQUIRED],
            expected_rejected=counts[DecisionStatus.REJECTED],
            expected_unreadable=counts[DecisionStatus.UNREADABLE],
            timing_basis="Source processing and report row streaming, excluding model "
            "initialization and final XLSX serialization",
            video_completion_warnings=self.completion_warnings(),
        )
        return self.final_summary

    def completion_warnings(self) -> tuple[VideoCompletionWarning, ...]:
        """Return advisory discrepancies for sources that completed processing."""
        return tuple(
            warning
            for path, stats in self.succeeded
            if (warning := stats.completion_warning(Path(path).name)) is not None
        )
