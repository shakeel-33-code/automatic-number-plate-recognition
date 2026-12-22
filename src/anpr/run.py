"""Run lifecycle, safe artifact destinations, and batch summary publication."""

import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp, mkstemp
from time import perf_counter
from typing import Any

from anpr.application.batch import BatchProcessor, RunMetadata, SourceProgress
from anpr.application.reporting import ProcessingSummary
from anpr.bootstrap import bootstrap
from anpr.core.config import Settings
from anpr.core.logging import scoped_logging
from anpr.domain.exceptions import ANPRError
from anpr.infrastructure.exporting.json_records import JsonRecordingExporter
from anpr.infrastructure.local_source import LocalSourceProcessor
from anpr.infrastructure.media.discovery import DiscoveredInputs

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunResult:
    directory: Path
    status: str
    exit_code: int
    summary: dict[str, Any]


def _write_summary(path: Path, value: dict[str, Any], records: Path | None = None) -> None:
    """Publish summary and recognition array atomically without retaining report rows in RAM."""
    descriptor, name = mkstemp(prefix=".summary-", suffix=".json", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            encoded = json.dumps(value, indent=2, default=str, ensure_ascii=False, allow_nan=False)
            stream.write(encoded[:-1].rstrip())
            if value:
                stream.write(",")
            stream.write('\n  "recognitions": [')
            if records is not None:
                with records.open(encoding="utf-8") as recognition_stream:
                    for index, line in enumerate(recognition_stream):
                        if index:
                            stream.write(",")
                        stream.write("\n    ")
                        stream.write(line.rstrip("\r\n"))
            stream.write("\n  ]\n}\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def execute_run(
    settings: Settings,
    discovered: DiscoveredInputs,
    progress: Callable[[SourceProgress], None],
    *,
    annotate: bool,
    save_crops: bool,
) -> RunResult:
    """Create a unique private run, process sources, and publish a factual run summary."""
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(mkdtemp(prefix=f"run_{stamp}_", dir=settings.output_dir)).resolve()
    (directory / "logs").mkdir()
    recognition_spool = directory / ".recognitions.jsonl"
    started_at = datetime.now(UTC)
    started = perf_counter()
    batch: BatchProcessor | None = None
    statistics: ProcessingSummary | None = None
    initialization: dict[str, object] = {}
    failure: dict[str, str] | None = None
    status, code = "failed", 1
    with (
        (directory / "logs" / "application.jsonl").open("x", encoding="utf-8") as log,
        scoped_logging(settings.log_level, log),
    ):
        try:
            logger.info(
                "Initializing processing run", extra={"context": {"run_id": directory.name}}
            )
            progress(SourceProgress(0, len(discovered.paths), "Models", "initializing"))
            with bootstrap(settings, directory) as dependencies:
                initialization = {
                    "detector_device": dependencies.detector_device,
                    "ocr_provider": settings.ocr_provider,
                    "ocr_device": dependencies.ocr_device,
                    "detector_initialization_ms": dependencies.detector_initialization_ms,
                    "ocr_initialization_ms": dependencies.ocr_initialization_ms,
                }
                progress(
                    SourceProgress(
                        0,
                        len(discovered.paths),
                        f"{dependencies.detector_device} / {settings.ocr_provider} "
                        f"({dependencies.ocr_device})",
                        "initialized",
                    )
                )
                source_processor = LocalSourceProcessor(
                    dependencies.media,
                    dependencies.images,
                    dependencies.videos,
                    directory,
                    len(discovered.paths),
                    progress,
                    annotate=annotate,
                    save_crops=save_crops,
                    crop_padding=settings.plate_crop_padding,
                )
                metadata = RunMetadata(
                    directory.name,
                    settings.model_path.name,
                    settings.ocr_provider,
                    dependencies.detector_device,
                    settings.detection_confidence,
                    settings.input_image_size,
                    settings.frame_sampling_interval,
                )
                batch = BatchProcessor(
                    source_processor.open,
                    JsonRecordingExporter(dependencies.exporter, recognition_spool),
                    metadata,
                    progress,
                )
                batch.failures.extend(discovered.failures)
                statistics = batch.process(discovered.paths)
            if batch.interrupted:
                status, code = "interrupted", 130
                logger.info("Processing interrupted after committing completed source records")
            elif batch.failures:
                status, code = ("partial_failure", 3) if batch.succeeded else ("failed", 1)
            else:
                status, code = "completed", 0
        except KeyboardInterrupt:
            status, code = "interrupted", 130
            logger.info("Processing interrupted by operator")
        except (ANPRError, OSError, ValueError) as exc:
            failure = {"type": type(exc).__name__, "message": str(exc)}
            logger.error(
                "Processing run failed", extra={"context": {"error_type": type(exc).__name__}}
            )
        except Exception as exc:
            failure = {
                "type": type(exc).__name__,
                "message": "Unexpected application failure. See the private log.",
            }
            logger.exception("Unexpected processing run failure")
    failed = batch.failures if batch is not None else discovered.failures
    sources = batch.succeeded if batch is not None else []
    attempted = batch.attempted_inputs if batch is not None else 0
    skipped = batch.skipped if batch is not None else ()
    if not skipped:
        skipped = tuple(str(path) for path in discovered.paths[attempted:])
    workbook = directory / settings.excel_filename
    workbook_published = statistics is not None and workbook.is_file()
    warnings = batch.completion_warnings() if batch is not None else ()
    artifacts = {
        "workbook": str(workbook) if workbook_published else None,
        "summary": str(directory / "summary.json"),
        "logs": str(directory / "logs"),
        "annotated": str(directory / "annotated") if (directory / "annotated").is_dir() else None,
        "plate_crops": str(directory / "plate_crops")
        if (directory / "plate_crops").is_dir()
        else None,
    }
    source_summaries = []
    serial = 1
    for name, stats in sources:
        count = sum(stats.statuses.values())
        source_summaries.append(
            {
                "source": name,
                **asdict(stats),
                "statuses": dict(stats.statuses),
                "first_recognition_serial": serial if count and workbook_published else None,
                "last_recognition_serial": serial + count - 1
                if count and workbook_published
                else None,
            }
        )
        serial += count
    summary: dict[str, Any] = {
        "run_id": directory.name,
        "status": status,
        "exit_code": code,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": perf_counter() - started,
        "selected_inputs": len(discovered.paths),
        "attempted_inputs": attempted,
        "successful_inputs": len(sources),
        "failed_inputs": [asdict(item) for item in failed],
        "video_completion_warnings": [
            {**asdict(warning), "message": warning.message} for warning in warnings
        ],
        "skipped_inputs": skipped,
        "error": failure,
        "initialization": initialization,
        "configuration": settings.model_dump(mode="json"),
        "statistics": asdict(statistics) if statistics is not None else None,
        "performance": {
            "average_detection_ms": (
                statistics.detection_ms / statistics.detection_calls
                if statistics and statistics.detection_ms is not None and statistics.detection_calls
                else None
            ),
            "average_ocr_ms": (
                statistics.ocr_ms / statistics.ocr_calls
                if statistics and statistics.ocr_ms is not None and statistics.ocr_calls
                else None
            ),
        },
        "sources": source_summaries,
        "artifacts": artifacts,
    }
    try:
        _write_summary(
            directory / "summary.json", summary, recognition_spool if workbook_published else None
        )
    finally:
        recognition_spool.unlink(missing_ok=True)
    return RunResult(directory, status, code, summary)
