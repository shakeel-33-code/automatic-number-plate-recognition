"""Export and reopen a private workbook using measured image and video artifacts only."""

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from itertools import zip_longest
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

from openpyxl import load_workbook  # type: ignore[import-untyped]

from anpr.application.registration_decision import DecisionStatus
from anpr.application.reporting import ReportRecord
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.domain.exceptions import ANPRError
from anpr.infrastructure.exporting.excel import (
    PERCENT_FORMAT,
    RECOGNITION_HEADERS,
    REVIEW_HEADERS,
    SUMMARY_HEADERS,
    ExcelResultExporter,
    _literal,
)
from scripts.export_artifacts import NO_RECORDED_CONFIG, ArtifactReport, RecordedDetectorConfig

logger = logging.getLogger(__name__)


def _excel_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    naive = value.astimezone(UTC).replace(tzinfo=None)
    return naive.replace(microsecond=0) + timedelta(milliseconds=round(naive.microsecond / 1000))


def _verify_cells(cells: Sequence[Any], expected: Sequence[object]) -> None:
    if len(cells) != len(expected):
        raise ValueError("Unexpected workbook row width")
    for cell, value in zip(cells, expected, strict=True):
        if isinstance(value, datetime):
            value = _excel_datetime(value)
        if isinstance(value, str):
            value = _literal(value)
        if value == "":
            value = None  # Excel does not retain empty inline strings.
        actual = cell.value
        if isinstance(value, float):
            if not isinstance(actual, (int, float)) or abs(actual - value) > 1e-9:
                raise ValueError("Workbook numeric value disagrees with source")
        elif actual != value:
            raise ValueError("Workbook cell disagrees with source")
        if isinstance(value, str) and cell.data_type != "s":
            raise ValueError("Report text is not stored as a literal string")


def _expected_recognition(serial: int, record: ReportRecord) -> tuple[object, ...]:
    return (
        serial,
        record.registration,
        record.status,
        record.detection_confidence,
        record.ocr_confidence,
        record.metadata.source_filename,
        record.source_type,
        record.metadata.frame_number,
        record.metadata.video_timestamp_seconds,
        record.track_id,
        record.first_seen_seconds,
        record.last_seen_seconds,
        record.observation_count,
        record.consensus_support,
        record.processed_at_utc,
        record.source_id,
    )


def _expected_review(serial: int, record: ReportRecord) -> tuple[object, ...]:
    return (
        serial,
        record.metadata.source_filename,
        record.track_id,
        record.metadata.frame_number,
        record.metadata.video_timestamp_seconds,
        record.raw_text,
        record.registration,
        "\n".join(record.corrections) or None,
        record.detection_confidence,
        record.ocr_confidence,
        record.consensus_support,
        record.validation,
        "\n".join(record.reasons) or None,
        record.status,
        record.processed_at_utc,
        record.primary_raw_text,
        record.retry_raw_text,
        "\n".join(record.competing_candidates) or None,
        record.source_id,
    )


def verify_workbook(path: Path, report: ArtifactReport) -> dict[str, Any]:
    """Reopen a sample workbook and reconcile every exported cell against source decisions."""
    workbook = load_workbook(path)
    try:
        if workbook.sheetnames != ["Recognitions", "Manual Review", "Processing Summary"]:
            raise ValueError("Unexpected workbook sheet structure")
        recognition, review, summary = workbook.worksheets
        for sheet, headers in zip(
            workbook.worksheets, (RECOGNITION_HEADERS, REVIEW_HEADERS, SUMMARY_HEADERS), strict=True
        ):
            _verify_cells(sheet[1], headers)
            if sheet.freeze_panes != "A2" or not sheet.auto_filter.ref or not sheet["A1"].font.bold:
                raise ValueError("Workbook header formatting or filtering is missing")
        review_rows = iter(review.iter_rows(min_row=2)) if review.max_row > 1 else iter(())
        recognition_rows = recognition.iter_rows(min_row=2) if recognition.max_row > 1 else iter(())
        counts: Counter[str] = Counter()
        for serial, pair in enumerate(zip_longest(report.records(), recognition_rows), 1):
            record, cells = pair
            if record is None or cells is None:
                raise ValueError("Recognition row count disagrees with source")
            _verify_cells(cells, _expected_recognition(serial, record))
            if cells[3].number_format != PERCENT_FORMAT or cells[4].number_format != PERCENT_FORMAT:
                raise ValueError("Recognition confidence format is missing")
            counts[record.status] += 1
            if record.status is not DecisionStatus.ACCEPTED:
                review_cells = next(review_rows, None)
                if review_cells is None:
                    raise ValueError("Manual review record was lost")
                _verify_cells(review_cells, _expected_review(serial, record))
                if (
                    review_cells[8].number_format != PERCENT_FORMAT
                    or review_cells[9].number_format != PERCENT_FORMAT
                ):
                    raise ValueError("Review confidence format is missing")
        if next(review_rows, None) is not None:
            raise ValueError("Unexpected extra manual review rows")
        measured = report.summary()
        metrics = {row[0].value: row[1].value for row in summary.iter_rows(min_row=2)}
        expected = {
            "Processing run identifier": measured.run_id,
            "Processing start (UTC)": _excel_datetime(measured.started_at_utc),
            "Processing completion (UTC)": _excel_datetime(measured.completed_at_utc),
            "Total execution duration (s)": measured.execution_seconds,
            "Recognition outcomes": sum(counts.values()),
            "Accepted events": counts[DecisionStatus.ACCEPTED],
            "Review-required outcomes": counts[DecisionStatus.REVIEW_REQUIRED],
            "Rejected outcomes": counts[DecisionStatus.REJECTED],
            "Unreadable outcomes": counts[DecisionStatus.UNREADABLE],
            "Manual Review rows": sum(counts.values()) - counts[DecisionStatus.ACCEPTED],
            "Total source files": measured.source_files,
            "Total images processed": measured.images,
            "Total videos processed": measured.videos,
            "Total decoded frames": measured.decoded_frames,
            "Video completion warnings": len(measured.video_completion_warnings),
            "Total sampled frames": measured.sampled_frames,
            "Total detections": measured.detections,
            "Detection calls": measured.detection_calls,
            "Total OCR calls": measured.ocr_calls,
            "Unique tracks": measured.unique_tracks,
            "Observations consolidated": measured.observations_consolidated,
            "Duplicate tracks suppressed": measured.duplicate_tracks_suppressed,
            "Duplicate observations suppressed": (
                measured.observations_consolidated + measured.duplicate_tracks_suppressed
                if measured.observations_consolidated is not None
                and measured.duplicate_tracks_suppressed is not None
                else None
            ),
            "Average detection latency (ms)": measured.detection_ms / measured.detection_calls
            if measured.detection_ms is not None and measured.detection_calls
            else None,
            "Average OCR latency (ms)": measured.ocr_ms / measured.ocr_calls
            if measured.ocr_ms is not None and measured.ocr_calls
            else None,
            "Overall processing FPS": measured.processing_fps,
            "Detection model": measured.detection_model,
            "OCR provider": measured.ocr_provider,
            "Inference device": measured.inference_device,
            "Detection confidence threshold": measured.detection_confidence,
            "Input resolution": measured.input_resolution,
            "Frame sampling interval": measured.frame_sampling_interval,
        }
        for name, value in expected.items():
            actual = metrics[name]
            if isinstance(value, float) and isinstance(actual, (float, int)):
                if abs(actual - value) > 1e-9:
                    raise ValueError("Processing Summary numeric metric disagrees with source")
            elif actual != value:
                raise ValueError("Processing Summary metric disagrees with source")
        if recognition.max_row > 1 and not len(recognition.conditional_formatting):
            raise ValueError("Recognition decision conditional formatting is missing")
        return {
            "recognition_rows": recognition.max_row - 1,
            "manual_review_rows": review.max_row - 1,
            "summary_rows": summary.max_row - 1,
            "statuses": dict(counts),
            "metrics": metrics,
        }
    finally:
        workbook.close()


def export_verified(
    destination: Path,
    image_runs: Sequence[Path],
    video_sources: Sequence[Path],
    *,
    overwrite: bool = False,
    legacy: RecordedDetectorConfig = NO_RECORDED_CONFIG,
) -> dict[str, Any]:
    report = ArtifactReport(image_runs, video_sources, legacy)
    started = perf_counter()
    ExcelResultExporter(destination, overwrite=overwrite).export_report(
        report.records(), report.summary
    )
    elapsed = perf_counter() - started
    validation = verify_workbook(destination, ArtifactReport(image_runs, video_sources, legacy))
    return {
        "workbook": destination.name,
        "export_seconds": elapsed,
        "file_bytes": destination.stat().st_size,
        "verified": True,
        **validation,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-run", action="append", type=Path, default=[])
    parser.add_argument("--video-source", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy-model")
    parser.add_argument("--legacy-confidence", type=float)
    parser.add_argument("--legacy-resolution", type=int)
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        configure_logging(settings.log_level)
        output = args.output
        if output is None:
            root = settings.output_dir / "export_verification"
            root.mkdir(parents=True, exist_ok=True)
            output = Path(mkdtemp(prefix="run_", dir=root)) / settings.excel_filename
        legacy = RecordedDetectorConfig(
            args.legacy_model, args.legacy_confidence, args.legacy_resolution
        )
        result = export_verified(
            output,
            args.image_run,
            args.video_source,
            overwrite=settings.excel_overwrite,
            legacy=legacy,
        )
        # Audit files also use unique names to preserve previous verification evidence.
        with (
            output.parent / f"{output.stem}_validation_{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json"
        ).open("x", encoding="utf-8") as proof:
            json.dump(result, proof, indent=2, default=str, allow_nan=False)
        print(
            f"Verified {result['recognition_rows']} recognition and "
            f"{result['manual_review_rows']} review rows: {output}"
        )
        return 0
    except (ANPRError, ValueError, OSError) as exc:
        logger.error(
            "Excel verification failed", extra={"context": {"error_type": type(exc).__name__}}
        )
        print(
            "Excel verification failed. Check source artifacts and output destination.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
