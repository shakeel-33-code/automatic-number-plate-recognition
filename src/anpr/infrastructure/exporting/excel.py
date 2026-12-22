"""Streaming Excel reports with literal text and atomic destination publication."""

import logging
import os
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkstemp
from typing import Any, TypeAlias
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook  # type: ignore[import-untyped]
from openpyxl.cell import WriteOnlyCell  # type: ignore[import-untyped]
from openpyxl.formatting.rule import CellIsRule  # type: ignore[import-untyped]
from openpyxl.styles import Alignment, Font, PatternFill  # type: ignore[import-untyped]
from openpyxl.utils import get_column_letter  # type: ignore[import-untyped]
from openpyxl.writer.excel import ExcelWriter  # type: ignore[import-untyped]

from anpr.application.exceptions import ExportError
from anpr.application.registration_decision import DecisionStatus
from anpr.application.reporting import ProcessingSummary, ReportRecord
from anpr.core.paths import validate_excel_filename
from anpr.domain.models import PlateEvent

logger = logging.getLogger(__name__)
MAX_ROWS = 1_048_576
MAX_CELL_LENGTH = 32_767
DATE_FORMAT = 'yyyy-mm-dd hh:mm:ss.000 "UTC"'
PERCENT_FORMAT = "0.00%"
DECIMAL_FORMAT = "#,##0.000"
INTEGER_FORMAT = "#,##0"

RECOGNITION_HEADERS = (
    "Serial number",
    "Registration candidate",
    "Recognition decision",
    "Detection confidence",
    "OCR confidence",
    "Source filename",
    "Source type",
    "Frame number",
    "Video timestamp (s)",
    "Track ID",
    "First observation (s)",
    "Last observation (s)",
    "Observation count",
    "Consensus support",
    "Processing date and time (UTC)",
    "Source ID",
)
REVIEW_HEADERS = (
    "Serial number",
    "Source filename",
    "Track ID",
    "Frame number",
    "Video timestamp (s)",
    "Raw OCR text",
    "Normalized registration",
    "Suggested corrections (review only)",
    "Detection confidence",
    "OCR confidence",
    "Consensus support",
    "Validation status",
    "Review reason",
    "Recognition decision",
    "Processing timestamp (UTC)",
    "Primary raw OCR text",
    "Retry raw OCR text",
    "Competing candidates",
    "Source ID",
)
SUMMARY_HEADERS = ("Metric", "Value", "Definition / unit")
_HEADER_FILL = PatternFill("solid", fgColor="193754")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_BODY_FONT = Font(name="Calibri", size=11, color="25364A")
_BAND_FILL = PatternFill("solid", fgColor="F1F5F9")
_STATUS_COLORS = {
    DecisionStatus.ACCEPTED: ("DCFCE7", "166534"),
    DecisionStatus.REVIEW_REQUIRED: ("FEF3C7", "854D0E"),
    DecisionStatus.REJECTED: ("FEE2E2", "991B1B"),
    DecisionStatus.UNREADABLE: ("E5E7EB", "374151"),
}
CellValue: TypeAlias = str | int | float | datetime | None


def _literal(text: str) -> str:
    """Escape illegal XML code points visibly and enforce Excel's UTF-16 cell limit."""
    parts = []
    for character in text:
        code = ord(character)
        if (
            code in (9, 10, 13)
            or 32 <= code <= 0xD7FF
            or 0xE000 <= code <= 0xFFFD
            or 0x10000 <= code <= 0x10FFFF
        ):
            parts.append(character)
        else:
            parts.append(f"\\u{code:04X}")
    safe = "".join(parts)
    if len(safe.encode("utf-16-le")) // 2 > MAX_CELL_LENGTH:
        raise ExportError("Text exceeds Excel's 32,767-character cell limit")
    return safe


def _cell(sheet: Any, value: CellValue, number_format: str | None = None) -> Any:
    if isinstance(value, str):
        cell = WriteOnlyCell(sheet, value=_literal(value))
        # In particular, force formula-like and Excel error strings to literal inline text.
        cell.data_type = "s"
        cell.number_format = "@"
    elif isinstance(value, datetime):
        cell = WriteOnlyCell(sheet, value=value.astimezone(UTC).replace(tzinfo=None))
        cell.number_format = DATE_FORMAT
    else:
        cell = WriteOnlyCell(sheet, value=value)
    if number_format is not None:
        cell.number_format = number_format
    cell.font = _BODY_FONT
    return cell


def _sheet(workbook: Any, title: str, headers: Sequence[str], widths: Sequence[float]) -> Any:
    sheet = workbook.create_sheet(title)
    sheet.freeze_panes = "A2"
    sheet.sheet_view.showGridLines = False
    sheet.row_dimensions[1].height = 32
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    row = []
    for header in headers:
        cell = _cell(sheet, header)
        cell.fill, cell.font = _HEADER_FILL, _HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        row.append(cell)
    sheet.append(row)
    return sheet


def _append(
    sheet: Any,
    index: int,
    values: Sequence[CellValue],
    formats: dict[int, str],
    status_column: int | None = None,
    status: DecisionStatus | None = None,
    wrap_columns: frozenset[int] = frozenset(),
) -> None:
    if index >= MAX_ROWS:
        raise ExportError("Excel worksheet row limit exceeded")
    cells = []
    for column, value in enumerate(values, 1):
        cell = _cell(sheet, value, formats.get(column))
        if index % 2 == 0:
            cell.fill = _BAND_FILL
        cell.alignment = Alignment(vertical="top", wrap_text=column in wrap_columns)
        if column == status_column and status is not None:
            background, foreground = _STATUS_COLORS[status]
            cell.fill = PatternFill("solid", fgColor=background)
            cell.font = Font(name="Calibri", size=11, color=foreground, bold=True)
        cells.append(cell)
    sheet.append(cells)


def _finish_table(sheet: Any, rows: int, columns: int, status_column: str | None = None) -> None:
    sheet.auto_filter.ref = f"A1:{get_column_letter(columns)}{rows + 1}"
    if rows and status_column:
        for status, (background, foreground) in _STATUS_COLORS.items():
            rule = CellIsRule(
                operator="equal",
                formula=[f'"{status.value}"'],
                fill=PatternFill("solid", fgColor=background),
                font=Font(color=foreground, bold=True),
            )
            sheet.conditional_formatting.add(f"{status_column}2:{status_column}{rows + 1}", rule)


def _recognition_row(index: int, item: ReportRecord) -> tuple[CellValue, ...]:
    return (
        index,
        item.registration,
        item.status,
        item.detection_confidence,
        item.ocr_confidence,
        item.metadata.source_filename,
        item.source_type,
        item.metadata.frame_number,
        item.metadata.video_timestamp_seconds,
        item.track_id,
        item.first_seen_seconds,
        item.last_seen_seconds,
        item.observation_count,
        item.consensus_support,
        item.processed_at_utc,
        item.source_id,
    )


def _review_row(index: int, item: ReportRecord) -> tuple[CellValue, ...]:
    return (
        index,
        item.metadata.source_filename,
        item.track_id,
        item.metadata.frame_number,
        item.metadata.video_timestamp_seconds,
        item.raw_text,
        item.registration,
        "\n".join(item.corrections) or None,
        item.detection_confidence,
        item.ocr_confidence,
        item.consensus_support,
        item.validation,
        "\n".join(item.reasons) or None,
        item.status,
        item.processed_at_utc,
        item.primary_raw_text,
        item.retry_raw_text,
        "\n".join(item.competing_candidates) or None,
        item.source_id,
    )


def _average(total: float | None, count: int | None) -> float | None:
    return total / count if total is not None and count else None


def _summary_rows(
    summary: ProcessingSummary, statuses: Counter[DecisionStatus]
) -> list[tuple[str, CellValue, str, str | None]]:
    total = sum(statuses.values())
    duplicates = (
        summary.observations_consolidated + summary.duplicate_tracks_suppressed
        if summary.observations_consolidated is not None
        and summary.duplicate_tracks_suppressed is not None
        else None
    )
    expected = (
        (summary.expected_recognitions, total),
        (summary.expected_accepted, statuses[DecisionStatus.ACCEPTED]),
        (summary.expected_review, statuses[DecisionStatus.REVIEW_REQUIRED]),
        (summary.expected_rejected, statuses[DecisionStatus.REJECTED]),
        (summary.expected_unreadable, statuses[DecisionStatus.UNREADABLE]),
    )
    if any(value is not None and value != actual for value, actual in expected):
        raise ExportError("Processing summary disagrees with the exported recognition decisions")
    if (
        summary.detections is not None
        and duplicates is not None
        and summary.detections - duplicates != total
    ):
        raise ExportError("Detection and consolidation totals do not reconcile")
    return [
        ("Processing run identifier", summary.run_id, "Source processing run(s)", None),
        ("Processing start (UTC)", summary.started_at_utc, "Recorded start", None),
        ("Processing completion (UTC)", summary.completed_at_utc, "Recorded completion", None),
        (
            "Total execution duration (s)",
            summary.execution_seconds,
            summary.timing_basis or "Measured wall time",
            DECIMAL_FORMAT,
        ),
        ("Total source files", summary.source_files, "Processed file instances", INTEGER_FORMAT),
        ("Total images processed", summary.images, "Image files", INTEGER_FORMAT),
        ("Total videos processed", summary.videos, "Recorded video files", INTEGER_FORMAT),
        (
            "Total decoded frames",
            summary.decoded_frames,
            "Video frames successfully decoded",
            INTEGER_FORMAT,
        ),
        (
            "Total sampled frames",
            summary.sampled_frames,
            "Video frames selected for inference",
            INTEGER_FORMAT,
        ),
        (
            "Total detections",
            summary.detections,
            "Plate detections before consolidation",
            INTEGER_FORMAT,
        ),
        ("Detection calls", summary.detection_calls, "Detector invocations", INTEGER_FORMAT),
        ("Total OCR calls", summary.ocr_calls, "Initial reads and actual retries", INTEGER_FORMAT),
        (
            "Unique tracks",
            summary.unique_tracks,
            "Source-local tracks before suppression",
            INTEGER_FORMAT,
        ),
        (
            "Observations consolidated",
            summary.observations_consolidated,
            "Additional observations within tracks",
            INTEGER_FORMAT,
        ),
        (
            "Duplicate tracks suppressed",
            summary.duplicate_tracks_suppressed,
            "Fragmented tracks suppressed",
            INTEGER_FORMAT,
        ),
        (
            "Duplicate observations suppressed",
            duplicates,
            "Consolidated observations plus suppressed tracks",
            INTEGER_FORMAT,
        ),
        ("Recognition outcomes", total, "Rows in Recognitions", INTEGER_FORMAT),
        (
            "Accepted events",
            statuses[DecisionStatus.ACCEPTED],
            "Accepted consolidated outcomes",
            INTEGER_FORMAT,
        ),
        (
            "Review-required outcomes",
            statuses[DecisionStatus.REVIEW_REQUIRED],
            "Review required",
            INTEGER_FORMAT,
        ),
        (
            "Rejected outcomes",
            statuses[DecisionStatus.REJECTED],
            "Rejected decisions",
            INTEGER_FORMAT,
        ),
        (
            "Unreadable outcomes",
            statuses[DecisionStatus.UNREADABLE],
            "Unreadable detected plates or tracks",
            INTEGER_FORMAT,
        ),
        (
            "Manual Review rows",
            total - statuses[DecisionStatus.ACCEPTED],
            "All unaccepted outcomes",
            INTEGER_FORMAT,
        ),
        (
            "Average detection latency (ms)",
            _average(summary.detection_ms, summary.detection_calls),
            "Per detector call",
            DECIMAL_FORMAT,
        ),
        (
            "Average OCR latency (ms)",
            _average(summary.ocr_ms, summary.ocr_calls),
            "Per actual OCR call",
            DECIMAL_FORMAT,
        ),
        (
            "Overall processing FPS",
            summary.processing_fps,
            "Processed image and sampled video frames per measured second",
            DECIMAL_FORMAT,
        ),
        ("Detection model", summary.detection_model, "Recorded checkpoint", None),
        ("OCR provider", summary.ocr_provider, "Recorded recognition engine", None),
        ("Inference device", summary.inference_device, "Recorded detector device", None),
        (
            "Detection confidence threshold",
            summary.detection_confidence,
            "Configured detection threshold",
            PERCENT_FORMAT,
        ),
        (
            "Input resolution",
            summary.input_resolution,
            "Inference image size in pixels",
            INTEGER_FORMAT,
        ),
        (
            "Frame sampling interval",
            summary.frame_sampling_interval,
            "Every Nth source frame",
            INTEGER_FORMAT,
        ),
        ("Missing values", None, "Blank cells indicate unavailable or inapplicable values", None),
        (
            "Registration decisions",
            None,
            "Candidates require the disposition shown in Recognitions",
            None,
        ),
        (
            "Video completion warnings",
            len(summary.video_completion_warnings),
            "Completed decodes with advisory frame-count discrepancies",
            INTEGER_FORMAT,
        ),
        *[
            (f"Video frame-count warning {index}", warning.decode_end, warning.message, None)
            for index, warning in enumerate(summary.video_completion_warnings, 1)
        ],
    ]


def _cleanup_workbook(workbook: Any) -> None:
    # OpenPyXL 3.1 write-only worksheets spool XML to temporary files. Closing a
    # workbook alone does not remove these on failure before archive finalization.
    for sheet in workbook.worksheets:
        writer = sheet._writer
        if writer is not None and Path(writer.out).exists():
            try:
                if not sheet.closed:
                    sheet.close()
            except Exception:
                logger.warning("Could not finalize an abandoned worksheet spool")
            try:
                writer.close()
            except Exception:
                logger.warning("Could not close an abandoned worksheet spool")
            try:
                writer.cleanup()
            except Exception:
                logger.warning("Could not remove an abandoned worksheet spool")
    try:
        workbook.close()
    except OSError:
        logger.warning("Could not close an abandoned workbook")


class ExcelResultExporter:
    """Implement both accepted-only and decision-aware streaming workbook exports."""

    def __init__(self, destination: Path, *, overwrite: bool = False) -> None:
        try:
            validate_excel_filename(destination.name)
        except ValueError as exc:
            raise ExportError("Invalid Excel output filename") from exc
        self.destination = destination
        self._overwrite = overwrite

    def export(self, events: Iterable[PlateEvent]) -> None:
        """Preserve ResultExporter compatibility for callers with accepted events only."""
        self.export_report(
            (ReportRecord.from_event(event) for event in events),
            lambda: ProcessingSummary(uuid4().hex),
        )

    def export_report(
        self, records: Iterable[ReportRecord], summary: Callable[[], ProcessingSummary]
    ) -> None:
        """Write rows once, reconcile measured totals, and atomically publish the workbook."""
        target = self.destination
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and (not self._overwrite or not target.is_file()):
                raise ExportError("Excel destination already exists or is not a file")
            descriptor, filename = mkstemp(prefix=".anpr-", suffix=".xlsx", dir=target.parent)
            os.close(descriptor)
        except OSError as exc:
            raise ExportError("Unable to prepare Excel destination") from exc
        temporary = Path(filename)
        workbook = None
        statuses: Counter[DecisionStatus] = Counter()
        review_count = 0
        try:
            try:
                workbook = Workbook(write_only=True)
                recognitions = _sheet(
                    workbook,
                    "Recognitions",
                    RECOGNITION_HEADERS,
                    (12, 24, 23, 17, 16, 28, 13, 14, 17, 12, 18, 18, 15, 17, 30, 32),
                )
                review = _sheet(
                    workbook,
                    "Manual Review",
                    REVIEW_HEADERS,
                    (12, 28, 12, 14, 17, 28, 24, 32, 17, 16, 17, 19, 45, 23, 30, 28, 28, 32, 32),
                )
                totals = _sheet(workbook, "Processing Summary", SUMMARY_HEADERS, (36, 33, 78))
            except Exception as exc:
                raise ExportError("Unable to initialize Excel worksheets") from exc
            for serial, record in enumerate(records, 1):
                try:
                    _append(
                        recognitions,
                        serial,
                        _recognition_row(serial, record),
                        {
                            4: PERCENT_FORMAT,
                            5: PERCENT_FORMAT,
                            9: DECIMAL_FORMAT,
                            11: DECIMAL_FORMAT,
                            12: DECIMAL_FORMAT,
                        },
                        3,
                        record.status,
                    )
                    statuses[record.status] += 1
                    if record.status is not DecisionStatus.ACCEPTED:
                        review_count += 1
                        _append(
                            review,
                            review_count,
                            _review_row(serial, record),
                            {5: DECIMAL_FORMAT, 9: PERCENT_FORMAT, 10: PERCENT_FORMAT},
                            14,
                            record.status,
                            frozenset({6, 7, 8, 13, 16, 17, 18}),
                        )
                except ExportError:
                    raise
                except Exception as exc:
                    raise ExportError("Unable to serialize an Excel recognition record") from exc
            measured = summary()
            try:
                rows = _summary_rows(measured, statuses)
                for index, (label, value, definition, number_format) in enumerate(rows, 1):
                    _append(
                        totals,
                        index,
                        (label, value, definition),
                        {2: number_format} if number_format else {},
                        wrap_columns=frozenset({3}),
                    )
                _finish_table(recognitions, sum(statuses.values()), len(RECOGNITION_HEADERS), "C")
                _finish_table(review, review_count, len(REVIEW_HEADERS), "N")
                _finish_table(totals, len(rows), len(SUMMARY_HEADERS))
                # Own the ZIP handle explicitly so failed OpenPyXL writes release it on Windows.
                workbook.properties.modified = datetime.now(UTC).replace(tzinfo=None)
                with ZipFile(temporary, "w", ZIP_DEFLATED, allowZip64=True) as archive:
                    ExcelWriter(workbook, archive).write_data()
                if self._overwrite:
                    os.replace(temporary, target)
                elif os.name == "nt":
                    os.rename(temporary, target)  # Fails atomically if another writer won the race.
                else:
                    os.link(temporary, target)  # Same-directory atomic no-clobber publication.
            except ExportError:
                raise
            except Exception as exc:
                raise ExportError("Unable to finalize Excel workbook") from exc
        finally:
            if workbook is not None:
                _cleanup_workbook(workbook)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove a temporary Excel output file")
