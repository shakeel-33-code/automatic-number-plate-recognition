"""Verify streamed Excel records, data safety, and transactional publication."""

import os
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from openpyxl import load_workbook  # type: ignore[import-untyped]
from openpyxl.worksheet._writer import ALL_TEMP_FILES  # type: ignore[import-untyped]
from openpyxl.writer.excel import ExcelWriter  # type: ignore[import-untyped]

from anpr.application.consensus import ConsensusPolicy, TrackObservation
from anpr.application.exceptions import ExportError
from anpr.application.interfaces import ReportExporter, ResultExporter
from anpr.application.registration_decision import DecisionStatus, RecognitionDecisionPolicy
from anpr.application.reporting import ProcessingSummary, ReportRecord
from anpr.application.video_processing import FinalizedTrack
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult, PlateEvent
from anpr.infrastructure.exporting import excel
from anpr.infrastructure.exporting.excel import (
    PERCENT_FORMAT,
    RECOGNITION_HEADERS,
    REVIEW_HEADERS,
    SUMMARY_HEADERS,
    ExcelResultExporter,
)

NOW = datetime(2026, 5, 1, 12, 30, 45, 123000, tzinfo=UTC)
DETECTION = Detection(BoundingBox(1, 2, 10, 8), 0.8)


def review_record() -> ReportRecord:
    policy = RecognitionDecisionPolicy()
    attempt = policy.assess(OCRResult("MH12 AB 1234", 0.91))
    return ReportRecord.from_image(FrameMetadata("car.jpg"), DETECTION, policy.decide(attempt), NOW)


def _summary(workbook: Any) -> dict[str, Any]:
    return {
        row[0]: row[1]
        for row in workbook["Processing Summary"].iter_rows(min_row=2, values_only=True)
    }


def test_result_exporter_contract_preserves_accepted_identifiers_and_timestamp(
    tmp_path: Path,
) -> None:
    path = tmp_path / "accepted.xlsx"
    exporter: ResultExporter = ExcelResultExporter(path)
    event = PlateEvent("001234", DETECTION, 0.97, FrameMetadata("car.jpg"), NOW)
    exporter.export(iter([event]))
    workbook = load_workbook(path)
    try:
        assert workbook.sheetnames == ["Recognitions", "Manual Review", "Processing Summary"]
        sheet = workbook["Recognitions"]
        assert tuple(cell.value for cell in sheet[1]) == RECOGNITION_HEADERS
        assert sheet["B2"].value == "001234" and sheet["B2"].data_type == "s"
        assert sheet["C2"].value == DecisionStatus.ACCEPTED
        assert sheet["D2"].value == 0.8 and sheet["E2"].value == 0.97
        assert sheet["D2"].number_format == sheet["E2"].number_format == PERCENT_FORMAT
        assert sheet["O2"].value == NOW.replace(tzinfo=None)
        assert sheet["H2"].value is None and sheet["J2"].value is None
        assert workbook["Manual Review"].max_row == 1
        assert _summary(workbook)["Accepted events"] == 1
        assert _summary(workbook)["Total source files"] is None
    finally:
        workbook.close()


def test_review_only_and_empty_export_headers_styles_filters(tmp_path: Path) -> None:
    for filename, rows in (("review.xlsx", [review_record()]), ("empty.xlsx", [])):
        path = tmp_path / filename
        exporter: ReportExporter = ExcelResultExporter(path)
        exporter.export_report(
            iter(rows), partial(ProcessingSummary, "run", expected_recognitions=len(rows))
        )
        workbook = load_workbook(path)
        try:
            for sheet, headers in zip(
                workbook.worksheets,
                (RECOGNITION_HEADERS, REVIEW_HEADERS, SUMMARY_HEADERS),
                strict=True,
            ):
                assert tuple(cell.value for cell in sheet[1]) == headers
                assert sheet.freeze_panes == "A2" and sheet.auto_filter.ref
                assert sheet["A1"].font.bold and sheet["A1"].fill.fgColor.rgb.endswith("193754")
                assert sheet.column_dimensions["A"].width >= 10
            assert workbook["Recognitions"].max_row == len(rows) + 1
            manual = workbook["Manual Review"]
            assert manual.max_row == len(rows) + 1
            assert _summary(workbook)["Accepted events"] == 0
            if rows:
                assert manual["F2"].value == "MH12 AB 1234"
                assert manual["G2"].value == "MH12AB1234"
                assert manual["N2"].value == DecisionStatus.REVIEW_REQUIRED
                assert len(manual.conditional_formatting) == 1
                assert manual["I2"].number_format == PERCENT_FORMAT
        finally:
            workbook.close()


def test_consolidated_tracks_suppress_fragments_and_preserve_support(tmp_path: Path) -> None:
    policy = RecognitionDecisionPolicy()
    first = FrameMetadata("clip.mp4", 1, 0.0)
    last = FrameMetadata("clip.mp4", 9, 0.8)
    decision = policy.decide(policy.assess(OCRResult("MH12AB1234", 0.99)))
    observations = (
        TrackObservation(1, first, DETECTION, decision),
        TrackObservation(1, last, DETECTION, decision),
    )
    track = FinalizedTrack(
        "clip", 1, first, last, 2, observations, ConsensusPolicy().select(observations), None
    )
    chosen = ReportRecord.from_track(track, NOW)
    assert chosen is not None and chosen.consensus_support == 2
    assert ReportRecord.from_track(replace(track, track_id=2, duplicate_of=1), NOW) is None
    path = tmp_path / "combined.xlsx"
    ExcelResultExporter(path).export_report(
        [review_record(), chosen],
        lambda: ProcessingSummary(
            "mixed",
            detections=4,
            observations_consolidated=1,
            duplicate_tracks_suppressed=1,
            unique_tracks=2,
            expected_recognitions=2,
            expected_review=2,
        ),
    )
    workbook = load_workbook(path)
    try:
        sheet = workbook["Recognitions"]
        assert sheet.max_row == 3
        assert sheet["G3"].value == "video" and sheet["J3"].value == 1
        assert sheet["K3"].value == 0 and sheet["L3"].value == 0.8
        assert sheet["M3"].value == 2 and sheet["N3"].value == 2
        assert _summary(workbook)["Duplicate observations suppressed"] == 2
    finally:
        workbook.close()


@pytest.mark.parametrize("payload", ["=1+1", "+SUM(1,2)", "-1+1", "@SUM(A1)", "#REF!", "00123"])
def test_untrusted_text_remains_literal_in_all_fields(tmp_path: Path, payload: str) -> None:
    # A filename can begin with a formula character, while raw OCR may contain anything.
    filename = payload.replace("/", "_") + ".jpg"
    record = replace(
        review_record(),
        metadata=FrameMetadata(filename),
        registration=payload,
        raw_text=payload,
        primary_raw_text=payload,
        retry_raw_text=payload,
        corrections=(payload,),
    )
    path = tmp_path / "literal.xlsx"
    ExcelResultExporter(path).export_report([record], lambda: ProcessingSummary(payload))
    workbook = load_workbook(path)
    try:
        for sheet_name, addresses in (
            ("Recognitions", ["B2"]),
            ("Manual Review", ["F2", "G2", "H2", "P2", "Q2"]),
            ("Processing Summary", ["B2"]),
        ):
            for address in addresses:
                cell = workbook[sheet_name][address]
                assert cell.value == payload and cell.data_type == "s"
        assert workbook["Recognitions"]["F2"].data_type == "s"
    finally:
        workbook.close()


def test_controls_are_visible_and_cell_overflow_fails_without_partial_file(tmp_path: Path) -> None:
    record = replace(review_record(), raw_text="A\x00B\x0cC\ud800")
    path = tmp_path / "controls.xlsx"
    ExcelResultExporter(path).export_report([record], lambda: ProcessingSummary("run"))
    workbook = load_workbook(path)
    try:
        assert workbook["Manual Review"]["F2"].value == r"A\u0000B\u000CC\uD800"
    finally:
        workbook.close()
    oversized = tmp_path / "too_long.xlsx"
    with pytest.raises(ExportError, match="cell limit"):
        ExcelResultExporter(oversized).export_report(
            [replace(record, raw_text="x" * 32768)], lambda: ProcessingSummary("run")
        )
    assert not oversized.exists() and not list(tmp_path.glob(".anpr-*.xlsx"))


@pytest.mark.parametrize("filename", ["CON.xlsx", "bad.txt", "bad:name.xlsx", "NUL.xlsx"])
def test_filename_validation(tmp_path: Path, filename: str) -> None:
    with pytest.raises(ExportError, match="filename"):
        ExcelResultExporter(tmp_path / filename)


def test_generator_consumed_once_and_summary_called_after_records(tmp_path: Path) -> None:
    consumed = 0

    def records() -> Iterator[ReportRecord]:
        nonlocal consumed
        for _ in range(3):
            consumed += 1
            yield review_record()

    def summary() -> ProcessingSummary:
        assert consumed == 3
        return ProcessingSummary("stream", expected_recognitions=3)

    destination = tmp_path / "nested" / "stream.xlsx"
    ExcelResultExporter(destination).export_report(records(), summary)
    assert consumed == 3 and destination.is_file()


def test_old_file_and_racing_writer_protected(tmp_path: Path) -> None:
    path = tmp_path / "existing.xlsx"
    path.write_bytes(b"existing")
    with pytest.raises(ExportError):
        ExcelResultExporter(path).export_report([], lambda: ProcessingSummary("run"))
    assert path.read_bytes() == b"existing"
    racing = tmp_path / "racing.xlsx"

    def records() -> Iterator[ReportRecord]:
        racing.write_bytes(b"other writer")
        yield review_record()

    with pytest.raises(ExportError):
        ExcelResultExporter(racing).export_report(records(), lambda: ProcessingSummary("run"))
    assert racing.read_bytes() == b"other writer"
    ExcelResultExporter(path, overwrite=True).export_report([], lambda: ProcessingSummary("run"))
    assert path.read_bytes()[:2] == b"PK"


def test_source_generator_exception_propagates_and_spools_are_cleaned(tmp_path: Path) -> None:
    before = set(ALL_TEMP_FILES)
    path = tmp_path / "preserve.xlsx"
    path.write_bytes(b"prior report")
    failure = OSError("upstream read failed")

    def broken() -> Iterator[ReportRecord]:
        yield review_record()
        raise failure

    with pytest.raises(OSError) as captured:
        ExcelResultExporter(path, overwrite=True).export_report(
            broken(), lambda: ProcessingSummary("run")
        )
    assert captured.value is failure and path.read_bytes() == b"prior report"
    assert set(ALL_TEMP_FILES) == before and not list(tmp_path.glob(".anpr-*"))


@pytest.mark.skipif(os.name != "nt", reason="Windows shares open files without delete access")
def test_locked_workbook_survives_replace_and_allows_later_retry(tmp_path: Path) -> None:
    path = tmp_path / "locked.xlsx"
    exporter = ExcelResultExporter(path, overwrite=True)
    exporter.export_report([], lambda: ProcessingSummary("first"))
    prior = path.read_bytes()
    with path.open("rb"):
        with pytest.raises(ExportError) as captured:
            exporter.export_report([review_record()], lambda: ProcessingSummary("second"))
        assert isinstance(captured.value.__cause__, PermissionError)
        assert path.read_bytes() == prior
        assert not list(tmp_path.glob(".anpr-*"))
    exporter.export_report([review_record()], lambda: ProcessingSummary("second"))
    assert path.read_bytes() != prior


@pytest.mark.parametrize("operation", ["write", "replace"])
def test_write_and_permission_errors_preserve_existing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    path = tmp_path / "report.xlsx"
    path.write_bytes(b"prior report")
    before = set(ALL_TEMP_FILES)

    def fail(*args: object) -> None:
        raise PermissionError("blocked")

    if operation == "write":
        monkeypatch.setattr(ExcelWriter, "write_data", fail)
    else:
        monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(ExportError) as captured:
        ExcelResultExporter(path, overwrite=True).export_report(
            [review_record()], lambda: ProcessingSummary("run")
        )
    assert isinstance(captured.value.__cause__, PermissionError)
    assert path.read_bytes() == b"prior report"
    assert set(ALL_TEMP_FILES) == before and not list(tmp_path.glob(".anpr-*"))


def test_row_limit_and_summary_discrepancy_are_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "report.xlsx"
    with pytest.raises(ExportError, match="disagrees"):
        ExcelResultExporter(path).export_report(
            [review_record()], lambda: ProcessingSummary("run", expected_review=0)
        )
    monkeypatch.setattr(excel, "MAX_ROWS", 2)
    with pytest.raises(ExportError, match="row limit"):
        ExcelResultExporter(path).export_report(
            [review_record(), review_record()], lambda: ProcessingSummary("run")
        )
    assert not path.exists() and not list(tmp_path.glob(".anpr-*"))
