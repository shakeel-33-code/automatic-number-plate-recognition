"""Offline full CLI runs using real media, Excel and JSON with deterministic readers."""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook  # type: ignore[import-untyped]
from openpyxl.writer.excel import ExcelWriter  # type: ignore[import-untyped]
from typer.testing import CliRunner

from anpr.application.exceptions import RecognitionUnavailableError
from anpr.application.image_processing import ImageProcessor
from anpr.application.interfaces import PlateRecognizer
from anpr.application.models import ImageArray
from anpr.bootstrap import ProcessingDependencies, build_registration_service, build_video_processor
from anpr.cli import app
from anpr.core.config import Settings
from anpr.domain.models import BoundingBox, Detection, OCRResult
from anpr.infrastructure.exporting.excel import ExcelResultExporter
from anpr.infrastructure.media.opencv import OpenCVFrames, OpenCVFrameSource


class FakeDetector:
    def detect(self, image: ImageArray) -> Sequence[Detection]:
        return [Detection(BoundingBox(2, 2, 14, 10), 0.9)] if image.any() else []


class FakeRecognizer:
    def recognize(self, image: ImageArray) -> OCRResult:
        return OCRResult("MH12AB1234", 0.99)


def _dependencies(
    settings: Settings, directory: Path, reader: PlateRecognizer
) -> ProcessingDependencies:
    detector = FakeDetector()
    recognition = build_registration_service(settings, reader)
    return ProcessingDependencies(
        OpenCVFrameSource(settings.frame_sampling_interval),
        ImageProcessor(detector, recognition),
        build_video_processor(settings, detector, recognition),
        ExcelResultExporter(directory / settings.excel_filename),
        "cpu",
        "cpu",
        1.0,
        1.0,
    )


def test_cli_mixed_batch_and_output_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    nested = inputs / "nested"
    nested.mkdir()
    image = np.full((24, 32, 3), 128, dtype=np.uint8)
    for filename in (inputs / "car.png", nested / "car.png"):
        assert cv2.imwrite(str(filename), image)
    assert cv2.imwrite(str(inputs / "blank.png"), np.zeros_like(image))
    (inputs / "corrupt.jpg").write_bytes(b"corrupt")
    (inputs / "corrupt.mp4").write_bytes(b"not a video")
    video = inputs / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(image)
    finally:
        writer.release()

    initializations = []

    @contextmanager
    def fake_bootstrap(settings: Settings, run_directory: Path) -> Iterator[ProcessingDependencies]:
        initializations.append(settings)
        yield _dependencies(settings, run_directory, FakeRecognizer())

    monkeypatch.setattr("anpr.run.bootstrap", fake_bootstrap)
    output = tmp_path / "out"
    command = [
        "process",
        "--input",
        str(inputs),
        "--output",
        str(output),
        "--recursive",
        "--annotate",
        "--save-crops",
        "--frame-interval",
        "2",
        "--quiet",
    ]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 3, result.exception
    assert len(initializations) == 1
    run = next(output.iterdir())
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["successful_inputs"] == 4
    assert len(summary["failed_inputs"]) == 2
    assert summary["statistics"]["decoded_frames"] == 4
    assert summary["statistics"]["sampled_frames"] == 2
    assert summary["statistics"]["expected_recognitions"] == 3
    assert summary["statistics"]["expected_review"] == 3
    assert summary["statistics"]["expected_accepted"] == 0
    assert len(summary["recognitions"]) == 3
    assert all(item["registration"] == "MH12AB1234" for item in summary["recognitions"])
    assert all(item["status"] == "review_required" for item in summary["recognitions"])
    assert not list(run.glob(".recognitions.jsonl"))
    assert summary["configuration"]["frame_sampling_interval"] == 2
    assert [
        item["first_recognition_serial"] for item in summary["sources"] if item["statuses"]
    ] == [1, 2, 3]
    assert len(list((run / "annotated/images").glob("*.png"))) == 3
    assert len(list((run / "annotated/videos").glob("*.mp4"))) == 1
    assert len(list((run / "plate_crops").rglob("*.png"))) == 4
    assert not list(run.glob(".source-*"))
    workbook = load_workbook(run / "recognitions.xlsx", read_only=True)
    try:
        recognition = list(workbook["Recognitions"].values)
        review = list(workbook["Manual Review"].values)
        assert len(recognition) == len(review) == 4
        for record, row in zip(summary["recognitions"], recognition[1:], strict=True):
            assert record["serial_number"] == row[0]
            assert record["registration"] == row[1]
            assert record["status"] == row[2]
            assert record["detection_confidence"] == row[3]
            assert record["ocr_confidence"] == row[4]
            assert record["metadata"]["source_filename"] == row[5]
            assert record["source_id"] == row[-1]
        assert recognition[0][-1] == review[0][-1] == "Source ID"
        id_by_source = {
            item["source_id"]
            for item in summary["sources"]
            if Path(item["source"]).name == "car.png"
        }
        assert len(id_by_source) == 2
        assert {row[-1] for row in recognition[1:] if row[5] == "car.png"} == id_by_source
        assert {row[-1] for row in review[1:] if row[1] == "car.png"} == id_by_source
    finally:
        workbook.close()
    second = CliRunner().invoke(
        app, ["process", "--input", str(inputs / "blank.png"), "--output", str(output), "--quiet"]
    )
    assert second.exit_code == 0
    assert len(list(output.iterdir())) == 2
    assert len(initializations) == 2
    blank_run = Path(second.output.strip().splitlines()[-1])
    blank_summary = json.loads((blank_run / "summary.json").read_text(encoding="utf-8"))
    assert blank_summary["recognitions"] == []


@pytest.mark.parametrize(
    ("reported", "decode_end"),
    [(6, "ended_before_reported_count"), (2, "decoded_beyond_reported_count")],
)
def test_video_count_discrepancy_is_an_advisory_in_all_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: int, decode_end: str
) -> None:
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter.fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(np.full((24, 32, 3), 128, dtype=np.uint8))
    finally:
        writer.release()
    media_open = OpenCVFrameSource.open

    @contextmanager
    def with_advisory(self: OpenCVFrameSource, path: Path) -> Iterator[OpenCVFrames]:
        with media_open(self, path) as video:
            video.stats.reported_frames = reported
            yield video

    @contextmanager
    def fake_bootstrap(settings: Settings, directory: Path) -> Iterator[ProcessingDependencies]:
        yield _dependencies(settings, directory, FakeRecognizer())

    monkeypatch.setattr(OpenCVFrameSource, "open", with_advisory)
    monkeypatch.setattr("anpr.run.bootstrap", fake_bootstrap)
    result = CliRunner().invoke(app, ["process", "--input", str(clip), "--quiet"])
    assert result.exit_code == 0, result.exception
    warning_text = " ".join(result.stderr.split())
    assert "Warning:" in warning_text and f"container reported {reported}" in warning_text
    assert len(result.stdout.splitlines()) == 1
    run = next((tmp_path / "output").iterdir())
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed" and not summary["failed_inputs"]
    [source] = summary["sources"]
    [warning] = summary["video_completion_warnings"]
    assert source["decode_end"] == warning["decode_end"] == decode_end
    assert source["reported_frames"] == warning["reported_frames"] == reported
    assert source["decoded_frames"] == warning["decoded_frames"] == 4
    workbook = load_workbook(run / "recognitions.xlsx", read_only=True)
    try:
        metrics = {row[0]: row[1:] for row in workbook["Processing Summary"].values}
        assert metrics["Video completion warnings"][0] == 1
        assert metrics["Video frame-count warning 1"] == (decode_end, warning["message"])
    finally:
        workbook.close()


def test_consolidated_visit_exports_the_later_stronger_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "fragmented.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter.fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    try:
        for pixel in (128, *([0] * 9), *([128] * 6)):
            writer.write(np.full((24, 32, 3), pixel, dtype=np.uint8))
    finally:
        writer.release()

    class FragmentReader:
        def __init__(self) -> None:
            self.confidences = iter([0.70, *([0.99] * 6)])

        def recognize(self, image: ImageArray) -> OCRResult:
            return OCRResult("MH12AB1234", next(self.confidences))

    @contextmanager
    def fake_bootstrap(settings: Settings, directory: Path) -> Iterator[ProcessingDependencies]:
        yield _dependencies(settings, directory, FragmentReader())

    monkeypatch.setattr("anpr.run.bootstrap", fake_bootstrap)
    result = CliRunner().invoke(app, ["process", "--input", str(clip), "--quiet"])
    assert result.exit_code == 0, result.exception
    run = next((tmp_path / "output").iterdir())
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["statistics"]["unique_tracks"] == 2
    assert summary["statistics"]["duplicate_tracks_suppressed"] == 1
    assert summary["statistics"]["observations_consolidated"] == 5
    workbook = load_workbook(run / "recognitions.xlsx", read_only=True)
    try:
        [row] = list(workbook["Recognitions"].values)[1:]
        assert row[4] == pytest.approx(0.99)
        assert row[7] == 11 and row[9] == 1
        assert row[10] == pytest.approx(0) and row[11] == pytest.approx(1.5)
        assert row[12:14] == (7, 7)
    finally:
        workbook.close()


def test_interrupt_creates_run_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "image.jpg"
    source.touch()

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("anpr.run.bootstrap", interrupted)
    result = CliRunner().invoke(app, ["process", "--input", str(source), "--quiet"])
    assert result.exit_code == 130
    run = next((tmp_path / "output").iterdir())
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "interrupted"
    assert summary["recognitions"] == []
    assert summary["selected_inputs"] == 1
    assert summary["attempted_inputs"] == 0
    assert summary["skipped_inputs"] == [str(source.resolve())]
    assert not (run / "recognitions.xlsx").exists()


def test_output_permission_error_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "image.jpg"
    source.touch()
    output = tmp_path / "inaccessible"
    mkdir = Path.mkdir

    def deny_output(
        path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if path == output:
            raise PermissionError("Permission denied by the test fixture")
        mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", deny_output)
    result = CliRunner().invoke(app, ["process", "--input", str(source), "--output", str(output)])
    assert result.exit_code == 1
    assert "Unable to create or write the run directory" in result.output
    assert not output.exists()


@pytest.mark.parametrize(
    ("failure", "exit_code", "status", "skipped_count"),
    [
        (RecognitionUnavailableError("OCR connection lost"), 3, "partial_failure", 1),
        (KeyboardInterrupt(), 130, "interrupted", 2),
    ],
)
def test_run_finalizes_completed_work_when_processing_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
    exit_code: int,
    status: str,
    skipped_count: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    image = np.full((24, 32, 3), 128, dtype=np.uint8)
    for name in ("first.png", "second.png", "third.png"):
        assert cv2.imwrite(str(inputs / name), image)
    calls = []

    class InterruptedRecognizer:
        def recognize(self, image: ImageArray) -> OCRResult:
            calls.append(image.shape)
            if len(calls) > 1:
                raise failure
            return OCRResult("MH12AB1234", 0.99)

    @contextmanager
    def fake_bootstrap(settings: Settings, run_directory: Path) -> Iterator[ProcessingDependencies]:
        yield _dependencies(settings, run_directory, InterruptedRecognizer())

    monkeypatch.setattr("anpr.run.bootstrap", fake_bootstrap)
    result = CliRunner().invoke(app, ["process", "--input", str(inputs), "--quiet"])
    assert result.exit_code == exit_code, result.exception
    run = next((tmp_path / "output").iterdir())
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == status
    assert summary["selected_inputs"] == 3
    assert summary["attempted_inputs"] == 2
    assert summary["successful_inputs"] == 1
    assert len(summary["skipped_inputs"]) == skipped_count
    assert len(calls) == 2
    assert not list(run.glob(".source-*"))
    workbook = load_workbook(run / "recognitions.xlsx", read_only=True)
    try:
        assert len(list(workbook["Manual Review"].values)) == 2
    finally:
        workbook.close()


def test_failed_workbook_publication_has_no_worksheet_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "image.png"
    assert cv2.imwrite(str(source), np.full((24, 32, 3), 128, dtype=np.uint8))

    @contextmanager
    def fake_bootstrap(settings: Settings, directory: Path) -> Iterator[ProcessingDependencies]:
        yield _dependencies(settings, directory, FakeRecognizer())

    def fail_serialization(*args: object) -> None:
        raise OSError("Injected workbook write failure")

    monkeypatch.setattr("anpr.run.bootstrap", fake_bootstrap)
    monkeypatch.setattr(ExcelWriter, "write_data", fail_serialization)
    result = CliRunner().invoke(app, ["process", "--input", str(source), "--quiet"])
    assert result.exit_code == 1
    run = next((tmp_path / "output").iterdir())
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["successful_inputs"] == 1
    assert summary["artifacts"]["workbook"] is None
    assert summary["sources"][0]["first_recognition_serial"] is None
    assert summary["sources"][0]["last_recognition_serial"] is None
