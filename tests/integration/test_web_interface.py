"""Exercise the Streamlit workflow with actual media and workbook publication."""

import io
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook  # type: ignore[import-untyped]
from PIL import Image
from streamlit.testing.v1 import AppTest

from anpr.application.exceptions import ModelInitializationError
from anpr.application.image_processing import ImageProcessor
from anpr.application.models import ImageArray
from anpr.bootstrap import ProcessingDependencies, build_registration_service, build_video_processor
from anpr.core.config import Settings
from anpr.domain.models import BoundingBox, Detection, OCRResult
from anpr.infrastructure.exporting.excel import ExcelResultExporter
from anpr.infrastructure.media.opencv import OpenCVFrameSource
from anpr.web import session
from anpr.web.results import (
    annotated_media,
    annotation_archive,
    bounded_bytes,
    browser_video_preview,
    read_result_page,
    source_artifacts,
    source_labels,
)
from anpr.web.session import SessionWorkspace, WebRun
from anpr.web.uploads import UploadError, WebLimits

APP = Path(__file__).resolve().parents[2] / "src/anpr/web/app.py"


class Detector:
    def detect(self, image: ImageArray) -> tuple[Detection, ...]:
        return (Detection(BoundingBox(2, 2, 20, 15), 0.9),) if image.any() else ()


class Reader:
    def recognize(self, image: ImageArray) -> OCRResult:
        return OCRResult("MH12 AB 1234", 0.99)


def _png(value: int) -> bytes:
    with io.BytesIO() as stream:
        Image.new("RGB", (32, 24), color=(value,) * 3).save(stream, format="PNG")
        return stream.getvalue()


def test_streamlit_process_filter_download_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANPR_REGISTRATION_AUTOMATIC_ACCEPTANCE", "true")
    initialized: list[Settings] = []

    @contextmanager
    def bootstrap(settings: Settings, directory: Path) -> Iterator[ProcessingDependencies]:
        initialized.append(settings)
        detector = Detector()
        recognition = build_registration_service(settings, Reader())
        yield ProcessingDependencies(
            OpenCVFrameSource(settings.frame_sampling_interval),
            ImageProcessor(detector, recognition),
            build_video_processor(settings, detector, recognition),
            ExcelResultExporter(directory / settings.excel_filename),
            "cpu",
            "cpu",
            1.0,
            1.0,
        )

    monkeypatch.setattr("anpr.run.bootstrap", bootstrap)
    app = AppTest.from_string("from anpr.web.app import main\nmain()", default_timeout=30).run()
    assert not app.exception and app.button[1].disabled
    app.file_uploader[0].set_value(
        [
            ("car.png", _png(128), "image/png"),
            ("blank.png", _png(0), "image/png"),
            ("bad.png", b"corrupt", "image/png"),
        ]
    ).run()
    assert not app.button[1].disabled
    app.checkbox[1].check().run()
    app.button[1].click().run()
    assert not app.exception
    assert len(initialized) == 1 and not initialized[0].registration_automatic_acceptance
    run: WebRun = app.session_state["result"]
    assert run.result is not None
    assert run.result.status == "partial_failure"
    assert run.result.summary["successful_inputs"] == 2
    assert run.result.summary["statistics"]["expected_review"] == 1
    workbook_path = run.result.directory / "recognitions.xlsx"
    assert bounded_bytes(workbook_path, 1024**2) == workbook_path.read_bytes()
    workbook = load_workbook(workbook_path, read_only=True)
    try:
        assert workbook.sheetnames == ["Recognitions", "Manual Review", "Processing Summary"]
        assert len(list(workbook["Recognitions"].values)) == 2
    finally:
        workbook.close()
    page = read_result_page(workbook_path, source_labels(run), query="mh12")
    assert page.candidates == page.matching == 1
    assert page.rows[0]["Raw OCR text"] == "MH12 AB 1234"
    assert page.rows[0]["Status"] == "review_required"
    assert (
        read_result_page(
            workbook_path, source_labels(run), statuses=frozenset({"accepted"})
        ).matching
        == 0
    )
    assert read_result_page(workbook_path, source_labels(run), offset=1).rows == []
    media = source_artifacts(run, run.staged.discovered.paths[0])
    assert media.annotation is not None and list(media.crops.glob("*.png"))
    annotations = annotated_media(run)
    assert len(annotations) == 2
    archive = annotation_archive(run, annotations, 1024**2)
    assert archive is not None
    with ZipFile(archive) as zipped:
        assert len(zipped.namelist()) == len(annotations)
        for path in annotations:
            assert zipped.read(f"images/{path.name}") == path.read_bytes()
    assert annotation_archive(run, annotations, 1024**2) == archive
    with pytest.raises(ValueError, match="download limit"):
        annotation_archive(run, annotations, 1)
    assert archive.is_file() and not list(run.result.directory.glob(".annotations-*"))
    assert app.tabs[0].label == "Annotated images"
    assert [item.proto.label for item in app.get("download_button")][:3] == [
        "Download Excel Report",
        "Download JSON summary",
        "Download all annotations (ZIP)",
    ]
    app.text_input[0].set_value("no match").run()
    assert not app.exception and len(initialized) == 1
    assert "Download Excel Report" in [item.proto.label for item in app.get("download_button")]
    app.button[0].click().run()
    assert not app.exception and not workbook_path.exists()
    assert app.button[1].disabled


def test_all_invalid_uploads_and_session_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    first = AppTest.from_file(str(APP), default_timeout=30).run()
    second = AppTest.from_file(str(APP), default_timeout=30).run()
    first.file_uploader[0].upload("bad.png", b"bad", "image/png").run()
    first.button[1].click().run()
    assert not first.exception and first.session_state["result"].result is None
    assert "result" not in second.session_state
    first.button[0].click().run()
    assert first.button[1].disabled


def test_model_failure_is_actionable_without_private_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    @contextmanager
    def fail(settings: Settings, directory: Path) -> Iterator[ProcessingDependencies]:
        raise ModelInitializationError("Private path to a missing model")
        yield  # pragma: no cover

    monkeypatch.setattr("anpr.run.bootstrap", fail)
    app = AppTest.from_string("from anpr.web.app import main\nmain()", default_timeout=30).run()
    app.file_uploader[0].upload("car.png", _png(128), "image/png").run()
    app.button[1].click().run()
    assert not app.exception
    assert app.session_state["result"].result.status == "failed"
    assert any("Check the local model files" in error.value for error in app.error)
    assert all("Private path" not in error.value for error in app.error)
    assert not app.button[1].disabled
    app.button[0].click().run()


def test_browser_preview_and_download_bound(tmp_path: Path) -> None:
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(np.full((24, 32, 3), 128, dtype=np.uint8))
    finally:
        writer.release()
    preview = browser_video_preview(video, tmp_path / "preview.webm", 1024**2)
    assert preview.is_file()
    with OpenCVFrameSource().open(preview) as frames:
        assert len(list(frames)) == 4
    assert bounded_bytes(preview, 1024**2) == preview.read_bytes()
    with pytest.raises(ValueError, match="limit"):
        bounded_bytes(preview, 1)


def test_expired_abandoned_workspace_is_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expired = tmp_path / "session-12345-abcdefgh"
    expired.mkdir()
    (expired / "private.txt").write_text("fixture", encoding="utf-8")
    os.utime(expired, (1, 1))
    monkeypatch.setattr("anpr.web.session.psutil.pid_exists", lambda _: False)
    workspace = SessionWorkspace(tmp_path)
    try:
        assert not expired.exists()
    finally:
        workspace.close()


def test_busy_worker_lock_and_owned_storage(tmp_path: Path) -> None:
    one = SessionWorkspace(tmp_path)
    two = SessionWorkspace(tmp_path)
    first = one.new_run()
    second = two.new_run()
    try:
        assert first != second
        assert session._RUN_LOCK.acquire(blocking=False)
        try:
            with pytest.raises(UploadError, match="Another processing run"):
                session.process_uploads(
                    two,
                    [],
                    WebLimits(),
                    lambda _: None,
                    frame_interval=1,
                    annotate=False,
                    save_crops=False,
                )
        finally:
            session._RUN_LOCK.release()
        one.close()
        assert not first.exists() and second.exists()
    finally:
        one.close()
        two.close()
