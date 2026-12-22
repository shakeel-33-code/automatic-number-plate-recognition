"""Local Streamlit workspace for running and reviewing the existing ANPR application."""

import io
from collections.abc import Callable
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Any

import streamlit as st
from PIL import Image
from pydantic import ValidationError

from anpr.application.batch import SourceProgress
from anpr.application.registration_decision import DecisionStatus
from anpr.core.config import Settings
from anpr.domain.exceptions import ANPRError
from anpr.infrastructure.media.opencv import VIDEO_SUFFIXES
from anpr.web.results import (
    ResultPage,
    annotated_media,
    annotation_archive,
    bounded_bytes,
    browser_video_preview,
    read_result_page,
    source_artifacts,
    source_labels,
)
from anpr.web.session import SessionWorkspace, WebRun, process_uploads
from anpr.web.uploads import MIB, UPLOAD_SUFFIXES, Upload, UploadError, WebLimits

_STATUSES = {status.value: status.value.replace("_", " ").title() for status in DecisionStatus}
_ERROR_GUIDANCE = {
    "ModelInitializationError": "Check the local model files, device and OCR environment.",
    "RecognitionUnavailableError": "The OCR worker stopped. Check its environment and retry.",
    "RecognitionError": "OCR processing failed. Check the configured OCR environment.",
    "MediaProcessingError": "Media processing failed. Check its encoding or use another file.",
    "InvalidInputError": "Check the media format, content and configured limits.",
    "ExportError": "The report could not be saved. Check available disk space and permissions.",
}


def _request_run() -> None:
    if not st.session_state.get("running"):
        st.session_state["pending"] = True


def _reset() -> None:
    workspace = st.session_state.get("workspace")
    if isinstance(workspace, SessionWorkspace):
        try:
            workspace.close()
        except OSError:
            st.session_state["run_error"] = (
                "Session files are in use. Finish any downloads and retry reset."
            )
            return
    generation = int(st.session_state.get("generation", 0)) + 1
    st.session_state.clear()
    st.session_state["generation"] = generation


def _progress() -> Callable[[SourceProgress], None]:
    bar = st.progress(0, text="Preparing models and inputs")
    detail = st.empty()
    timer = st.empty()
    started = perf_counter()
    last_update = started
    completed = 0

    def update(event: SourceProgress) -> None:
        nonlocal completed, last_update
        now = perf_counter()
        if event.stage == "frame" and now - last_update < 0.2:
            return
        last_update = now
        if event.stage in {"completed", "failed"}:
            completed += 1
        fraction = completed / max(1, event.total)
        if event.stage == "frame" and event.reported:
            fraction += min(event.decoded / event.reported, 0.99) / max(1, event.total)
        bar.progress(min(1.0, fraction), text=f"{completed} of {event.total} media files finished")
        if event.stage == "frame":
            detail.text(
                f"{event.source} · {event.decoded:,} decoded frames · "
                f"{event.detections:,} detections"
            )
        else:
            detail.text(f"{event.stage.replace('_', ' ').capitalize()} · {event.source}")
        timer.caption(f"Elapsed {now - started:.1f} s")

    return update


def _run(
    uploads: list[Upload], limits: WebLimits, interval: int, annotate: bool, save_crops: bool
) -> None:
    st.session_state["pending"] = False
    st.session_state["running"] = True
    st.session_state.pop("result", None)
    st.session_state.pop("run_error", None)
    st.session_state.pop("video_previews", None)
    st.session_state.pop("results_page", None)
    try:
        workspace = st.session_state.get("workspace")
        if workspace is None:
            workspace = SessionWorkspace()
            st.session_state["workspace"] = workspace
        st.session_state["result"] = process_uploads(
            workspace,
            uploads,
            limits,
            _progress(),
            frame_interval=interval,
            annotate=annotate,
            save_crops=save_crops,
        )
    except UploadError as exc:
        st.session_state["run_error"] = str(exc)
    except ValidationError:
        st.session_state["run_error"] = "Configuration is invalid. Run anpr doctor in the terminal."
    except KeyboardInterrupt:
        st.session_state["run_error"] = "Processing was interrupted. You can start another run."
    except Exception:
        st.session_state["run_error"] = (
            "Processing could not finish. Check local model files, disk space and permissions."
        )
    finally:
        st.session_state["running"] = False
    st.rerun()


def _workbook(run: WebRun) -> Path | None:
    if run.result is None:
        return None
    location = run.result.summary["artifacts"]["workbook"]
    if location:
        path = Path(location)
        if path.is_file() and path.resolve().is_relative_to(run.result.directory.resolve()):
            return path
    return None


def _download(
    label: str, path: Path, mime: str, limits: WebLimits, *, primary: bool = False
) -> None:
    maximum = limits.download_mib * MIB
    if not path.is_file():
        st.caption("This artifact is no longer available.")
    elif path.stat().st_size > maximum:
        st.warning(f"{path.name} exceeds the {limits.download_mib} MiB web download limit.")
        st.caption("Use the CLI for larger reports and media.")
    else:
        st.download_button(
            label,
            data=lambda: io.BytesIO(bounded_bytes(path, maximum)),
            file_name=path.name,
            mime=mime,
            on_click="ignore",
            type="primary" if primary else "secondary",
            key=f"download-{path}",
            width="stretch",
        )


def _image_preview(
    path: Path, caption: str, limits: WebLimits, *, size: tuple[int, int] = (960, 600)
) -> None:
    try:
        with Image.open(path) as image:
            if image.width * image.height > limits.image_pixels:
                raise ValueError("Image exceeds the preview pixel limit.")
            image.thumbnail(size)
            with io.BytesIO() as buffer:
                image.convert("RGB").save(buffer, format="JPEG", quality=85)
                st.image(buffer.getvalue(), caption=caption, width="stretch")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.caption("Image preview is unavailable.")


def _video_preview(path: Path, limits: WebLimits, *, label: str) -> None:
    previews = st.session_state.setdefault("video_previews", set())
    if st.button(f"Load {label.lower()} preview", key=f"preview-{path}"):
        previews.add(str(path))
    if str(path) not in previews:
        return
    try:
        preview = browser_video_preview(
            path, path.with_suffix(".preview.webm"), limits.preview_mib * MIB
        )
        st.video(bounded_bytes(preview, limits.preview_mib * MIB), format="video/webm")
        st.caption("Browser preview of the first 30 seconds, without audio.")
    except (ANPRError, OSError, ValueError):
        st.warning(
            "Video preview is unavailable. Download the complete annotated recording if available."
        )


def _media(run: WebRun, limits: WebLimits) -> None:
    paths = run.staged.discovered.paths
    if not paths or run.result is None:
        return
    selected = st.selectbox(
        "Source",
        paths,
        format_func=lambda path: run.staged.labels[path],
        key=run.result.directory.name,
    )
    if selected is None:
        return
    artifacts = source_artifacts(run, selected)
    if selected.suffix.lower() in VIDEO_SUFFIXES:
        left, right = st.columns(2)
        with left:
            _video_preview(artifacts.original, limits, label="Original")
        with right:
            if artifacts.annotation:
                _video_preview(artifacts.annotation, limits, label="Annotated")
            else:
                st.caption("Annotated recording is unavailable for this source.")
    else:
        left, right = st.columns(2)
        with left:
            _image_preview(artifacts.original, "Original image", limits)
        with right:
            if artifacts.annotation:
                _image_preview(artifacts.annotation, "Annotated image", limits)
            else:
                st.caption("Annotated image is unavailable for this source.")
    if artifacts.annotation:
        _download(
            "Download annotated media",
            artifacts.annotation,
            "video/mp4" if selected.suffix.lower() in VIDEO_SUFFIXES else "image/png",
            limits,
        )
    if artifacts.crops.is_dir():
        st.caption("Detected plate crops (first six saved observations)")
        # The backend writes named crop files incrementally. Preview only a bounded sample.
        from itertools import islice

        crops = tuple(islice(artifacts.crops.glob("*.png"), 6))
        for column, crop in zip(st.columns(3) * 2, crops, strict=False):
            with column:
                _image_preview(crop, crop.stem, limits)


def _failure_rows(run: WebRun) -> list[dict[str, str]]:
    if run.result is None:
        return [
            {"Source": item.source, "Issue": item.message}
            for item in run.staged.discovered.failures
        ]
    rows = []
    for item in run.result.summary["failed_inputs"]:
        source = run.staged.labels.get(Path(item["source"]), item["source"])
        rows.append(
            {
                "Source": str(source),
                "Issue": _ERROR_GUIDANCE.get(
                    item["error_type"], "Processing failed for this source."
                ),
            }
        )
    return rows


def _downloads(
    run: WebRun, workbook: Path | None, annotations: tuple[Path, ...], limits: WebLimits
) -> None:
    if run.result is None:
        return
    first, second, third = st.columns((2, 1, 2))
    with first:
        if workbook:
            _download(
                "Download Excel Report",
                workbook,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                limits,
                primary=True,
            )
            st.caption("Recognitions, Manual Review and Processing Summary.")
        else:
            st.info("No workbook was published for this run.")
    with second:
        _download(
            "Download JSON summary",
            run.result.directory / "summary.json",
            "application/json",
            limits,
        )
        st.caption("Recognition records and processing details.")
    with third:
        try:
            archive = annotation_archive(run, annotations, limits.download_mib * MIB)
        except (OSError, ValueError):
            st.warning("Combined annotations are unavailable. Download individual media below.")
        else:
            if archive:
                _download("Download all annotations (ZIP)", archive, "application/zip", limits)
                st.caption(f"{len(annotations):,} annotated images and recordings.")
            else:
                st.caption("No annotations were generated for this run.")


def _annotation_gallery(run: WebRun, images: tuple[Path, ...], limits: WebLimits) -> None:
    if run.result is None:
        return
    page_size = 8
    page = (
        st.number_input(
            "Annotation page",
            min_value=1,
            max_value=ceil(len(images) / page_size),
            step=1,
            key=f"gallery-{run.result.directory.name}",
        )
        if len(images) > page_size
        else 1
    )
    start = (int(page) - 1) * page_size
    visible = images[start : start + page_size]
    st.caption(f"Showing {start + 1}–{start + len(visible)} of {len(images)} annotated images.")
    columns = st.columns(4)
    for index, image in enumerate(visible):
        with columns[index % len(columns)]:
            _image_preview(image, image.name, limits, size=(480, 320))


def _recognition_records(run: WebRun, workbook: Path | None) -> ResultPage | None:
    if workbook is None:
        st.info("No recognition records were published.")
        return None
    controls = st.columns((2, 2, 1))
    with controls[0]:
        query = st.text_input("Search source, candidate or OCR text")
    with controls[1]:
        selected = st.multiselect(
            "Recognition status", list(_STATUSES), format_func=_STATUSES.__getitem__
        )
    with controls[2]:
        page_number = st.number_input("Page", min_value=1, value=1, step=1, key="results_page")
    try:
        page = read_result_page(
            workbook,
            source_labels(run),
            query=query,
            statuses=frozenset(selected),
            offset=(int(page_number) - 1) * 100,
        )
    except (OSError, ValueError, KeyError):
        st.error("The workbook could not be read for the results preview.")
        return None
    st.caption(
        "Registration candidates require operator review. Confidence measures model evidence."
    )
    if page.rows:
        displayed = [
            {
                **row,
                "Status": _STATUSES.get(row["Status"], row["Status"]),
                "Review reason": (
                    row["Review reason"].replace("_", " ").replace("\n", " · ")
                    if row["Review reason"]
                    else None
                ),
            }
            for row in page.rows
        ]
        st.dataframe(
            displayed,
            hide_index=True,
            width="stretch",
            column_config={
                "Detection confidence": st.column_config.NumberColumn(format="percent"),
                "OCR confidence": st.column_config.NumberColumn(format="percent"),
                "Time (s)": st.column_config.NumberColumn(format="%.2f"),
                "Status": st.column_config.TextColumn("Recognition status"),
            },
        )
        st.caption(f"{page.matching:,} matching records · up to 100 per page.")
    else:
        st.info(
            "No recognition records match this view."
            if page.candidates or query or selected or page_number > 1
            else "No plates were detected."
        )
    return page


def _results(run: WebRun, limits: WebLimits) -> None:
    st.header("Results")
    failures = _failure_rows(run)
    if run.result is None:
        st.warning("No valid media was selected. Check the input issues and upload again.")
        if failures:
            st.dataframe(failures, hide_index=True, width="stretch")
        return
    summary = run.result.summary
    statistics: dict[str, Any] = summary["statistics"] or {}
    workbook = _workbook(run)
    annotations = annotated_media(run)
    _downloads(run, workbook, annotations, limits)
    metrics = st.container()
    completion = st.container()
    images = tuple(path for path in annotations if path.suffix == ".png")
    if len(images) > 1:
        gallery, source, records = st.tabs(
            ["Annotated images", "Inspect source media", "Recognition records"]
        )
        with gallery:
            _annotation_gallery(run, images, limits)
    else:
        source, records = st.tabs(["Inspect source media", "Recognition records"])
    with source:
        _media(run, limits)
    with records:
        page = _recognition_records(run, workbook)
    cards = (
        (
            "Total media inputs",
            len(run.staged.discovered.paths) + len(run.staged.discovered.failures),
        ),
        ("Successful inputs", summary["successful_inputs"]),
        ("Plate detections", statistics.get("detections", "—")),
        ("Candidates", page.candidates if page is not None else "—"),
        ("Manual review", statistics.get("expected_review", "—")),
        ("Failed inputs", len(failures)),
        ("Processing time", f"{summary['elapsed_seconds']:.1f} s"),
    )
    with metrics:
        for column, (label, value) in zip(st.columns(len(cards)), cards, strict=True):
            column.metric(label, value, border=True)
        initialization = summary.get("initialization") or {}
        if initialization:
            st.caption(
                f"Detection device: {initialization['detector_device']} · "
                f"OCR: {initialization['ocr_provider']} ({initialization['ocr_device']})"
            )
    if run.result.status == "completed":
        if statistics.get("detections") == 0:
            completion.warning(
                "Processing completed with no plate detections. "
                "The report contains processing details and no recognition rows."
            )
        elif page is not None and page.candidates == 0:
            completion.warning("Plates were detected, but OCR produced no registration candidates.")
        else:
            completion.success("Processing complete. Your report is ready for review.")
    elif run.result.status == "partial_failure":
        completion.warning(
            "Partial completion. Successful sources are included in the available report."
        )
    else:
        error = summary.get("error") or {}
        completion.error(
            _ERROR_GUIDANCE.get(
                str(error.get("type")), "Processing ended early. Review the input issues and retry."
            )
        )
    if failures:
        with completion.expander(f"Input issues ({len(failures)})", expanded=True):
            st.dataframe(failures, hide_index=True, width="stretch")
    if summary.get("skipped_inputs"):
        completion.warning(
            f"{len(summary['skipped_inputs'])} media files were skipped after processing stopped."
        )
    for warning in summary.get("video_completion_warnings", []):
        completion.warning(
            f"{warning['source_filename']} · decoded {warning['decoded_frames']} of "
            f"{warning['reported_frames']} advisory frames."
        )


def _upload_controls(settings: Settings, limits: WebLimits, pending: bool, running: bool) -> None:
    generation = st.session_state.get("generation", 0)
    st.header("Upload")
    uploaded = st.file_uploader(
        "Vehicle images, videos or ZIP archives of images",
        type=sorted(suffix.removeprefix(".") for suffix in UPLOAD_SUFFIXES),
        accept_multiple_files=True,
        max_upload_size=limits.upload_mib,
        key=f"uploads-{generation}",
        disabled=pending or running,
        help=f"Up to {limits.upload_mib} MiB per file and {limits.batch_mib} MiB per batch.",
    )
    uploads: list[Upload] = list(uploaded or [])
    size = sum(item.size for item in uploads)
    too_large = size > limits.batch_mib * MIB or len(uploads) > limits.max_files
    if uploads:
        st.caption(f"{len(uploads):,} selected · {size / MIB:.2f} MiB")
        if len(uploads) > 5:
            with st.expander("Selected files"):
                st.dataframe(
                    [
                        {"Filename": item.name, "Size (MiB)": round(item.size / MIB, 3)}
                        for item in uploads[: limits.max_files]
                    ],
                    hide_index=True,
                    width="stretch",
                )
    if too_large:
        st.error("The selected files exceed the batch limit. Remove files before processing.")
    with st.expander("Advanced settings"):
        annotate = st.checkbox(
            "Generate annotated images and videos", value=True, disabled=pending or running
        )
        save_crops = st.checkbox(
            "Save detected plate crops", value=False, disabled=pending or running
        )
        interval = st.number_input(
            "Video frame interval",
            min_value=1,
            value=settings.frame_sampling_interval,
            step=1,
            disabled=pending or running,
            help="Process every Nth frame. 1 processes every frame.",
        )
        st.caption(
            f"Detector · {settings.inference_device} · "
            f"OCR · {settings.ocr_provider} ({settings.ocr_device})"
        )
    st.header("Processing")
    st.button(
        "Process Vehicles",
        type="primary",
        width="stretch",
        disabled=not uploads or too_large or pending or running,
        on_click=_request_run,
    )
    if pending and not running:
        if uploads and not too_large:
            _run(uploads, limits, int(interval), annotate, save_crops)
        else:
            st.session_state["pending"] = False


def main() -> None:
    st.set_page_config(page_title="ANPR | Vehicle recognition", layout="wide")
    st.html(
        '<style>[data-testid="stMainBlockContainer"]'
        "{padding-top: 4rem; padding-bottom: 3rem;}</style>"
    )
    pending = bool(st.session_state.get("pending"))
    running = bool(st.session_state.get("running"))
    title, action = st.columns((4, 1), vertical_alignment="center")
    title.title("ANPR · Vehicle recognition")
    action.button("Reset session", on_click=_reset, disabled=pending or running, width="stretch")
    st.caption(
        "Process vehicle images and recordings, review registration candidates, and export results."
    )
    try:
        settings = Settings()
        limits = WebLimits()
    except ValidationError:
        st.error("Application configuration is invalid. Run anpr doctor in the terminal.")
        return

    if error := st.session_state.get("run_error"):
        st.error(error)

    result = st.session_state.get("result")
    if result is not None and not pending and not running:
        _results(result, limits)
        with st.expander("Upload or process another batch"):
            _upload_controls(settings, limits, pending, running)
    else:
        _upload_controls(settings, limits, pending, running)
        if not pending and not running:
            st.info("Select media and process vehicles to view candidates and download the report.")


if __name__ == "__main__":
    main()
