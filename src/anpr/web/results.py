"""Read published workbook rows and locate bounded, run-owned presentation artifacts."""

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from tempfile import mkstemp
from typing import Any
from zipfile import ZIP_STORED, ZipFile

import cv2
from openpyxl import load_workbook  # type: ignore[import-untyped]

from anpr.core.paths import source_artifact_stem, source_identifier
from anpr.infrastructure.exporting.excel import RECOGNITION_HEADERS, REVIEW_HEADERS
from anpr.infrastructure.media.opencv import VIDEO_SUFFIXES, OpenCVFrameSource
from anpr.web.session import WebRun


@dataclass(frozen=True, slots=True)
class ResultPage:
    rows: list[dict[str, Any]]
    matching: int
    candidates: int


def _rows(sheet: Any, headers: tuple[str, ...]) -> Iterator[tuple[Any, ...]]:
    rows = iter(sheet.iter_rows(values_only=True))
    if tuple(next(rows, ())) != headers:
        raise ValueError("Unexpected report worksheet schema.")
    yield from rows


def read_result_page(
    workbook_path: Path,
    labels: Mapping[str, str],
    *,
    query: str = "",
    statuses: frozenset[str] = frozenset(),
    offset: int = 0,
    limit: int = 100,
) -> ResultPage:
    """Stream the two serial-ordered sheets, retaining only the selected page in memory."""
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    matching = candidates = 0
    try:
        review_rows = _rows(workbook["Manual Review"], REVIEW_HEADERS)
        review = next(review_rows, None)
        for recognition in _rows(workbook["Recognitions"], RECOGNITION_HEADERS):
            base = dict(zip(RECOGNITION_HEADERS, recognition, strict=True))
            details: dict[str, Any] = {}
            if review is not None and review[0] == recognition[0]:
                details = dict(zip(REVIEW_HEADERS, review, strict=True))
                review = next(review_rows, None)
            row = {
                "Serial": base["Serial number"],
                "Source": labels.get(base["Source ID"], base["Source filename"]),
                "Registration candidate": base["Registration candidate"],
                "Raw OCR text": details.get("Raw OCR text"),
                "Detection confidence": base["Detection confidence"],
                "OCR confidence": base["OCR confidence"],
                "Status": base["Recognition decision"],
                "Review reason": details.get("Review reason"),
                "Frame": base["Frame number"],
                "Time (s)": base["Video timestamp (s)"],
                "Track": base["Track ID"],
            }
            candidates += bool(row["Registration candidate"])
            if statuses and row["Status"] not in statuses:
                continue
            if (
                query.casefold()
                not in " ".join(str(value or "") for value in row.values()).casefold()
            ):
                continue
            if offset <= matching < offset + limit:
                rows.append(row)
            matching += 1
    finally:
        workbook.close()
    return ResultPage(rows, matching, candidates)


def source_labels(run: WebRun) -> dict[str, str]:
    return {source_identifier(path): label for path, label in run.staged.labels.items()}


@dataclass(frozen=True, slots=True)
class SourceArtifacts:
    original: Path
    annotation: Path | None
    crops: Path


def source_artifacts(run: WebRun, source: Path) -> SourceArtifacts:
    if run.result is None or source not in run.staged.discovered.paths:
        raise ValueError("Source is outside the completed run.")
    index = run.staged.discovered.paths.index(source) + 1
    stem = source_artifact_stem(index, source)
    video = source.suffix.lower() in VIDEO_SUFFIXES
    directory = run.result.directory
    annotation = directory / "annotated" / ("videos" if video else "images")
    annotation /= stem + (".mp4" if video else ".png")
    return SourceArtifacts(
        source, annotation if annotation.is_file() else None, directory / "plate_crops" / stem
    )


def annotated_media(run: WebRun) -> tuple[Path, ...]:
    """List published visual artifacts for this run, excluding temporary previews."""
    if run.result is None:
        return ()
    root = run.result.directory.resolve()
    annotated = root / "annotated"
    images = (annotated / "images").glob("*.png")
    videos = (annotated / "videos").glob("*.mp4")
    return tuple(
        path
        for path in sorted((*images, *videos))
        if path.is_file() and path.resolve().is_relative_to(root)
    )


def annotation_archive(run: WebRun, files: tuple[Path, ...], max_bytes: int) -> Path | None:
    """Publish a bounded run-owned ZIP, reused across normal Streamlit reruns."""
    if run.result is None or not files:
        return None
    root = run.result.directory.resolve()
    annotated = root / "annotated"
    destination = root / "annotated-media.zip"
    if destination.is_symlink():
        raise ValueError("Annotation download destination is invalid.")
    if destination.is_file() and destination.stat().st_size <= max_bytes:
        return destination
    if any(not file.resolve().is_relative_to(annotated) for file in files):
        raise ValueError("Annotation is outside the published run.")
    if sum(file.stat().st_size for file in files) > max_bytes:
        raise ValueError("Combined annotations exceed the web download limit.")
    descriptor, name = mkstemp(prefix=".annotations-", suffix=".zip", dir=root)
    os.close(descriptor)
    temporary = Path(name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
            for file in files:
                archive.write(file, file.relative_to(annotated).as_posix())
                if temporary.stat().st_size > max_bytes:
                    raise ValueError("Combined annotations exceed the web download limit.")
        if temporary.stat().st_size > max_bytes:
            raise ValueError("Combined annotations exceed the web download limit.")
        os.replace(temporary, destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def bounded_bytes(path: Path, max_bytes: int) -> bytes:
    """Limit allocations even if a file changes between inspection and reading."""
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError("Artifact exceeds the web download or preview limit.")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Artifact exceeds the web download or preview limit.")
    return data


def browser_video_preview(source: Path, destination: Path, max_bytes: int) -> Path:
    """Encode up to the first 30 seconds as a small browser-playable VP8 WebM."""
    if destination.is_file() and 0 < destination.stat().st_size <= max_bytes:
        return destination
    writer: cv2.VideoWriter | None = None
    try:
        with OpenCVFrameSource().open(source) as frames:
            fps = frames.stats.source_fps
            if fps is None:
                raise ValueError("Video FPS is unavailable for preview.")
            stride = max(1, ceil(fps / 30))
            written = 0
            for frame in frames:
                number = frame.metadata.frame_number or 1
                if (number - 1) / fps >= 30 or written >= 900:
                    break
                if (number - 1) % stride:
                    continue
                image = frame.image
                height, width = image.shape[:2]
                scale = min(1.0, 960 / width, 540 / height)
                size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(destination), cv2.VideoWriter.fourcc(*"VP80"), fps / stride, size
                    )
                    if not writer.isOpened():
                        raise ValueError("The local video encoder cannot create a WebM preview.")
                writer.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
                written += 1
                if destination.exists() and destination.stat().st_size > max_bytes:
                    raise ValueError("Video preview exceeds the configured size limit.")
        if writer is None:
            raise ValueError("Video has no previewable frames.")
        writer.release()
        writer = None
        if not 0 < destination.stat().st_size <= max_bytes:
            raise ValueError("Video preview is empty or exceeds the configured size limit.")
        return destination
    except BaseException:
        if writer is not None:
            writer.release()
        destination.unlink(missing_ok=True)
        raise
