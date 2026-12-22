"""Read-only media diagnostics, controlled video fixtures, and contact sheets."""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from anpr.application.models import ImageArray, validate_bgr_image
from anpr.domain.models import BoundingBox, Detection
from scripts.evaluation_metrics import ImageLabel
from scripts.verify_detection import _write_png, read_image

MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 40_000_000
VIDEO_SELECTION = {
    "highway.mp4": (1, 75, 150, 225, 300),
    "mumbai.mp4": (1, 114, 228, 342, 456),
    "repeat_test.mp4": (25, 75, 125, 175),
}
REPEAT_ORIGINS = {25: "PB11.jpg", 75: "ML31.jpg", 125: "OD22.jpg", 175: "PB11.jpg"}


@dataclass(frozen=True, slots=True, eq=False)
class FrameSample:
    source_filename: str
    frame_number: int
    image: ImageArray
    saved_path: Path

    @property
    def key(self) -> str:
        return f"{self.source_filename}__frame_{self.frame_number:06d}"


def read_labeled_image(
    dataset: Path, label: ImageLabel, *, verify_hash: bool = False
) -> ImageArray:
    path = dataset / "images" / label.filename
    if verify_hash and hashlib.sha256(path.read_bytes()).hexdigest() != label.sha256:
        raise ValueError(f"Image hash differs from annotation manifest: {label.filename}")
    image = read_image(path, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS)
    if image.shape[:2] != (label.height, label.width):
        raise ValueError(f"Image dimensions differ from annotation manifest: {label.filename}")
    return image


def extract_video_samples(
    dataset: Path, output: Path
) -> tuple[list[FrameSample], list[dict[str, object]]]:
    """Decode every source frame and save selected BGR frames losslessly for comparison."""
    samples: list[FrameSample] = []
    summaries: list[dict[str, object]] = []
    for filename, selected in VIDEO_SELECTION.items():
        source = dataset / "videos" / filename
        capture = cv2.VideoCapture(str(source))
        directory = output / "video_frames" / source.stem
        directory.mkdir(parents=True, exist_ok=True)
        count = 0
        shapes: set[tuple[int, ...]] = set()
        dtypes: set[str] = set()
        exact_roundtrips = 0
        try:
            if not capture.isOpened():
                raise ValueError(f"Unable to open video: {filename}")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            header_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            while True:
                ok, decoded = capture.read()
                if not ok:
                    break
                image = cast(ImageArray, decoded)
                validate_bgr_image(image)
                count += 1
                shapes.add(image.shape)
                dtypes.add(str(image.dtype))
                if count in selected:
                    path = directory / f"frame_{count:06d}.png"
                    _write_png(path, image)
                    loaded = read_image(path, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS)
                    if not np.array_equal(image, loaded):
                        raise ValueError(
                            f"Lossless frame round trip changed pixels: {filename}/{count}"
                        )
                    exact_roundtrips += 1
                    samples.append(FrameSample(filename, count, image, path))
        finally:
            capture.release()
        if exact_roundtrips != len(selected):
            raise ValueError(f"Could not extract all selected frames from {filename}")
        summaries.append(
            {
                "source_filename": filename,
                "fps": fps,
                "reported_frames": header_frames,
                "decoded_frames": count,
                "shapes": sorted(shapes),
                "dtypes": sorted(dtypes),
                "selected_frames": list(selected),
                "pixel_exact_png_roundtrips": exact_roundtrips,
            }
        )
    return samples, summaries


def reconstruct_repeat_frame(
    image: ImageArray, truth: BoundingBox
) -> tuple[ImageArray, BoundingBox]:
    """Reproduce Dataset/prepare.py's aspect-preserving 640×480 repeat-video slide."""
    height, width = image.shape[:2]
    scale = min(640 / width, 480 / height)
    resized_width, resized_height = round(width * scale), round(height * scale)
    x_offset, y_offset = (640 - resized_width) // 2, (480 - resized_height) // 2
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[y_offset : y_offset + resized_height, x_offset : x_offset + resized_width] = cv2.resize(
        image, (resized_width, resized_height)
    )
    sx, sy = resized_width / width, resized_height / height
    transformed = BoundingBox(
        math.floor(x_offset + truth.x1 * sx),
        math.floor(y_offset + truth.y1 * sy),
        min(x_offset + resized_width, math.ceil(x_offset + truth.x2 * sx)),
        min(y_offset + resized_height, math.ceil(y_offset + truth.y2 * sy)),
    )
    return frame, transformed


def dominant_edge_angle(gray: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]) -> float | None:
    """Estimate a near-horizontal edge angle only when multiple lines agree."""
    height, width = gray.shape
    resized_height = max(12, round(180 * height / width))
    scaled = cv2.resize(gray, (180, resized_height))
    lines = cv2.HoughLinesP(
        cv2.Canny(scaled, 50, 150), 1, np.pi / 180, 20, minLineLength=75, maxLineGap=8
    )
    if lines is None:
        return None
    angles: list[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = math.degrees(math.atan2(float(y2 - y1), float(x2 - x1)))
        angle = (angle + 90.0) % 180.0 - 90.0
        if abs(angle) <= 35.0:
            angles.append(angle)
    if len(angles) < 2 or max(angles) - min(angles) > 12.0:
        return None
    return float(np.median(angles))


def image_features(image: ImageArray, truth: BoundingBox) -> dict[str, float | int | None]:
    """Measure plate geometry and simple image-quality proxies on original pixels."""
    gray = cast(
        np.ndarray[tuple[int, ...], np.dtype[np.uint8]], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    )
    crop = gray[truth.y1 : truth.y2, truth.x1 : truth.x2]
    height, width = image.shape[:2]
    return {
        "image_width_px": width,
        "image_height_px": height,
        "plate_width_px": truth.width,
        "plate_height_px": truth.height,
        "plate_area_ratio": truth.width * truth.height / (width * height),
        "plate_aspect_ratio": truth.width / truth.height,
        "image_brightness": float(gray.mean()),
        "plate_brightness": float(crop.mean()),
        "plate_contrast_std": float(crop.std()),
        "plate_laplacian_variance": float(cv2.Laplacian(crop, cv2.CV_64F).var()),
        "dominant_edge_angle_deg": dominant_edge_angle(crop),
    }


def _fit(image: ImageArray, width: int, height: int) -> ImageArray:
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    return cast(
        ImageArray,
        cv2.resize(
            image, (max(1, round(source_width * scale)), max(1, round(source_height * scale)))
        ),
    )


def _draw_box(image: ImageArray, box: BoundingBox, color: tuple[int, int, int]) -> None:
    cv2.rectangle(image, (box.x1, box.y1), (box.x2 - 1, box.y2 - 1), color, 2)


def create_failure_contact_sheets(
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    failures: Sequence[str],
    low_candidates: Mapping[str, Sequence[Detection]],
    output: Path,
) -> list[Path]:
    """Create readable local contact sheets with reference boxes and low-score candidates."""
    directory = output / "contact_sheets"
    directory.mkdir(parents=True, exist_ok=True)
    columns, rows, tile_width, tile_height = 4, 4, 390, 245
    paths: list[Path] = []
    for start in range(0, len(failures), columns * rows):
        sheet = np.full((rows * tile_height + 30, columns * tile_width, 3), 24, dtype=np.uint8)
        cv2.putText(
            sheet,
            "Missed at confidence 0.50 | yellow: reference | green: candidate >= 0.01",
            (12, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
        )
        for index, filename in enumerate(failures[start : start + columns * rows]):
            label = labels[filename]
            image = read_labeled_image(dataset, label)
            truth = label.box()
            annotated = image.copy()
            _draw_box(annotated, truth, (0, 255, 255))
            candidates = low_candidates.get(filename, ())
            if candidates:
                _draw_box(
                    annotated,
                    max(candidates, key=lambda item: item.confidence).bounding_box,
                    (0, 255, 0),
                )
            picture = _fit(annotated, 197, 195)
            crop = _fit(image[truth.y1 : truth.y2, truth.x1 : truth.x2], 177, 100)
            x = (index % columns) * tile_width
            y = 30 + (index // columns) * tile_height
            sheet[y + 25 : y + 25 + picture.shape[0], x + 5 : x + 5 + picture.shape[1]] = picture
            sheet[y + 38 : y + 38 + crop.shape[0], x + 207 : x + 207 + crop.shape[1]] = crop
            cv2.putText(
                sheet, filename, (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1
            )
            cv2.putText(
                sheet,
                f"GT {truth.width}x{truth.height}px",
                (x + 207, y + 158),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (0, 255, 255),
                1,
            )
            score = f"{max(item.confidence for item in candidates):.3f}" if candidates else "none"
            cv2.putText(
                sheet,
                f"Max score {score}",
                (x + 207, y + 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (200, 245, 200),
                1,
            )
        path = directory / f"failed_images_{start // (columns * rows) + 1:02d}.png"
        _write_png(path, sheet)
        paths.append(path)
    return paths
