"""Annotation helpers shared by production and verification workflows."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import mkstemp
from typing import Any

import cv2

from anpr.application.exceptions import MediaProcessingError
from anpr.application.image_processing import AnalyzedImage
from anpr.application.models import ImageArray
from anpr.application.video_processing import AnalyzedFrame
from anpr.infrastructure.media.opencv import OpenCVFrameSource


def _draw_label(image: ImageArray, label: str, x: int, y: int, scale: float) -> None:
    """Keep outlined overlay text within the visible frame."""
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, _), _ = cv2.getTextSize(label, font, scale, 1)
    if text_width > max(1, width - 8):
        scale *= max(1, width - 8) / text_width
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    point = (
        max(2, min(x, width - text_width - 3)),
        max(text_height + 2, min(y, height - baseline - 2)),
    )
    cv2.putText(image, label, point, font, scale, (0, 0, 0), 3)
    cv2.putText(image, label, point, font, scale, (255, 255, 255), 1)


def annotate_video(source: Path, destination: Path, analyses: Path) -> int:
    """Write every decoded frame once at source FPS; overlay sampled detections only."""
    writer: cv2.VideoWriter | None = None
    if destination.exists():
        raise FileExistsError(destination)
    descriptor, filename = mkstemp(
        suffix=".mp4", prefix="annotated_partial_", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(filename)
    count = 0
    try:
        with OpenCVFrameSource().open(source) as frames, analyses.open(encoding="utf-8") as lines:
            fps = frames.stats.source_fps
            if fps is None:
                raise MediaProcessingError("Annotated output requires valid source FPS")
            row = json.loads(line) if (line := lines.readline()) else None
            for frame in frames:
                image = frame.image.copy()
                height, width = image.shape[:2]
                if writer is None:
                    # Common MPEG-4 codecs require even dimensions.
                    if width % 2 or height % 2:
                        raise MediaProcessingError("Annotated MP4 requires even frame dimensions")
                    writer = cv2.VideoWriter(
                        str(temporary), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise MediaProcessingError("Unable to open annotated MP4 writer")
                    expected_shape = image.shape
                if image.shape != expected_shape:
                    raise MediaProcessingError("Video changes frame dimensions during annotation")
                number = frame.metadata.frame_number
                if row is not None and row["frame_number"] == number:
                    for plate in row["plates"]:
                        box = plate["box"]
                        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), (0, 240, 0), 2)
                        lines_text = [
                            f"T{plate['track_id']} det {plate['detection_confidence']:.2f} "
                            f"{plate['registration'] or 'unreadable'}",
                            f"OCR {plate['ocr_confidence']:.2f} votes {plate['support']} "
                            f"{plate['status']}",
                        ]
                        for index, label in enumerate(lines_text):
                            _draw_label(image, label, x1 - 3, max(32, y1 - 20) + 15 * index, 0.40)
                    message = f"Frame {number} | sampled | {len(row['plates'])} detections"
                    row = json.loads(line) if (line := lines.readline()) else None
                else:
                    message = f"Frame {number} | not sampled"
                _draw_label(image, message, 8, 20, 0.52)
                writer.write(image)
                count += 1
            if row is not None:
                raise MediaProcessingError("Annotation replay ended before analysis records")
        if writer is None:
            raise MediaProcessingError("No frames available for annotation")
        writer.release()
        writer = None
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise MediaProcessingError("Annotated video writer did not produce a file")
        temporary.rename(destination)
    finally:
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)
    return count


def overlay_row(item: AnalyzedFrame) -> dict[str, Any]:
    plates = []
    for plate in item.plates:
        vote, observation = plate.consensus, plate.observation
        selected = vote.representative.registration.selected if vote.representative else None
        plates.append(
            {
                "track_id": observation.track_id,
                "box": asdict(observation.detection.bounding_box),
                "detection_confidence": observation.detection.confidence,
                "registration": selected.normalized_text if selected else None,
                "ocr_confidence": selected.ocr.confidence if selected else 0.0,
                "support": vote.support,
                "status": vote.status,
                "observation": asdict(observation),
            }
        )
    return {
        "frame_number": item.frame.metadata.frame_number,
        "timestamp_seconds": item.frame.metadata.video_timestamp_seconds,
        "plates": plates,
        "detection_ms": item.detection_ms,
        "ocr_ms": item.ocr_ms,
        "processing_ms": item.processing_ms,
        "ocr_calls": item.ocr_calls,
    }


def write_png(path: Path, image: ImageArray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Unable to encode output image: {path.name}")
    with path.open("xb") as destination:
        destination.write(encoded.tobytes())


def annotate_image(analysis: AnalyzedImage, destination: Path) -> None:
    """Draw original-frame boxes and observed registration dispositions on a private copy."""
    image = analysis.frame.image.copy()
    if not analysis.plates:
        _draw_label(image, "No plate detected", 8, 20, 0.52)
    for plate in analysis.plates:
        box = plate.detection.bounding_box
        decision = plate.outcome.decision
        candidate = decision.selected.normalized_text if decision.selected else "unreadable"
        cv2.rectangle(image, (box.x1, box.y1), (box.x2 - 1, box.y2 - 1), (0, 240, 0), 2)
        _draw_label(image, f"{candidate} {decision.status}", box.x1, box.y1 - 5, 0.45)
    write_png(destination, image)
