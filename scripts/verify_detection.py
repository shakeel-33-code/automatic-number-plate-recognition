"""Verify the supplied detector against a local image without running the ANPR pipeline."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import cast

import cv2
import numpy as np
from pydantic import ValidationError

from anpr.application.exceptions import InvalidInputError
from anpr.application.models import ImageArray, validate_bgr_image
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.domain.exceptions import ANPRError
from anpr.domain.models import Detection
from anpr.infrastructure.detection.yolo import YOLOPlateDetector

logger = logging.getLogger("anpr.verification")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_image(path: Path, *, max_bytes: int, max_pixels: int) -> ImageArray:
    """Decode a bounded local image, including Windows paths containing Unicode."""
    if max_bytes < 1 or max_pixels < 1:
        raise InvalidInputError("Image size limits must be positive")
    if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
        raise InvalidInputError(f"Expected a supported local image file: {path}")

    try:
        with path.open("rb") as source:
            encoded = source.read(max_bytes + 1)
        if not encoded or len(encoded) > max_bytes:
            raise InvalidInputError("Image file is empty or exceeds the configured size limit")
        image = cast(
            ImageArray, cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        )
    except (OSError, cv2.error) as exc:
        raise InvalidInputError(f"Unable to read image: {path}") from exc

    validate_bgr_image(image)
    height, width = image.shape[:2]
    if height * width > max_pixels:
        raise InvalidInputError("Decoded image exceeds the configured pixel limit")
    return image


def annotate_image(image: ImageArray, detections: Sequence[Detection]) -> ImageArray:
    """Draw half-open detection boxes on a copy of the original frame."""
    annotated = image.copy()
    for detection in detections:
        box = detection.bounding_box
        cv2.rectangle(annotated, (box.x1, box.y1), (box.x2 - 1, box.y2 - 1), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"plate {detection.confidence:.3f}",
            (box.x1, max(12, box.y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )
    return annotated


def _write_png(path: Path, image: ImageArray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Unable to encode output image: {path.name}")
    with path.open("xb") as destination:
        destination.write(encoded.tobytes())


def save_verification_images(
    image: ImageArray, detections: Sequence[Detection], output_dir: Path
) -> Path:
    """Save one isolated verification run without overwriting earlier outputs."""
    directory = output_dir / "detection_verification"
    directory.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=directory))
    _write_png(run_dir / "annotated.png", annotate_image(image, detections))
    for index, detection in enumerate(detections, start=1):
        box = detection.bounding_box
        crop = image[box.y1 : box.y2, box.x1 : box.x2]
        _write_png(run_dir / f"plate_{index:03d}.png", crop)
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """Run a single local-image verification and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local image containing vehicle plates")
    parser.add_argument("--save", action="store_true", help="Save annotation and plate crops")
    parser.add_argument(
        "--max-file-mib", type=int, default=64, help="Maximum image file size in MiB"
    )
    parser.add_argument("--max-pixels", type=int, default=40_000_000, help="Maximum decoded pixels")
    arguments = parser.parse_args(argv)
    if arguments.max_file_mib < 1 or arguments.max_pixels < 1:
        parser.error("Image size limits must be positive")

    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"Invalid application configuration: {exc}", file=sys.stderr)
        return 1

    configure_logging(settings.log_level)
    try:
        image = read_image(
            arguments.image,
            max_bytes=arguments.max_file_mib * 1024 * 1024,
            max_pixels=arguments.max_pixels,
        )
        detector = YOLOPlateDetector(
            settings.model_path,
            confidence_threshold=settings.detection_confidence,
            iou_threshold=settings.detection_iou_threshold,
            image_size=settings.input_image_size,
            device=settings.inference_device,
        )
        started = perf_counter()
        detections = detector.detect(image)
        duration_ms = (perf_counter() - started) * 1000
        print(f"Device: {detector.device}")
        print(f"Detection processing time: {duration_ms:.2f} ms")
        if not detections:
            print("No number plates detected.")
        for index, detection in enumerate(detections, start=1):
            box = detection.bounding_box
            print(
                f"Plate {index}: ({box.x1}, {box.y1}, {box.x2}, {box.y2}), "
                f"confidence={detection.confidence:.4f}"
            )
        if arguments.save:
            directory = save_verification_images(image, detections, settings.output_dir)
            print(f"Verification images saved to {directory}")
    except (ANPRError, OSError, cv2.error) as exc:
        logger.exception("Detection verification failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
