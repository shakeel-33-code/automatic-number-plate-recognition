"""Verify detection and OCR on local images with private, isolated artifacts."""

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import cv2

from anpr.application.models import ImageArray
from anpr.application.plate_extraction import extract_plate
from anpr.application.recognition import PlateRecognitionService, RecognitionOutcome
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.domain.exceptions import ANPRError
from anpr.domain.models import Detection, OCRResult
from anpr.infrastructure.detection.yolo import YOLOPlateDetector
from anpr.infrastructure.preprocessing.opencv import OpenCVPlatePreprocessor
from anpr.infrastructure.recognition.easyocr import EasyOCRPlateRecognizer
from scripts.evaluation_metrics import ImageLabel, encode_detections, load_labels
from scripts.recognition_metrics import (
    evaluate_recognition,
    load_reference_texts,
    matched_prediction_index,
    normalize_for_evaluation,
    recognition_status,
)
from scripts.verify_detection import IMAGE_SUFFIXES, _write_png, read_image

logger = logging.getLogger("anpr.recognition_verification")


@dataclass(frozen=True, slots=True, eq=False)
class VerifiedPlate:
    detection: Detection
    crop: ImageArray
    outcome: RecognitionOutcome
    extraction_ms: float


def build_detector(settings: Settings) -> YOLOPlateDetector:
    return YOLOPlateDetector(
        settings.model_path,
        confidence_threshold=settings.detection_confidence,
        iou_threshold=settings.detection_iou_threshold,
        image_size=settings.input_image_size,
        device=settings.inference_device,
    )


def build_reader(settings: Settings, *, download_enabled: bool = False) -> EasyOCRPlateRecognizer:
    return EasyOCRPlateRecognizer(
        settings.ocr_model_dir, device=settings.ocr_device, download_enabled=download_enabled
    )


def build_preprocessor(settings: Settings) -> OpenCVPlatePreprocessor:
    return OpenCVPlatePreprocessor(
        target_height=settings.ocr_preprocess_target_height,
        max_width=settings.ocr_preprocess_max_width,
        grayscale=settings.ocr_preprocess_grayscale,
        clahe=settings.ocr_preprocess_clahe,
        denoise=settings.ocr_preprocess_denoise,
        sharpen=settings.ocr_preprocess_sharpen,
        adaptive_threshold=settings.ocr_preprocess_adaptive_threshold,
    )


def create_run_directory(output_dir: Path, prefix: str = "run") -> Path:
    destination = output_dir / "recognition_verification"
    destination.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"{prefix}_{timestamp}_", dir=destination))


def recognize_detections(
    image: ImageArray,
    detections: Sequence[Detection],
    service: PlateRecognitionService,
    padding: float,
) -> list[VerifiedPlate]:
    plates = []
    for detection in detections:
        started = perf_counter()
        crop = extract_plate(image, detection.bounding_box, padding)
        extraction_ms = (perf_counter() - started) * 1000
        plates.append(
            VerifiedPlate(detection, crop, service.recognize_with_details(crop), extraction_ms)
        )
    return plates


def encode_ocr(result: OCRResult | None) -> dict[str, object] | None:
    if result is None:
        return None
    return {
        "raw_text": result.raw_text,
        "normalized_for_evaluation": normalize_for_evaluation(result.raw_text),
        "confidence": result.confidence,
    }


def encode_outcome(outcome: RecognitionOutcome) -> dict[str, object]:
    return {
        "selected": encode_ocr(outcome.result),
        "original": encode_ocr(outcome.original_result),
        "enhanced": encode_ocr(outcome.enhanced_result),
        "retried": outcome.retried,
        "original_ocr_ms": outcome.original_ocr_ms,
        "preprocessing_ms": outcome.preprocessing_ms,
        "retry_ocr_ms": outcome.retry_ocr_ms,
        "ocr_ms": outcome.ocr_ms,
    }


def save_crop_artifacts(
    output: Path, prefix: str, crop: ImageArray, outcome: RecognitionOutcome
) -> dict[str, str | None]:
    original = output / "original" / f"{prefix}__original.png"
    original.parent.mkdir(parents=True, exist_ok=True)
    _write_png(original, crop)
    enhanced_path = None
    if outcome.enhanced_crop is not None:
        enhanced = output / "enhanced" / f"{prefix}__enhanced.png"
        enhanced.parent.mkdir(parents=True, exist_ok=True)
        _write_png(enhanced, outcome.enhanced_crop)
        enhanced_path = str(enhanced.relative_to(output))
    return {"original_crop": str(original.relative_to(output)), "enhanced_crop": enhanced_path}


def save_prediction_artifacts(
    output: Path,
    prefix: str,
    image: ImageArray,
    plates: Sequence[VerifiedPlate],
    matched_index: int | None,
    reference: str | None,
) -> list[dict[str, object]]:
    annotated = image.copy()
    records = []
    for index, plate in enumerate(plates):
        box = plate.detection.bounding_box
        outcome = plate.outcome
        records.append(
            {
                **encode_detections([plate.detection])[0],
                "recognition": encode_outcome(outcome),
                "extraction_ms": plate.extraction_ms,
                "matches_reference_box": index == matched_index if reference is not None else None,
                "recognition_status": recognition_status(
                    outcome, reference if index == matched_index else None
                ),
                "exact_reference_match": (
                    normalize_for_evaluation(outcome.result.raw_text if outcome.result else None)
                    == normalize_for_evaluation(reference)
                    if index == matched_index and reference is not None
                    else None
                ),
                **save_crop_artifacts(
                    output / "plate_crops", f"{prefix}__plate_{index + 1:03d}", plate.crop, outcome
                ),
            }
        )
        cv2.rectangle(annotated, (box.x1, box.y1), (box.x2 - 1, box.y2 - 1), (0, 255, 0), 1)
        label = (
            "unreadable" if outcome.result is None else " ".join(outcome.result.raw_text.split())
        )
        cv2.putText(
            annotated,
            label,
            (box.x1, max(12, box.y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
        )
    path = output / "annotated" / f"{prefix}__annotated.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_png(path, annotated)
    return records


def matching_label(path: Path, labels: dict[str, ImageLabel]) -> ImageLabel | None:
    label = labels.get(path.name)
    if label is None or hashlib.sha256(path.read_bytes()).hexdigest() != label.sha256:
        return None
    return label


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="A local image or directory of images")
    parser.add_argument(
        "--dataset", type=Path, default=Path("Dataset"), help="Optional local annotation directory"
    )
    parser.add_argument(
        "--download-ocr-models", action="store_true", help="Allow official EasyOCR model download"
    )
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        configure_logging(settings.log_level)
        if args.source.is_file():
            paths = [args.source]
        elif args.source.is_dir():
            paths = sorted(
                path
                for path in args.source.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        else:
            raise ValueError("Source must be a local image or image directory")
        if not paths:
            raise ValueError("No supported local images were found")
        labels = load_labels(args.dataset) if (args.dataset / "labels/plates.csv").is_file() else {}
        texts = load_reference_texts(args.dataset) if labels else {}
        output = create_run_directory(settings.output_dir)
        started = perf_counter()
        detector = build_detector(settings)
        detector_initialization_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        reader = build_reader(settings, download_enabled=args.download_ocr_models)
        ocr_initialization_ms = (perf_counter() - started) * 1000
        service = PlateRecognitionService(
            reader, build_preprocessor(settings), settings.ocr_confidence
        )
        references: dict[str, str] = {}
        predictions: dict[str, OCRResult | None] = {}
        total_detected = total_recognized = 0
        with (output / "results.jsonl").open("x", encoding="utf-8") as destination:
            for index, path in enumerate(paths, start=1):
                prefix = f"{index:04d}_{path.stem}"
                image = read_image(path, max_bytes=64 * 1024 * 1024, max_pixels=40_000_000)
                started = perf_counter()
                detections = detector.detect(image)
                detection_ms = (perf_counter() - started) * 1000
                plates = recognize_detections(
                    image, detections, service, settings.plate_crop_padding
                )
                pipeline_ms = (perf_counter() - started) * 1000
                label = matching_label(path, labels)
                reference = texts[label.filename] if label is not None else None
                matched = matched_prediction_index(detections, label.box()) if label else None
                if reference is not None:
                    references[prefix] = reference
                    if matched is not None:
                        predictions[prefix] = plates[matched].outcome.result
                records = save_prediction_artifacts(
                    output, prefix, image, plates, matched, reference
                )
                matched_outcome = plates[matched].outcome if matched is not None else None
                total_detected += len(plates)
                total_recognized += sum(plate.outcome.result is not None for plate in plates)
                destination.write(
                    json.dumps(
                        {
                            "source_filename": path.name,
                            "reference_text": reference,
                            "reference_status": recognition_status(matched_outcome, reference)
                            if reference is not None
                            else None,
                            "detection_ms": detection_ms,
                            "pipeline_ms": pipeline_ms,
                            "plates": records,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
        summary = {
            "images": len(paths),
            "detections": total_detected,
            "recognized": total_recognized,
            "detector_device": detector.device,
            "ocr_device": reader.device,
            "detector_initialization_ms": detector_initialization_ms,
            "ocr_initialization_ms": ocr_initialization_ms,
            "labelled_evaluation": asdict(evaluate_recognition(references, predictions))
            if references
            else None,
        }
        with (output / "summary.json").open("x", encoding="utf-8") as destination:
            json.dump(summary, destination, indent=2, allow_nan=False)
        print(
            f"Verified {len(paths)} images, {total_detected} detections, "
            f"{total_recognized} accepted recognitions. Output: {output}"
        )
        return 0
    except (ANPRError, OSError, ValueError, cv2.error) as exc:
        logger.error(
            "Recognition verification failed", extra={"context": {"error_type": type(exc).__name__}}
        )
        print(
            "Recognition verification failed; check inputs, model availability and settings.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
