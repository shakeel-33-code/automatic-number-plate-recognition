"""Verify the registration decision pipeline on one or more private local images."""

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from anpr.application.exceptions import ModelInitializationError
from anpr.application.interfaces import PlateRecognizer
from anpr.application.registration_decision import DecisionStatus, RecognitionDecisionPolicy
from anpr.application.registration_recognition import CropPadding, RegistrationRecognitionService
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.domain.exceptions import ANPRError
from anpr.domain.models import FrameMetadata
from anpr.domain.registration import RegistrationPolicy
from anpr.infrastructure.recognition.factory import build_recognizer
from scripts.evaluation_media import MAX_BYTES, MAX_PIXELS
from scripts.verify_detection import read_image
from scripts.verify_recognition import build_detector

logger = logging.getLogger(__name__)


def build_registration_service(
    settings: Settings, reader: PlateRecognizer
) -> RegistrationRecognitionService:
    """Compose the same registration workflow for image and video verification."""
    policy = RecognitionDecisionPolicy(
        RegistrationPolicy(
            settings.enabled_registration_prefixes, settings.registration_allow_bharat
        ),
        settings.registration_minimum_confidence,
        settings.registration_automatic_acceptance,
    )
    padding = (
        CropPadding(
            settings.registration_refinement_horizontal_padding,
            settings.registration_refinement_vertical_padding,
        )
        if settings.registration_refinement_enabled or settings.registration_automatic_acceptance
        else None
    )
    return RegistrationRecognitionService(reader, policy, settings.plate_crop_padding, padding)


def main(argv: Sequence[str] | None = None) -> int:
    """Compose the existing detection and OCR adapters and save private decisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument(
        "--excel", action="store_true", help="Export consolidated decisions to Excel"
    )
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        configure_logging(settings.log_level)
        started = perf_counter()
        reader = build_recognizer(settings)
        ocr_initialization_ms = (perf_counter() - started) * 1000
        detector = build_detector(settings)
        service = build_registration_service(settings, reader)
        output = settings.output_dir / "registration_evaluation"
        output.mkdir(parents=True, exist_ok=True)
        run = Path(mkdtemp(prefix="verification_", dir=output))
        statuses: Counter[DecisionStatus] = Counter()
        run_started = datetime.now(UTC)
        processing_started = perf_counter()
        with (run / "decisions.jsonl").open("x", encoding="utf-8") as records:
            for path in args.images:
                image = read_image(path, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS)
                frame_started = perf_counter()
                plates = []
                detections = detector.detect(image)
                detection_ms = (perf_counter() - frame_started) * 1000
                for detection in detections:
                    outcome = service.recognize(image, detection.bounding_box)
                    statuses[outcome.decision.status] += 1
                    processed_at = datetime.now(UTC)
                    event = outcome.decision.to_event(
                        detection, FrameMetadata(path.name), processed_at
                    )
                    plates.append(
                        {
                            "detection": asdict(detection),
                            "recognition": asdict(outcome),
                            "processed_at_utc": processed_at.isoformat(),
                            "accepted_event": asdict(event) if event is not None else None,
                        }
                    )
                records.write(
                    json.dumps(
                        {
                            "source_filename": path.name,
                            "plates": plates,
                            "detection_ms": detection_ms,
                            "pipeline_ms": (perf_counter() - frame_started) * 1000,
                        },
                        default=_json_value,
                        allow_nan=False,
                    )
                    + "\n"
                )
        with (run / "summary.json").open("x", encoding="utf-8") as summary:
            json.dump(
                {
                    "images": len(args.images),
                    "statuses": dict(statuses),
                    "detector_device": detector.device,
                    "ocr_provider": settings.ocr_provider,
                    "ocr_device": reader.device,
                    "ocr_initialization_ms": ocr_initialization_ms,
                    "started_at_utc": run_started.isoformat(),
                    "completed_at_utc": datetime.now(UTC).isoformat(),
                    "elapsed_seconds": perf_counter() - processing_started,
                    "detection_model": settings.model_path.name,
                    "detection_confidence": settings.detection_confidence,
                    "input_resolution": settings.input_image_size,
                },
                summary,
                indent=2,
                allow_nan=False,
            )
        if args.excel:
            from anpr.infrastructure.exporting.excel import ExcelResultExporter
            from scripts.export_artifacts import ArtifactReport

            report = ArtifactReport([run], [])
            ExcelResultExporter(
                settings.excel_output_path, overwrite=settings.excel_overwrite
            ).export_report(report.records(), report.summary)
        print(f"Verified {len(args.images)} images. Private decision artifacts in {run}")
        return 0
    except ModelInitializationError as exc:
        print(f"Model initialization failed. {exc}", file=sys.stderr)
        return 1
    except (ANPRError, OSError, ValueError) as exc:
        logger.error(
            "Registration verification failed",
            extra={"context": {"error_type": type(exc).__name__}},
        )
        return 1


def _json_value(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unexpected JSON value of type {type(value).__name__}")


if __name__ == "__main__":
    raise SystemExit(main())
