"""Composition root for local ANPR processing and shared verifier factories."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

from anpr.application.consensus import ConsensusPolicy
from anpr.application.deduplication import DuplicateSuppressor
from anpr.application.image_processing import ImageProcessor
from anpr.application.interfaces import PlateDetector, PlateRecognizer, ReportExporter
from anpr.application.registration_decision import RecognitionDecisionPolicy
from anpr.application.registration_recognition import CropPadding, RegistrationRecognitionService
from anpr.application.tracking import IoUPlateTracker, TrackingPolicy
from anpr.application.video_processing import VideoProcessor
from anpr.core.config import Settings
from anpr.domain.registration import RegistrationPolicy
from anpr.infrastructure.detection.yolo import YOLOPlateDetector
from anpr.infrastructure.exporting.excel import ExcelResultExporter
from anpr.infrastructure.media.opencv import OpenCVFrameSource
from anpr.infrastructure.preprocessing.opencv import OpenCVPlatePreprocessor
from anpr.infrastructure.recognition.factory import build_recognizer
from anpr.infrastructure.recognition.isolated import IsolatedPaddleRecognizer


def build_detector(settings: Settings) -> YOLOPlateDetector:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".runtime/ultralytics").resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".runtime/matplotlib").resolve()))
    return YOLOPlateDetector(
        settings.model_path,
        confidence_threshold=settings.detection_confidence,
        iou_threshold=settings.detection_iou_threshold,
        image_size=settings.input_image_size,
        device=settings.inference_device,
    )


def build_preprocessor(settings: Settings) -> OpenCVPlatePreprocessor:
    """Compose the separate optional enhancement diagnostic workflow."""
    return OpenCVPlatePreprocessor(
        target_height=settings.ocr_preprocess_target_height,
        max_width=settings.ocr_preprocess_max_width,
        grayscale=settings.ocr_preprocess_grayscale,
        clahe=settings.ocr_preprocess_clahe,
        denoise=settings.ocr_preprocess_denoise,
        sharpen=settings.ocr_preprocess_sharpen,
        adaptive_threshold=settings.ocr_preprocess_adaptive_threshold,
    )


def build_registration_service(
    settings: Settings, reader: PlateRecognizer
) -> RegistrationRecognitionService:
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


def build_video_processor(
    settings: Settings, detector: PlateDetector, recognition: RegistrationRecognitionService
) -> VideoProcessor:
    tracking = TrackingPolicy(
        settings.tracking_iou_threshold,
        settings.tracking_max_gap_seconds,
        settings.tracking_max_gap_source_frames,
        settings.tracking_max_active_tracks,
    )
    consensus = ConsensusPolicy(
        settings.track_consensus_strategy,
        settings.track_consensus_minimum_support,
        settings.registration_minimum_confidence,
        settings.registration_automatic_acceptance,
    )
    return VideoProcessor(
        detector,
        recognition,
        lambda: IoUPlateTracker(tracking),
        consensus,
        history_size=settings.track_observation_history,
        duplicate_factory=lambda: DuplicateSuppressor(
            settings.duplicate_suppression_window_seconds
        ),
    )


@dataclass(frozen=True, slots=True)
class ProcessingDependencies:
    """Run-scoped processors and output adapter with resolved hardware metadata."""

    media: OpenCVFrameSource
    images: ImageProcessor
    videos: VideoProcessor
    exporter: ReportExporter
    detector_device: str
    ocr_device: str
    detector_initialization_ms: float
    ocr_initialization_ms: float


@contextmanager
def bootstrap(settings: Settings, run_directory: Path) -> Iterator[ProcessingDependencies]:
    """Load both providers once; close the isolated OCR worker on every exit path."""
    started = perf_counter()
    detector = build_detector(settings)
    detector_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    if settings.ocr_provider == "paddleocr":
        with (run_directory / "logs" / "paddleocr.log").open("x", encoding="utf-8") as log:
            reader = IsolatedPaddleRecognizer(
                settings.paddle_ocr_python,
                settings.paddle_ocr_model_dir,
                settings.ocr_device,
                log,
                startup_timeout=settings.paddle_ocr_startup_timeout_seconds,
                request_timeout=settings.paddle_ocr_request_timeout_seconds,
            )
            try:
                yield _compose(
                    settings, run_directory, detector, reader, reader.device, detector_ms, started
                )
            finally:
                reader.close()
    else:
        local_reader = build_recognizer(settings)
        yield _compose(
            settings,
            run_directory,
            detector,
            local_reader,
            local_reader.device,
            detector_ms,
            started,
        )


def _compose(
    settings: Settings,
    run_directory: Path,
    detector: YOLOPlateDetector,
    reader: PlateRecognizer,
    ocr_device: str,
    detector_ms: float,
    started: float,
) -> ProcessingDependencies:
    ocr_ms = (perf_counter() - started) * 1000
    recognition = build_registration_service(settings, reader)
    detection_retry = (
        partial(
            detector.detect_at_scale,
            image_size=settings.image_detection_retry_size,
            confidence_threshold=max(
                settings.detection_confidence, settings.image_detection_retry_confidence
            ),
        )
        if 0 < settings.image_detection_retry_size < settings.input_image_size
        else None
    )
    return ProcessingDependencies(
        OpenCVFrameSource(settings.frame_sampling_interval),
        ImageProcessor(detector, recognition, detection_retry=detection_retry),
        build_video_processor(settings, detector, recognition),
        ExcelResultExporter(
            run_directory / settings.excel_filename, overwrite=settings.excel_overwrite
        ),
        detector.device,
        ocr_device,
        detector_ms,
        ocr_ms,
    )
