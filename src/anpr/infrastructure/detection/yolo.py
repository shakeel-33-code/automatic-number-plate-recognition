"""Ultralytics YOLO adapter using the supplied single-class plate checkpoint."""

from __future__ import annotations

import logging
import math
import os
import pickle
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, cast

import cv2
import torch

from anpr.application.exceptions import DetectionError, ModelInitializationError
from anpr.application.models import ImageArray, validate_bgr_image
from anpr.domain.models import BoundingBox, Detection
from anpr.infrastructure.device import resolve_device

if TYPE_CHECKING:
    from ultralytics.engine.results import Results
    from ultralytics.models.yolo.model import YOLO

logger = logging.getLogger(__name__)


def _load_model(path: Path) -> YOLO:
    # The locked environment and local checkpoint make provider downloads unnecessary.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics.models.yolo.model import YOLO

    return YOLO(path, verbose=False)


class YOLOPlateDetector:
    """Load a local detection model once and return provider-independent detections."""

    def __init__(
        self,
        model_path: Path,
        *,
        confidence_threshold: float,
        iou_threshold: float,
        image_size: int,
        device: str,
    ) -> None:
        try:
            checkpoint_exists = model_path.is_file()
        except OSError as exc:
            raise ModelInitializationError("Unable to inspect the requested checkpoint") from exc
        if model_path.suffix.lower() != ".pt" or not checkpoint_exists:
            raise ModelInitializationError(f"Local .pt checkpoint not found: {model_path}")
        if (
            isinstance(confidence_threshold, bool)
            or isinstance(iou_threshold, bool)
            or not 0.0 <= confidence_threshold <= 1.0
            or not 0.0 <= iou_threshold <= 1.0
        ):
            raise ModelInitializationError("Detection confidence and IoU must be between 0 and 1")
        if type(image_size) is not int or image_size < 32 or image_size % 32:
            raise ModelInitializationError("Inference image size must be a positive multiple of 32")

        self._confidence_threshold = confidence_threshold
        self._iou_threshold = iou_threshold
        self._image_size = image_size
        started = perf_counter()
        self._device = resolve_device(device)
        logger.info(
            "Initializing plate detection model", extra={"context": {"model": model_path.name}}
        )

        try:
            model = _load_model(model_path.resolve(strict=True))
            task = model.task
            names = model.names if task == "detect" else None
        except (
            OSError,
            EOFError,
            pickle.UnpicklingError,
            ImportError,
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
        ) as exc:
            logger.exception("Plate detection checkpoint loading failed")
            raise ModelInitializationError("Unable to load the supplied YOLO checkpoint") from exc

        if task != "detect":
            raise ModelInitializationError(
                f"Expected an object detection checkpoint, received {task!r}"
            )
        if names != {0: "number_plate"}:
            raise ModelInitializationError("Expected exactly one class, 0: number_plate")

        try:
            model.to(self._device)
        except (RuntimeError, OSError, ValueError) as exc:
            logger.exception("Unable to place the plate detection model on the selected device")
            raise ModelInitializationError(f"Unable to initialize model on {self.device}") from exc

        self._model = model
        logger.info(
            "Plate detection model initialized",
            extra={
                "context": {
                    "model": model_path.name,
                    "device": self.device,
                    "task": task,
                    "class_mapping": names,
                    "image_size": image_size,
                    "initialization_ms": (perf_counter() - started) * 1000,
                }
            },
        )

    @property
    def device(self) -> str:
        """Return the resolved inference device."""
        return str(self._device)

    def detect(self, image: ImageArray) -> list[Detection]:
        """Detect plates in one caller-owned BGR frame without modifying its pixels."""
        return self.detect_at_scale(
            image,
            image_size=self._image_size,
            confidence_threshold=self._confidence_threshold,
        )

    def detect_at_scale(
        self, image: ImageArray, *, image_size: int, confidence_threshold: float
    ) -> list[Detection]:
        """Reuse the same model at an explicit size and confidence on original pixels."""
        if type(image_size) is not int or image_size < 32 or image_size % 32:
            raise DetectionError("Inference image size must be a positive multiple of 32")
        if isinstance(confidence_threshold, bool) or not 0.0 <= confidence_threshold <= 1.0:
            raise DetectionError("Detection confidence must be between 0 and 1")
        started = perf_counter()
        validate_bgr_image(image)
        height, width = image.shape[:2]
        context: dict[str, object] = {
            "device": self.device,
            "width": width,
            "height": height,
            "inference_size": image_size,
            "confidence_threshold": confidence_threshold,
        }
        try:
            with torch.inference_mode():
                results = self._model.predict(
                    source=image,
                    stream=False,
                    conf=confidence_threshold,
                    iou=self._iou_threshold,
                    imgsz=image_size,
                    device=self._device,
                    classes=[0],
                    batch=1,
                    rect=False,
                    half=False,
                    verbose=False,
                    save=False,
                    show=False,
                    save_txt=False,
                    save_crop=False,
                    visualize=False,
                    augment=False,
                )
                if len(results) != 1:
                    raise DetectionError("Expected one prediction result for the supplied frame")
                result = results[0]
                detections, rejected = self._convert_predictions(
                    result, width, height, confidence_threshold
                )
        except DetectionError:
            logger.exception("Invalid plate detection output", extra={"context": context})
            raise
        except (RuntimeError, OSError, ValueError, cv2.error) as exc:
            logger.exception("Plate detection failed", extra={"context": context})
            raise DetectionError("YOLO plate inference failed") from exc

        # Ultralytics synchronizes its stage profiler on CUDA. The prediction
        # conversion also transfers results to CPU before the wall-clock timer ends.
        inference_ms = result.speed.get("inference")
        if not isinstance(inference_ms, (int, float)) or not 0.0 <= inference_ms < math.inf:
            inference_ms = None
        context.update(
            {
                "valid_detections": len(detections),
                "rejected_predictions": rejected,
                "inference_ms": inference_ms,
                "total_detection_ms": (perf_counter() - started) * 1000,
            }
        )
        if rejected:
            logger.warning("Rejected invalid plate predictions", extra={"context": context})
        logger.debug("Plate detection completed", extra={"context": context})
        return detections

    def _convert_predictions(
        self, result: Results, width: int, height: int, confidence_threshold: float
    ) -> tuple[list[Detection], int]:
        if result.orig_shape != (height, width) or result.boxes is None:
            raise DetectionError("Detection output is missing original-frame bounding boxes")
        data = result.boxes.data
        if (
            not isinstance(data, torch.Tensor)
            or data.ndim != 2
            or data.shape[1] != 6
            or not data.is_floating_point()
        ):
            raise DetectionError("Expected an Nx6 floating-point detection tensor")

        rows = cast(list[list[float]], data.detach().cpu().tolist())
        detections: list[Detection] = []
        for row in rows:
            detection = self._convert_box(row, width, height, confidence_threshold)
            if detection is not None:
                detections.append(detection)
        return detections, len(rows) - len(detections)

    def _convert_box(
        self, row: list[float], width: int, height: int, confidence_threshold: float
    ) -> Detection | None:
        x1, y1, x2, y2, confidence, class_id = row
        if (
            not all(math.isfinite(value) for value in row)
            or x2 <= x1
            or y2 <= y1
            or not confidence_threshold <= confidence <= 1.0
            or class_id != 0.0
        ):
            return None

        left = math.floor(max(0.0, min(float(width), x1)))
        top = math.floor(max(0.0, min(float(height), y1)))
        right = math.ceil(max(0.0, min(float(width), x2)))
        bottom = math.ceil(max(0.0, min(float(height), y2)))
        if right <= left or bottom <= top:
            return None
        return Detection(BoundingBox(left, top, right, bottom), float(confidence))
