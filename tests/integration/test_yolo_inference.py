"""Opt-in inference checks using only the supplied checkpoint and local inputs."""

import os
from pathlib import Path
from time import perf_counter
from typing import cast

import cv2
import numpy as np
import pytest

from anpr.application.models import ImageArray, validate_bgr_image
from anpr.core.config import Settings
from anpr.domain.models import Detection
from anpr.infrastructure.detection.yolo import YOLOPlateDetector

pytestmark = pytest.mark.integration


@pytest.fixture
def real_detector(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> YOLOPlateDetector:
    settings = Settings()
    if not settings.model_path.is_file():
        pytest.skip("Supplied checkpoint is unavailable")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    return YOLOPlateDetector(
        settings.model_path,
        confidence_threshold=settings.detection_confidence,
        iou_threshold=settings.detection_iou_threshold,
        image_size=settings.input_image_size,
        device=settings.inference_device,
    )


def assert_bounded_detections(detections: list[Detection], image: ImageArray) -> None:
    height, width = image.shape[:2]
    for detection in detections:
        box = detection.bounding_box
        assert 0 <= box.x1 < box.x2 <= width
        assert 0 <= box.y1 < box.y2 <= height
        assert 0.0 <= detection.confidence <= 1.0


@pytest.mark.skipif(
    os.getenv("ANPR_RUN_MODEL_SMOKE") != "1", reason="Opt-in real checkpoint smoke test"
)
def test_real_model_on_synthetic_frame(real_detector: YOLOPlateDetector) -> None:
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    original = image.copy()

    for attempt in range(1, 3):
        started = perf_counter()
        detections = real_detector.detect(image)
        elapsed_ms = (perf_counter() - started) * 1000
        assert_bounded_detections(detections, image)
        assert np.array_equal(image, original)
        print(
            f"Synthetic frame {attempt} on {real_detector.device}: "
            f"{len(detections)} detections, {elapsed_ms:.2f} ms total"
        )


@pytest.mark.skipif(not os.getenv("ANPR_TEST_IMAGE"), reason="No local plate test image supplied")
def test_real_model_on_local_plate_image(real_detector: YOLOPlateDetector) -> None:
    image_path = Path(os.environ["ANPR_TEST_IMAGE"])
    assert image_path.is_file(), "ANPR_TEST_IMAGE must refer to a local plate image"
    encoded = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
    image = cast(ImageArray, cv2.imdecode(encoded, cv2.IMREAD_COLOR))
    validate_bgr_image(image)
    original = image.copy()

    detections = real_detector.detect(image)

    assert detections, "Expected at least one visible plate in the supplied test image"
    assert_bounded_detections(detections, image)
    assert np.array_equal(image, original)
