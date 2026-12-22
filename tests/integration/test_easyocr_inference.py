"""Opt-in real English model smoke test on a synthetic, non-sensitive plate crop."""

import os

import cv2
import numpy as np
import pytest

from anpr.core.config import Settings
from anpr.infrastructure.recognition.easyocr import EasyOCRPlateRecognizer
from scripts.recognition_metrics import normalize_for_evaluation


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("ANPR_RUN_OCR_SMOKE") != "1", reason="Opt-in actual EasyOCR model test"
)
def test_english_ocr_reader_on_synthetic_crop() -> None:
    settings = Settings()
    if not settings.ocr_model_dir.is_dir():
        pytest.skip("Official EasyOCR weights are unavailable")
    image = np.full((64, 280, 3), 245, dtype=np.uint8)
    cv2.putText(
        image, "TEST234", (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (10, 10, 10), 2, cv2.LINE_AA
    )
    original = image.copy()
    reader = EasyOCRPlateRecognizer(settings.ocr_model_dir, device=settings.ocr_device)
    first = reader.recognize(image)
    second = reader.recognize(image)
    assert first is not None and second is not None
    assert normalize_for_evaluation(first.raw_text) == "TEST234"
    assert normalize_for_evaluation(second.raw_text) == "TEST234"
    assert 0.0 <= first.confidence <= 1.0
    assert np.array_equal(image, original)
