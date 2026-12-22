"""Compose the configured OCR adapter without importing unused engines."""

from __future__ import annotations

from typing import TYPE_CHECKING

from anpr.core.config import Settings

if TYPE_CHECKING:
    from anpr.infrastructure.recognition.easyocr import EasyOCRPlateRecognizer
    from anpr.infrastructure.recognition.paddleocr import PaddleOCRPlateRecognizer


def build_recognizer(
    settings: Settings, *, download_enabled: bool = False
) -> EasyOCRPlateRecognizer | PaddleOCRPlateRecognizer:
    """Initialize only the selected OCR provider."""
    if settings.ocr_provider == "paddleocr":
        from anpr.infrastructure.recognition.paddleocr import PaddleOCRPlateRecognizer

        return PaddleOCRPlateRecognizer(settings.paddle_ocr_model_dir, device=settings.ocr_device)

    from anpr.infrastructure.recognition.easyocr import EasyOCRPlateRecognizer

    return EasyOCRPlateRecognizer(
        settings.ocr_model_dir,
        device=settings.ocr_device,
        download_enabled=download_enabled,
        recognition_only=settings.ocr_provider == "easyocr_crop",
    )
