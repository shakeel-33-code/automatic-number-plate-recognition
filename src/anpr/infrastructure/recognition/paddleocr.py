"""CPU PaddleOCR adapter for already localized plate crops."""

from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from numbers import Real
from pathlib import Path
from typing import Protocol, cast

import cv2

from anpr.application.exceptions import ModelInitializationError, RecognitionError
from anpr.application.models import ImageArray, validate_plate_image
from anpr.domain.models import OCRResult


class _Predictor(Protocol):
    def predict(self, input: ImageArray, *, batch_size: int) -> Sequence[object]: ...


def _load_predictor(model_directory: Path) -> _Predictor:
    factory = cast(Callable[..., _Predictor], import_module("paddleocr").TextRecognition)
    return factory(
        model_name="en_PP-OCRv5_mobile_rec",
        model_dir=str(model_directory),
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=4,
    )


class PaddleOCRPlateRecognizer:
    """Run one English text recognizer on one localized crop at a time."""

    device = "cpu"

    def __init__(self, model_directory: Path, *, device: str = "cpu") -> None:
        if device not in {"cpu", "auto"}:
            raise ModelInitializationError("The PaddleOCR adapter supports CPU execution")
        if not model_directory.is_dir():
            raise ModelInitializationError("The local PaddleOCR recognition model is missing")
        try:
            self._predictor = _load_predictor(model_directory.resolve())
        except ModuleNotFoundError as exc:
            raise ModelInitializationError(
                "PaddleOCR dependencies are unavailable. Use the isolated PaddleOCR interpreter."
            ) from exc
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            raise ModelInitializationError(
                "Could not initialize the local PaddleOCR model in the optional environment"
            ) from exc

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        """Return raw text and score. The application owns acceptance thresholds."""
        validate_plate_image(plate_image)
        try:
            image = plate_image
            if image.ndim == 2:
                image = cast(ImageArray, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
            predictions = self._predictor.predict(image, batch_size=1)
        except (RuntimeError, ValueError, OSError, cv2.error) as exc:
            raise RecognitionError("PaddleOCR plate recognition failed") from exc
        if not predictions:
            return None
        if len(predictions) != 1 or not isinstance(predictions[0], Mapping):
            raise RecognitionError("PaddleOCR returned an unexpected recognition result")
        text = predictions[0].get("rec_text")
        score = predictions[0].get("rec_score")
        if not isinstance(text, str):
            raise RecognitionError("PaddleOCR returned an invalid text value")
        if not text.strip():
            return None
        if isinstance(score, bool) or not isinstance(score, Real):
            raise RecognitionError("PaddleOCR returned an invalid confidence value")
        confidence = float(score)
        if not 0.0 <= confidence <= 1.0:
            raise RecognitionError("PaddleOCR returned an invalid confidence value")
        return OCRResult(text, confidence)
