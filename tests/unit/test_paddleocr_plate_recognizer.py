"""Validate PaddleOCR conversion and the provider contract using a fake predictor."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from anpr.application.exceptions import (
    InvalidInputError,
    ModelInitializationError,
    RecognitionError,
)
from anpr.application.interfaces import PlateRecognizer
from anpr.application.models import ImageArray
from anpr.core.config import Settings
from anpr.domain.models import OCRResult
from anpr.infrastructure.recognition import easyocr, paddleocr
from anpr.infrastructure.recognition.factory import build_recognizer
from anpr.infrastructure.recognition.paddleocr import PaddleOCRPlateRecognizer


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    predictor = Mock()
    factory = Mock(return_value=predictor)
    monkeypatch.setattr(paddleocr, "_load_predictor", factory)
    return predictor, factory


def test_configured_provider_preserves_raw_text_and_reuses_predictor(
    tmp_path: Path, fake: tuple[Mock, Mock]
) -> None:
    predictor, factory = fake
    predictor.predict.return_value = [{"rec_text": "Ab 012", "rec_score": np.float32(0.125)}]
    settings = Settings(_env_file=None, ocr_provider="paddleocr", paddle_ocr_model_dir=tmp_path)
    recognizer: PlateRecognizer = build_recognizer(settings)
    image = np.zeros((8, 16, 3), dtype=np.uint8)
    assert recognizer.recognize(image) == OCRResult("Ab 012", 0.125)
    assert recognizer.recognize(image) == OCRResult("Ab 012", 0.125)
    factory.assert_called_once_with(tmp_path.resolve())
    assert predictor.predict.call_args.args[0] is image
    assert predictor.predict.call_args.kwargs == {"batch_size": 1}


def test_grayscale_reads_as_bgr(tmp_path: Path, fake: tuple[Mock, Mock]) -> None:
    predictor, _ = fake
    predictor.predict.return_value = []
    image = np.arange(32, dtype=np.uint8).reshape(4, 8)
    saved = image.copy()
    assert PaddleOCRPlateRecognizer(tmp_path).recognize(image) is None
    passed: ImageArray = predictor.predict.call_args.args[0]
    assert passed.shape == (4, 8, 3)
    assert np.array_equal(passed[:, :, 0], image) and np.array_equal(image, saved)


@pytest.mark.parametrize("payload", [[{"rec_text": " "}], []])
def test_no_text_returns_none(tmp_path: Path, fake: tuple[Mock, Mock], payload: object) -> None:
    fake[0].predict.return_value = payload
    assert PaddleOCRPlateRecognizer(tmp_path).recognize(np.zeros((6, 6), dtype=np.uint8)) is None


@pytest.mark.parametrize(
    "payload", [[{}], [{"rec_text": "A", "rec_score": float("nan")}], [1], [1, 2]]
)
def test_invalid_provider_results_are_errors(
    tmp_path: Path, fake: tuple[Mock, Mock], payload: object
) -> None:
    fake[0].predict.return_value = payload
    with pytest.raises(RecognitionError):
        PaddleOCRPlateRecognizer(tmp_path).recognize(np.zeros((6, 6), dtype=np.uint8))


def test_invalid_input_never_reaches_provider(tmp_path: Path, fake: tuple[Mock, Mock]) -> None:
    with pytest.raises(InvalidInputError):
        PaddleOCRPlateRecognizer(tmp_path).recognize(np.zeros((0, 0), dtype=np.uint8))
    fake[0].predict.assert_not_called()


def test_inference_and_initialization_errors_keep_cause(
    tmp_path: Path, fake: tuple[Mock, Mock]
) -> None:
    predictor, factory = fake
    recognizer = PaddleOCRPlateRecognizer(tmp_path)
    failure = RuntimeError("provider failed")
    predictor.predict.side_effect = failure
    with pytest.raises(RecognitionError) as inference:
        recognizer.recognize(np.zeros((6, 6), dtype=np.uint8))
    assert inference.value.__cause__ is failure
    factory.side_effect = failure
    with pytest.raises(ModelInitializationError) as initialization:
        PaddleOCRPlateRecognizer(tmp_path)
    assert initialization.value.__cause__ is failure


def test_missing_model_is_an_initialization_error(tmp_path: Path) -> None:
    with pytest.raises(ModelInitializationError, match="missing"):
        PaddleOCRPlateRecognizer(tmp_path / "missing")


def test_missing_paddle_dependency_does_not_initialize_easyocr(
    tmp_path: Path, fake: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, factory = fake
    failure = ModuleNotFoundError("paddleocr")
    factory.side_effect = failure
    alternative = Mock()
    monkeypatch.setattr(easyocr, "EasyOCRPlateRecognizer", alternative)
    settings = Settings(_env_file=None, paddle_ocr_model_dir=tmp_path)
    with pytest.raises(ModelInitializationError, match="isolated PaddleOCR interpreter") as error:
        build_recognizer(settings)
    assert error.value.__cause__ is failure
    alternative.assert_not_called()
