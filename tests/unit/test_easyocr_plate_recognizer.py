"""Provider adapter tests using deterministic text segments without real OCR weights."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from anpr.application.exceptions import (
    InvalidInputError,
    ModelInitializationError,
    RecognitionError,
)
from anpr.application.interfaces import PlateRecognizer
from anpr.application.models import ImageArray
from anpr.infrastructure.recognition import easyocr
from anpr.infrastructure.recognition.easyocr import EasyOCRPlateRecognizer


def segment(x: int, y: int, text: str, confidence: float) -> object:
    return ([[x, y], [x + 20, y], [x + 20, y + 10], [x, y + 10]], text, confidence)


class StubReader:
    def __init__(self) -> None:
        self.predictions: list[object] = []
        self.calls = 0
        self.image: ImageArray | None = None
        self.options: dict[str, object] = {}
        self.failure: RuntimeError | None = None
        self.crop_calls = 0

    def readtext(self, image: ImageArray, **options: object) -> list[object]:
        assert torch.is_inference_mode_enabled()
        self.calls += 1
        self.image = image
        self.options = options
        if self.failure is not None:
            raise self.failure
        return self.predictions

    def recognize(self, image: ImageArray, **options: object) -> list[object]:
        self.crop_calls += 1
        assert "min_size" not in options
        return self.predictions


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> StubReader:
    stub = StubReader()
    monkeypatch.setattr(easyocr, "_create_reader", lambda *args: stub)
    return stub


def test_reader_initializes_once_and_is_reused(
    tmp_path: Path, reader: StubReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = Mock(return_value=reader)
    monkeypatch.setattr(easyocr, "_create_reader", factory)
    recognizer: PlateRecognizer = EasyOCRPlateRecognizer(tmp_path, device="cpu")
    image = np.arange(10 * 20 * 3, dtype=np.uint8).reshape(10, 20, 3)
    original = image.copy()
    reader.predictions = [segment(0, 0, "AB12", 0.8)]

    assert recognizer.recognize(image) is not None
    assert recognizer.recognize(image) is not None
    factory.assert_called_once_with(tmp_path.resolve(), "cpu", False)
    assert reader.calls == 2
    assert reader.image is image
    assert np.array_equal(image, original)
    assert reader.options["allowlist"] == "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    assert reader.options["contrast_ths"] == 0.0


def test_single_line_regions_are_ordered_left_to_right(tmp_path: Path, reader: StubReader) -> None:
    reader.predictions = [segment(40, 1, "1234", 0.5), segment(2, 0, "AB", 0.8)]
    result = EasyOCRPlateRecognizer(tmp_path, device="cpu").recognize(
        np.zeros((16, 80), dtype=np.uint8)
    )
    assert result is not None
    assert result.raw_text == "AB 1234"
    assert result.confidence == pytest.approx((2 * 0.8 + 4 * 0.5) / 6)


def test_recognition_only_uses_localized_crop_without_text_detection(
    tmp_path: Path, reader: StubReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = Mock(return_value=reader)
    monkeypatch.setattr(easyocr, "_create_reader", factory)
    reader.predictions = [segment(0, 0, "AB12", 0.2)]
    recognizer: PlateRecognizer = EasyOCRPlateRecognizer(
        tmp_path, device="cpu", recognition_only=True
    )
    assert recognizer.recognize(np.zeros((8, 16), dtype=np.uint8)) is not None
    factory.assert_called_once_with(tmp_path.resolve(), "cpu", False, recognition_only=True)
    assert reader.crop_calls == 1 and reader.calls == 0


def test_two_lines_are_read_top_to_bottom(tmp_path: Path, reader: StubReader) -> None:
    reader.predictions = [
        segment(35, 25, "34", 0.6),
        segment(10, 2, "AB12", 0.8),
        segment(4, 24, "CD", 0.7),
    ]
    result = EasyOCRPlateRecognizer(tmp_path, device="cpu").recognize(
        np.zeros((40, 80, 3), dtype=np.uint8)
    )
    assert result is not None
    assert result.raw_text == "AB12\nCD 34"
    assert result.confidence == pytest.approx((4 * 0.8 + 2 * 0.7 + 2 * 0.6) / 8)


@pytest.mark.parametrize("predictions", [[], [segment(0, 0, "  ", 0.9)]])
def test_unreadable_result_is_none(
    tmp_path: Path, reader: StubReader, predictions: list[object]
) -> None:
    reader.predictions = predictions
    assert (
        EasyOCRPlateRecognizer(tmp_path, device="cpu").recognize(np.zeros((12, 30), dtype=np.uint8))
        is None
    )


def test_low_confidence_is_preserved_for_application_retry(
    tmp_path: Path, reader: StubReader
) -> None:
    reader.predictions = [segment(0, 0, "A1", 0.1)]
    result = EasyOCRPlateRecognizer(tmp_path, device="cpu").recognize(
        np.zeros((12, 30), dtype=np.uint8)
    )
    assert result is not None and result.confidence == pytest.approx(0.1)


def test_invalid_provider_confidence_is_an_operational_failure(
    tmp_path: Path, reader: StubReader
) -> None:
    reader.predictions = [segment(0, 0, "A1", float("nan"))]
    with pytest.raises(RecognitionError, match="confidence"):
        EasyOCRPlateRecognizer(tmp_path, device="cpu").recognize(np.zeros((12, 30), dtype=np.uint8))


def test_ocr_inference_failure_preserves_cause(tmp_path: Path, reader: StubReader) -> None:
    reader.failure = RuntimeError("Test provider failure")
    with pytest.raises(RecognitionError) as error:
        EasyOCRPlateRecognizer(tmp_path, device="cpu").recognize(np.zeros((12, 30), dtype=np.uint8))
    assert error.value.__cause__ is reader.failure


def test_initialization_failure_is_chained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    failure = FileNotFoundError("Missing OCR model")
    monkeypatch.setattr(easyocr, "_create_reader", Mock(side_effect=failure))
    with pytest.raises(ModelInitializationError) as error:
        EasyOCRPlateRecognizer(tmp_path, device="cpu")
    assert error.value.__cause__ is failure


def test_invalid_image_does_not_reach_reader(tmp_path: Path, reader: StubReader) -> None:
    recognizer = EasyOCRPlateRecognizer(tmp_path, device="cpu")
    with pytest.raises(InvalidInputError):
        recognizer.recognize(np.zeros((0, 30), dtype=np.uint8))
    assert reader.calls == 0
