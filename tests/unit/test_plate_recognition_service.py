"""Conditional enhancement and candidate acceptance tests without model providers."""

import numpy as np
import pytest

from anpr.application.exceptions import MediaProcessingError, RecognitionError
from anpr.application.interfaces import PlateRecognizer
from anpr.application.models import ImageArray
from anpr.application.recognition import PlateRecognitionService, select_candidate
from anpr.domain.models import OCRResult


class StubRecognizer:
    def __init__(self, responses: list[OCRResult | None]) -> None:
        self.responses = responses
        self.inputs: list[ImageArray] = []

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        self.inputs.append(plate_image)
        return self.responses.pop(0)


class StubPreprocessor:
    def __init__(self) -> None:
        self.calls = 0
        self.enhanced = np.zeros((30, 60), dtype=np.uint8)

    def preprocess(self, plate_image: ImageArray) -> ImageArray:
        self.calls += 1
        return self.enhanced


@pytest.fixture
def plate() -> ImageArray:
    return np.ones((15, 30, 3), dtype=np.uint8)


def test_original_acceptable_result_skips_enhancement(plate: ImageArray) -> None:
    result = OCRResult("AB12", 0.5)
    reader = StubRecognizer([result])
    preprocessor = StubPreprocessor()
    service: PlateRecognizer = PlateRecognitionService(reader, preprocessor, 0.5)
    assert service.recognize(plate) is result
    assert preprocessor.calls == 0
    assert len(reader.inputs) == 1


@pytest.mark.parametrize("original", [None, OCRResult("AB1", 0.2)])
def test_missing_or_low_confidence_result_has_one_retry(
    plate: ImageArray, original: OCRResult | None
) -> None:
    enhanced_result = OCRResult("AB12", 0.8)
    reader = StubRecognizer([original, enhanced_result])
    preprocessor = StubPreprocessor()
    outcome = PlateRecognitionService(reader, preprocessor, 0.5).recognize_with_details(plate)
    assert outcome.result is enhanced_result
    assert outcome.original_result is original
    assert outcome.enhanced_result is enhanced_result
    assert outcome.enhanced_crop is preprocessor.enhanced
    assert outcome.retried
    assert preprocessor.calls == 1
    assert len(reader.inputs) == 2
    assert reader.inputs[0] is plate and reader.inputs[1] is preprocessor.enhanced


def test_two_low_confidence_results_are_unaccepted(plate: ImageArray) -> None:
    original, enhanced = OCRResult("AB1", 0.2), OCRResult("AB12", 0.49)
    reader = StubRecognizer([original, enhanced])
    outcome = PlateRecognitionService(reader, StubPreprocessor(), 0.5).recognize_with_details(plate)
    assert outcome.result is None
    assert outcome.original_result is original and outcome.enhanced_result is enhanced
    assert len(reader.inputs) == 2


def test_candidate_selection_prefers_accepted_original() -> None:
    original, enhanced = OCRResult("AB1", 0.6), OCRResult("AB12", 0.9)
    assert select_candidate(original, enhanced, 0.5) is original


def test_recognizer_failure_is_not_treated_as_unreadable(plate: ImageArray) -> None:
    class FailingRecognizer:
        def recognize(self, plate_image: ImageArray) -> OCRResult | None:
            raise RecognitionError("test failure")

    preprocessor = StubPreprocessor()
    with pytest.raises(RecognitionError, match="test failure"):
        PlateRecognitionService(FailingRecognizer(), preprocessor, 0.5).recognize(plate)
    assert preprocessor.calls == 0


def test_preprocessing_failure_propagates(plate: ImageArray) -> None:
    class FailingPreprocessor:
        def preprocess(self, plate_image: ImageArray) -> ImageArray:
            raise MediaProcessingError("enhancement failed")

    reader = StubRecognizer([None])
    with pytest.raises(MediaProcessingError, match="enhancement failed"):
        PlateRecognitionService(reader, FailingPreprocessor(), 0.5).recognize(plate)
    assert len(reader.inputs) == 1
