"""Cover the conditional smaller-scale image inference and actual crop contract."""

from collections.abc import Sequence

import numpy as np
import pytest

from anpr.application.image_processing import ImageProcessor
from anpr.application.models import Frame, ImageArray
from anpr.application.registration_decision import RecognitionDecisionPolicy
from anpr.application.registration_recognition import RegistrationRecognitionService
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult


class Detector:
    def __init__(self, result: Sequence[Detection]) -> None:
        self.result = result
        self.calls = 0

    def detect(self, image: ImageArray) -> Sequence[Detection]:
        self.calls += 1
        return self.result


class Reader:
    def __init__(self) -> None:
        self.crops: list[ImageArray] = []

    def recognize(self, image: ImageArray) -> OCRResult:
        self.crops.append(image)
        return OCRResult("MH12DE1433", 0.99)


@pytest.mark.parametrize(
    ("primary_detected", "retry_detected", "expected_attempts", "expected_count"),
    [(True, True, 1, 1), (False, True, 2, 1), (False, False, 2, 0)],
)
def test_retry_is_conditional_and_crops_original_frame(
    primary_detected: bool,
    retry_detected: bool,
    expected_attempts: int,
    expected_count: int,
) -> None:
    image = np.arange(80 * 60 * 3, dtype=np.uint8).reshape(60, 80, 3)
    original = image.copy()
    detection = Detection(BoundingBox(10, 20, 60, 40), 0.9)
    primary = Detector([detection] if primary_detected else [])
    retry = Detector([detection] if retry_detected else [])
    reader = Reader()
    recognition = RegistrationRecognitionService(reader, RecognitionDecisionPolicy(), 0.0)
    analyzed = ImageProcessor(primary, recognition, detection_retry=retry.detect).process(
        Frame(image, FrameMetadata("closeup.webp"))
    )
    assert primary.calls == 1
    assert retry.calls == expected_attempts - 1
    assert analyzed.detection_calls == expected_attempts
    assert len(analyzed.plates) == expected_count
    assert len(reader.crops) == expected_count
    if expected_count:
        assert np.array_equal(reader.crops[0], original[20:40, 10:60])
        assert analyzed.plates[0].outcome.decision.selected is not None
    assert np.array_equal(image, original)
