"""Image processing use case using the shared detector and registration workflow."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter

from anpr.application.interfaces import PlateDetector
from anpr.application.models import Frame, ImageArray
from anpr.application.registration_recognition import (
    RegistrationOutcome,
    RegistrationRecognitionService,
)
from anpr.domain.models import Detection


@dataclass(frozen=True, slots=True)
class ImagePlate:
    detection: Detection
    outcome: RegistrationOutcome
    processed_at_utc: datetime


@dataclass(frozen=True, slots=True, eq=False)
class AnalyzedImage:
    frame: Frame
    plates: tuple[ImagePlate, ...]
    detection_ms: float
    processing_ms: float
    detection_calls: int = 1


class ImageProcessor:
    """Detect and recognize each plate in one caller-owned image."""

    def __init__(
        self,
        detector: PlateDetector,
        recognition: RegistrationRecognitionService,
        *,
        detection_retry: Callable[[ImageArray], Sequence[Detection]] | None = None,
    ) -> None:
        self._detector = detector
        self._recognition = recognition
        self._detection_retry = detection_retry

    def process(self, frame: Frame) -> AnalyzedImage:
        started = perf_counter()
        detections = self._detector.detect(frame.image)
        detection_calls = 1
        if not detections and self._detection_retry is not None:
            detections = self._detection_retry(frame.image)
            detection_calls += 1
        detection_ms = (perf_counter() - started) * 1000
        plates = tuple(
            ImagePlate(
                detection,
                self._recognition.recognize(frame.image, detection.bounding_box),
                datetime.now(UTC),
            )
            for detection in detections
        )
        return AnalyzedImage(
            frame, plates, detection_ms, (perf_counter() - started) * 1000, detection_calls
        )
