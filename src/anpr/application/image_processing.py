"""Image processing use case using the shared detector and registration workflow."""

from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter

from anpr.application.interfaces import PlateDetector
from anpr.application.models import Frame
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


class ImageProcessor:
    """Detect and recognize each plate in one caller-owned image."""

    def __init__(
        self, detector: PlateDetector, recognition: RegistrationRecognitionService
    ) -> None:
        self._detector = detector
        self._recognition = recognition

    def process(self, frame: Frame) -> AnalyzedImage:
        started = perf_counter()
        detections = self._detector.detect(frame.image)
        detection_ms = (perf_counter() - started) * 1000
        plates = tuple(
            ImagePlate(
                detection,
                self._recognition.recognize(frame.image, detection.bounding_box),
                datetime.now(UTC),
            )
            for detection in detections
        )
        return AnalyzedImage(frame, plates, detection_ms, (perf_counter() - started) * 1000)
