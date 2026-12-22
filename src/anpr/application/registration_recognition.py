"""Coordinate a bounded crop retry and the registration decision for one detection."""

from dataclasses import dataclass
from time import perf_counter

from anpr.application.interfaces import PlateRecognizer
from anpr.application.models import ImageArray
from anpr.application.plate_extraction import plate_crop_bounds
from anpr.application.registration_decision import (
    RecognitionDecisionPolicy,
    RegistrationAttempt,
    RegistrationDecision,
)
from anpr.domain.models import BoundingBox


@dataclass(frozen=True, slots=True)
class CropPadding:
    """Padding per side as fractions of the detector box width and height."""

    horizontal: float
    vertical: float


@dataclass(frozen=True, slots=True)
class TimedRegistrationAttempt:
    """One attempt with timings split by crop extraction and OCR."""

    attempt: RegistrationAttempt | None
    extraction_ms: float
    ocr_ms: float


@dataclass(frozen=True, slots=True)
class RegistrationOutcome:
    """Decision and timings for the original and optional alternative crop."""

    decision: RegistrationDecision
    initial: TimedRegistrationAttempt
    refinement: TimedRegistrationAttempt | None


class RegistrationRecognitionService:
    """Use one initialized recognizer for an initial crop and at most one distinct retry."""

    def __init__(
        self,
        recognizer: PlateRecognizer,
        policy: RecognitionDecisionPolicy,
        padding: float,
        refinement: CropPadding | None = None,
    ) -> None:
        self._recognizer = recognizer
        self._policy = policy
        self._padding = padding
        self._refinement = refinement

    def recognize(self, image: ImageArray, box: BoundingBox) -> RegistrationOutcome:
        """Process a detector box using original-frame pixels, without reference data."""
        started = perf_counter()
        bounds = plate_crop_bounds(image, box, self._padding)
        primary = self._recognize(image, bounds, started)
        refinement = self.refine(image, box, primary.attempt)
        decision = self._policy.decide(primary.attempt, refinement.attempt if refinement else None)
        return RegistrationOutcome(decision, primary, refinement)

    def refine(
        self, image: ImageArray, box: BoundingBox, primary: RegistrationAttempt | None
    ) -> TimedRegistrationAttempt | None:
        """Retry weak evidence using one distinct crop. A cached primary read is allowed."""
        padding = self._refinement
        if padding is None or not self._policy.needs_refinement(primary):
            return None
        started = perf_counter()
        bounds = plate_crop_bounds(
            image, box, padding.horizontal, vertical_padding=padding.vertical
        )
        if bounds == plate_crop_bounds(image, box, self._padding):
            return None
        return self._recognize(image, bounds, started)

    def _recognize(
        self, image: ImageArray, bounds: BoundingBox, started: float
    ) -> TimedRegistrationAttempt:
        crop = image[bounds.y1 : bounds.y2, bounds.x1 : bounds.x2]
        now = perf_counter()
        result = self._recognizer.recognize(crop)
        finished = perf_counter()
        return TimedRegistrationAttempt(
            self._policy.assess(result), (now - started) * 1000, (finished - now) * 1000
        )
