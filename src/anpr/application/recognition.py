"""Provider-independent conditional OCR enhancement and candidate selection."""

from dataclasses import dataclass
from time import perf_counter

from anpr.application.exceptions import InvalidInputError
from anpr.application.interfaces import ImagePreprocessor, PlateRecognizer
from anpr.application.models import ImageArray, validate_plate_image
from anpr.domain.models import OCRResult


def select_candidate(
    original: OCRResult | None, enhanced: OCRResult | None, threshold: float
) -> OCRResult | None:
    """Accept the original first, otherwise accept a qualifying enhancement retry."""
    if original is not None and original.confidence >= threshold:
        return original
    if enhanced is not None and enhanced.confidence >= threshold:
        return enhanced
    return None


@dataclass(frozen=True, slots=True, eq=False)
class RecognitionOutcome:
    """Selected result and per-attempt diagnostics for local verification."""

    result: OCRResult | None
    original_result: OCRResult | None
    enhanced_result: OCRResult | None
    enhanced_crop: ImageArray | None
    original_ocr_ms: float
    preprocessing_ms: float
    retry_ocr_ms: float

    @property
    def retried(self) -> bool:
        return self.enhanced_crop is not None

    @property
    def ocr_ms(self) -> float:
        return self.original_ocr_ms + self.retry_ocr_ms


class PlateRecognitionService:
    """Recognize the original crop first and permit one conditional enhancement retry."""

    def __init__(
        self,
        recognizer: PlateRecognizer,
        preprocessor: ImagePreprocessor,
        confidence_threshold: float,
    ) -> None:
        if isinstance(confidence_threshold, bool) or not 0.0 <= confidence_threshold <= 1.0:
            raise InvalidInputError("OCR confidence threshold must be between 0 and 1")
        self._recognizer = recognizer
        self._preprocessor = preprocessor
        self._confidence_threshold = confidence_threshold

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        """Return the accepted candidate or None after at most two attempts."""
        return self.recognize_with_details(plate_image).result

    def recognize_with_details(self, plate_image: ImageArray) -> RecognitionOutcome:
        """Preserve both raw attempts and timing without exposing concrete provider objects."""
        validate_plate_image(plate_image)
        started = perf_counter()
        original = self._recognizer.recognize(plate_image)
        original_ms = (perf_counter() - started) * 1000
        if original is not None and original.confidence >= self._confidence_threshold:
            return RecognitionOutcome(original, original, None, None, original_ms, 0.0, 0.0)

        started = perf_counter()
        enhanced_crop = self._preprocessor.preprocess(plate_image)
        validate_plate_image(enhanced_crop)
        enhancement_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        enhanced = self._recognizer.recognize(enhanced_crop)
        retry_ms = (perf_counter() - started) * 1000

        # The original was below the acceptance threshold, so only a qualifying
        # retry can become the selected result. Keep both raw attempts for evaluation.
        accepted = select_candidate(original, enhanced, self._confidence_threshold)
        return RecognitionOutcome(
            accepted, original, enhanced, enhanced_crop, original_ms, enhancement_ms, retry_ms
        )
