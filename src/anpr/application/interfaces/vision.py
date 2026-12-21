"""Computer vision contracts independent of concrete model providers."""

from collections.abc import Sequence
from typing import Protocol

from anpr.application.models import ImageArray
from anpr.domain.models import Detection, OCRResult


class PlateDetector(Protocol):
    """Detect plates in source frames using an initialized detection provider."""

    def detect(self, image: ImageArray) -> Sequence[Detection]:
        """Accept a non-empty uint8 BGR frame and return detections.

        Boxes use zero-based, half-open coordinates clipped to the supplied
        original frame. Confidence is in [0, 1]. An empty sequence means no plates
        were detected. Raise InvalidInputError for a malformed image and
        DetectionError for inference failures. Provider construction may raise
        ModelInitializationError. The caller owns the image. The adapter owns
        its initialized model, reuses it across calls, and preserves input pixels.
        """
        ...


class PlateRecognizer(Protocol):
    """Recognize text in a cropped plate using an initialized OCR provider."""

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        """Accept a non-empty uint8 BGR or grayscale plate image.

        Return raw recognized text with confidence in [0, 1]. Return None when
        no text can be read. Raise InvalidInputError for a malformed crop and
        RecognitionError for operational failures. Provider construction may
        raise ModelInitializationError. The caller owns the crop. The adapter
        owns its initialized model, reuses it across calls, and preserves input pixels.
        """
        ...


class ImagePreprocessor(Protocol):
    """Prepare plate crops for character recognition."""

    def preprocess(self, plate_image: ImageArray) -> ImageArray:
        """Accept a non-empty uint8 BGR or grayscale plate crop.

        Return a non-empty uint8 BGR or grayscale image suitable for OCR.
        Raise InvalidInputError for malformed input and MediaProcessingError
        if preprocessing fails. Preserve the caller-owned input pixels. The
        returned image may share storage with the input if it is unchanged.
        """
        ...
