"""Configurable, conservative OpenCV plate enhancement."""

from typing import cast

import cv2

from anpr.application.exceptions import InvalidInputError, MediaProcessingError
from anpr.application.models import ImageArray, validate_plate_image


class OpenCVPlatePreprocessor:
    """Resize with preserved aspect ratio and apply only enabled enhancements."""

    def __init__(
        self,
        *,
        target_height: int,
        max_width: int,
        grayscale: bool = True,
        clahe: bool = False,
        denoise: bool = False,
        sharpen: bool = False,
        adaptive_threshold: bool = False,
    ) -> None:
        if (
            type(target_height) is not int
            or type(max_width) is not int
            or min(target_height, max_width) < 1
        ):
            raise InvalidInputError("preprocessing size limits must be positive integers")
        self._target_height = target_height
        self._max_width = max_width
        self._grayscale = grayscale or clahe or adaptive_threshold
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
        self._denoise = denoise
        self._sharpen = sharpen
        self._adaptive_threshold = adaptive_threshold

    def preprocess(self, plate_image: ImageArray) -> ImageArray:
        """Enhance a plate without mutating the caller-owned crop."""
        validate_plate_image(plate_image)
        try:
            enhanced = self._resize(plate_image)
            if self._grayscale and enhanced.ndim == 3:
                enhanced = cast(ImageArray, cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY))
            if self._clahe is not None:
                enhanced = cast(ImageArray, self._clahe.apply(enhanced))
            if self._denoise:
                enhanced = cast(ImageArray, cv2.medianBlur(enhanced, 3))
            if self._sharpen:
                blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
                enhanced = cast(ImageArray, cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0))
            if self._adaptive_threshold:
                block_size = min(31, min(enhanced.shape[:2]))
                if block_size % 2 == 0:
                    block_size -= 1
                if block_size < 3:
                    raise MediaProcessingError("plate crop is too small for adaptive thresholding")
                enhanced = cast(
                    ImageArray,
                    cv2.adaptiveThreshold(
                        enhanced,
                        255,
                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY,
                        block_size,
                        5,
                    ),
                )
        except cv2.error as exc:
            raise MediaProcessingError("OpenCV plate preprocessing failed") from exc

        validate_plate_image(enhanced)
        return enhanced

    def _resize(self, image: ImageArray) -> ImageArray:
        height, width = image.shape[:2]
        scale = min(self._target_height / height, self._max_width / width)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        if (resized_width, resized_height) == (width, height):
            return image
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        return cast(
            ImageArray,
            cv2.resize(image, (resized_width, resized_height), interpolation=interpolation),
        )
