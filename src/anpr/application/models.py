"""Image and frame data contracts at the application boundary."""

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from anpr.application.exceptions import InvalidInputError
from anpr.domain.models import FrameMetadata

# Images use uint8 pixels. Frames are H x W x 3 BGR; plate crops may also be H x W grayscale.
ImageArray: TypeAlias = NDArray[np.uint8]


def validate_bgr_image(image: ImageArray) -> None:
    """Validate a non-empty uint8 BGR image at the application boundary."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise InvalidInputError("frame must be a non-empty uint8 BGR image")


def validate_plate_image(image: ImageArray) -> None:
    """Validate a non-empty grayscale or BGR uint8 plate image."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.size == 0
        or image.ndim not in (2, 3)
        or (image.ndim == 3 and image.shape[2] != 3)
    ):
        raise InvalidInputError("plate crop must be a non-empty uint8 grayscale or BGR image")


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """A non-empty BGR image and its source metadata.

    The image remains a mutable NumPy array owned by the caller. Components
    receiving the frame must treat its pixels as read-only. Frame equality uses
    object identity because comparing NumPy arrays requires explicit pixel comparison.
    """

    image: ImageArray
    metadata: FrameMetadata

    def __post_init__(self) -> None:
        validate_bgr_image(self.image)
        if not isinstance(self.metadata, FrameMetadata):
            raise InvalidInputError("frame requires FrameMetadata")
