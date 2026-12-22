"""Original-frame plate extraction with bounded, half-open crop geometry."""

from math import ceil

from anpr.application.exceptions import InvalidInputError
from anpr.application.models import ImageArray, validate_bgr_image
from anpr.domain.models import BoundingBox


def extract_plate(image: ImageArray, bounding_box: BoundingBox, padding: float) -> ImageArray:
    """Return a view of the clipped original frame with padding per box side."""
    validate_bgr_image(image)
    if not isinstance(bounding_box, BoundingBox):
        raise InvalidInputError("plate extraction requires a BoundingBox")
    if isinstance(padding, bool) or not 0.0 <= padding <= 1.0:
        raise InvalidInputError("plate crop padding must be between 0 and 1")

    height, width = image.shape[:2]
    if bounding_box.x1 >= width or bounding_box.y1 >= height:
        raise InvalidInputError("plate bounding box is outside the original frame")

    pad_x = ceil(bounding_box.width * padding)
    pad_y = ceil(bounding_box.height * padding)
    left = max(0, bounding_box.x1 - pad_x)
    top = max(0, bounding_box.y1 - pad_y)
    right = min(width, bounding_box.x2 + pad_x)
    bottom = min(height, bounding_box.y2 + pad_y)
    if right <= left or bottom <= top:
        raise InvalidInputError("plate bounding box produced an empty crop")
    return image[top:bottom, left:right]
