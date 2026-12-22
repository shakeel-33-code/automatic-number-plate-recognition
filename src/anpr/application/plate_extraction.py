"""Original-frame plate extraction with bounded, half-open crop geometry."""

from math import ceil

from anpr.application.exceptions import InvalidInputError
from anpr.application.models import ImageArray, validate_bgr_image
from anpr.domain.models import BoundingBox


def plate_crop_bounds(
    image: ImageArray,
    bounding_box: BoundingBox,
    padding: float,
    *,
    vertical_padding: float | None = None,
) -> BoundingBox:
    """Return the clipped, half-open bounds for independent side and top/bottom padding."""
    validate_bgr_image(image)
    if not isinstance(bounding_box, BoundingBox):
        raise InvalidInputError("plate extraction requires a BoundingBox")
    vertical = padding if vertical_padding is None else vertical_padding
    if any(isinstance(value, bool) or not 0.0 <= value <= 1.0 for value in (padding, vertical)):
        raise InvalidInputError("plate crop padding must be between 0 and 1")

    height, width = image.shape[:2]
    if bounding_box.x1 >= width or bounding_box.y1 >= height:
        raise InvalidInputError("plate bounding box is outside the original frame")

    pad_x = ceil(bounding_box.width * padding)
    pad_y = ceil(bounding_box.height * vertical)
    left = max(0, bounding_box.x1 - pad_x)
    top = max(0, bounding_box.y1 - pad_y)
    right = min(width, bounding_box.x2 + pad_x)
    bottom = min(height, bounding_box.y2 + pad_y)
    if right <= left or bottom <= top:
        raise InvalidInputError("plate bounding box produced an empty crop")
    return BoundingBox(left, top, right, bottom)


def extract_plate(
    image: ImageArray,
    bounding_box: BoundingBox,
    padding: float,
    *,
    vertical_padding: float | None = None,
) -> ImageArray:
    """Return a view of the clipped original frame with padding per box side."""
    bounds = plate_crop_bounds(image, bounding_box, padding, vertical_padding=vertical_padding)
    return image[bounds.y1 : bounds.y2, bounds.x1 : bounds.x2]
