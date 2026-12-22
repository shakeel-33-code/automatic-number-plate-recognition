"""Geometry shared by tracking and offline evaluation."""

from anpr.domain.models import BoundingBox


def intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    """Compute IoU using zero-based, half-open rectangle areas."""
    width = max(0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0, min(first.y2, second.y2) - max(first.y1, second.y1))
    overlap = width * height
    union = first.width * first.height + second.width * second.height - overlap
    return overlap / union
