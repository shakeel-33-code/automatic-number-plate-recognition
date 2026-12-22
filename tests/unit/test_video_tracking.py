"""Exercise deterministic one-to-one association and bounded track lifetime."""

import pytest

from anpr.application.exceptions import InvalidInputError, MediaProcessingError
from anpr.application.tracking import IoUPlateTracker, PlateTracker, TrackingPolicy
from anpr.domain.geometry import intersection_over_union
from anpr.domain.models import BoundingBox, Detection, FrameMetadata

A = Detection(BoundingBox(0, 0, 10, 10), 0.8)
B = Detection(BoundingBox(20, 0, 30, 10), 0.9)


def metadata(number: int, time: float | None) -> FrameMetadata:
    return FrameMetadata("source.mp4", number, time)


def test_iou_half_open_geometry() -> None:
    assert intersection_over_union(A.bounding_box, A.bounding_box) == 1
    assert intersection_over_union(A.bounding_box, B.bounding_box) == 0
    assert intersection_over_union(A.bounding_box, BoundingBox(5, 0, 15, 10)) == pytest.approx(
        1 / 3
    )
    assert intersection_over_union(A.bounding_box, BoundingBox(10, 0, 20, 10)) == 0


def test_multiple_detection_order_and_unique_assignment() -> None:
    tracker: PlateTracker = IoUPlateTracker(TrackingPolicy())
    start = tracker.update(metadata(1, 0), [A, B])
    assert [item.track_id for item in start.associations] == [1, 2]
    assert [item.track_id for item in tracker.update(metadata(2, 0.1), [B, A]).associations] == [
        2,
        1,
    ]
    # One track cannot receive two simultaneous detections. Tie breaks by detector order.
    update = tracker.update(metadata(3, 0.2), [A, A, B])
    assert [item.track_id for item in update.associations] == [1, 3, 2]
    assert tracker.finish() == (1, 2, 3)
    assert tracker.finish() == ()


def test_short_disappearance_and_expiry_use_media_time() -> None:
    tracker = IoUPlateTracker(TrackingPolicy(max_gap_seconds=0.5))
    assert tracker.update(metadata(1, 0), [A]).associations[0].track_id == 1
    assert tracker.update(metadata(4, 0.3), []).expired_ids == ()
    assert tracker.update(metadata(5, 0.4), [A]).associations[0].track_id == 1
    update = tracker.update(metadata(13, 1.2), [A])
    assert update.expired_ids == (1,)
    assert update.associations[0].track_id == 2


def test_fallback_raw_frame_gap_and_capacity() -> None:
    tracker = IoUPlateTracker(TrackingPolicy(max_gap_source_frames=3, max_active_tracks=1))
    tracker.update(metadata(1, None), [A])
    with pytest.raises(MediaProcessingError):
        tracker.update(metadata(2, None), [B])
    result = tracker.update(metadata(5, None), [B])
    assert result.expired_ids == (1,)
    assert result.associations[0].track_id == 2


def test_order_source_and_finished_are_checked() -> None:
    tracker = IoUPlateTracker(TrackingPolicy())
    tracker.update(metadata(2, 0.2), [A])
    with pytest.raises(InvalidInputError):
        tracker.update(metadata(2, 0.2), [])
    with pytest.raises(InvalidInputError):
        tracker.update(FrameMetadata("another.mp4", 3, 0.3), [])
    with pytest.raises(InvalidInputError):
        tracker.update(metadata(3, 0.1), [])
    tracker.finish()
    with pytest.raises(InvalidInputError):
        tracker.update(metadata(3, 0.3), [])
