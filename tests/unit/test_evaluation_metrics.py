"""Tests for the evaluation-only coordinate and matching policies."""

import numpy as np
import pytest

from anpr.domain.models import BoundingBox, Detection
from scripts.evaluation_media import reconstruct_repeat_frame
from scripts.evaluation_metrics import (
    ImageLabel,
    PredictionRecord,
    evaluate_records,
    intersection_over_union,
    match_detections,
    simulate_empty_detection_retry,
)


def test_voc_coordinate_conversion_and_full_image_bounds() -> None:
    label = ImageLabel("sample.jpg", 100, 80, (1, 1, 100, 80), "")
    assert label.box() == BoundingBox(0, 0, 100, 80)
    assert label.box(one_based_inclusive=False) == BoundingBox(1, 1, 100, 80)


def test_iou_partial_and_non_overlapping_boxes() -> None:
    first = BoundingBox(0, 0, 10, 10)
    assert intersection_over_union(first, first) == 1.0
    assert intersection_over_union(first, BoundingBox(10, 0, 20, 10)) == 0.0
    assert intersection_over_union(first, BoundingBox(5, 0, 10, 10)) == 0.5


def test_one_to_one_matching_counts_duplicate_as_false_positive() -> None:
    truth = BoundingBox(0, 0, 10, 10)
    detections = [Detection(truth, 0.8), Detection(truth, 0.7)]
    result = match_detections(detections, [truth])
    assert (result.tp, result.fp, result.fn) == (1, 1, 0)


def test_incorrect_detection_counts_as_false_positive_and_false_negative() -> None:
    result = match_detections(
        [Detection(BoundingBox(15, 15, 20, 20), 0.9)], [BoundingBox(0, 0, 10, 10)]
    )
    assert (result.tp, result.fp, result.fn) == (0, 1, 1)


def test_iou_at_threshold_is_a_match() -> None:
    result = match_detections(
        [Detection(BoundingBox(0, 0, 5, 10), 0.9)], [BoundingBox(0, 0, 10, 10)]
    )
    assert result.matched_ious == (0.5,)


def test_coverage_and_recall_are_distinct() -> None:
    labels = {
        "a.jpg": ImageLabel("a.jpg", 20, 20, (1, 1, 10, 10), ""),
        "b.jpg": ImageLabel("b.jpg", 20, 20, (1, 1, 10, 10), ""),
    }
    records = [
        PredictionRecord("a.jpg", (Detection(BoundingBox(0, 0, 10, 10), 0.9),), 10.0),
        PredictionRecord("b.jpg", (Detection(BoundingBox(15, 15, 20, 20), 0.9),), 20.0),
    ]
    result = evaluate_records(records, labels, threshold=0.5)
    assert result.image_coverage == 1.0
    assert result.recall == result.precision == result.f1 == 0.5
    assert result.mean_matched_iou == 1.0
    assert result.mean_detection_ms == 15.0
    assert result.detector_fps == pytest.approx(2000 / 30)


def test_cached_threshold_excludes_equal_and_lower_scores() -> None:
    box = BoundingBox(0, 0, 2, 2)
    record = PredictionRecord(
        "a.jpg", (Detection(box, 0.5), Detection(box, 0.49), Detection(box, 0.51)), 1.0
    )
    assert record.at_threshold(0.5) == (Detection(box, 0.51),)


def test_repeat_slide_preserves_aspect_ratio_and_transforms_reference_box() -> None:
    image = np.full((100, 200, 3), 80, dtype=np.uint8)
    original = image.copy()
    slide, truth = reconstruct_repeat_frame(image, BoundingBox(10, 20, 100, 60))

    assert slide.shape == (480, 640, 3)
    assert truth == BoundingBox(32, 144, 320, 272)
    assert np.array_equal(image, original)
    assert np.all(slide[:80] == 0)
    assert np.all(slide[80:400] == 80)


def test_retry_simulation_charges_only_empty_primary_results() -> None:
    detection = Detection(BoundingBox(0, 0, 10, 10), 0.8)
    primary = [PredictionRecord("a.jpg", (detection,), 10.0), PredictionRecord("b.jpg", (), 10.0)]
    retry = [PredictionRecord("a.jpg", (), 20.0), PredictionRecord("b.jpg", (detection,), 20.0)]
    combined = simulate_empty_detection_retry(
        primary, retry, primary_threshold=0.25, retry_threshold=0.5
    )
    assert combined == [
        PredictionRecord("a.jpg", (detection,), 10.0),
        PredictionRecord("b.jpg", (detection,), 30.0),
    ]
