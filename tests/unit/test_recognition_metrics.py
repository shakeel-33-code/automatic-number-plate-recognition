"""Tests for evaluation-only text normalization and complete scoring denominators."""

import pytest

from anpr.application.recognition import RecognitionOutcome
from anpr.domain.models import BoundingBox, Detection, OCRResult
from scripts.recognition_metrics import (
    edit_distance,
    evaluate_recognition,
    matched_prediction_index,
    normalize_for_evaluation,
    recognition_status,
)


def test_normalization_preserves_ambiguous_characters() -> None:
    assert normalize_for_evaluation(" ab-0o\n1I b8 s5 ") == "AB0O1IB8S5"


@pytest.mark.parametrize(
    ("reference", "prediction", "distance"),
    [
        ("AB12", "AB12", 0),
        ("AB12", "AB13", 1),
        ("AB12", "AB1", 1),
        ("AB12", "AB123", 1),
        ("AB12", "", 4),
    ],
)
def test_edit_distance(reference: str, prediction: str, distance: int) -> None:
    assert edit_distance(reference, prediction) == distance


def test_metrics_include_missed_and_unreadable_reference_plates() -> None:
    references = {"a": "AB12", "b": "CD34", "c": "EF56", "d": "GH78"}
    results = {"a": OCRResult("AB12", 0.9), "b": OCRResult("CD35", 0.8), "c": None}
    metrics = evaluate_recognition(references, results)
    assert metrics.total_reference_plates == 4
    assert metrics.matched_reference_plates == 3
    assert metrics.recognized_plates == 2
    assert (
        metrics.exact_matches
        == metrics.incorrect_predictions
        == metrics.unreadable_plates
        == metrics.missed_detection_plates
        == 1
    )
    assert metrics.exact_match_accuracy == 0.25
    assert metrics.exact_match_given_detection == pytest.approx(1 / 3)
    assert metrics.character_errors == 9 and metrics.reference_characters == 16
    assert metrics.character_error_rate == pytest.approx(9 / 16)


def test_detection_matching_uses_box_and_detection_confidence() -> None:
    truth = BoundingBox(0, 0, 10, 10)
    detections = [
        Detection(BoundingBox(20, 20, 30, 30), 0.99),
        Detection(truth, 0.7),
        Detection(truth, 0.8),
    ]
    assert matched_prediction_index(detections, truth) == 2


def test_status_distinguishes_detection_misses_and_ocr_failures() -> None:
    weak = OCRResult("AB1", 0.3)
    no_text = RecognitionOutcome(None, None, None, None, 0.0, 0.0, 0.0)
    low_score = RecognitionOutcome(None, weak, None, None, 0.0, 0.0, 0.0)

    assert recognition_status(None, "AB12") == "missed_detection"
    assert recognition_status(no_text, "AB12") == "unreadable"
    assert recognition_status(low_score, "AB12") == "below_confidence"
