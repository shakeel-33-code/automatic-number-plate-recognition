"""Evaluation-only text comparison and reference plate matching."""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase, digits

from anpr.application.recognition import RecognitionOutcome
from anpr.domain.models import BoundingBox, Detection, OCRResult
from scripts.evaluation_metrics import intersection_over_union


def normalize_for_evaluation(text: str | None) -> str:
    """Remove separators and case differences for scoring only."""
    return "".join(char for char in (text or "").upper() if char in ascii_uppercase + digits)


def edit_distance(reference: str, prediction: str) -> int:
    """Return Levenshtein distance, including insertions, deletions and substitutions."""
    previous = list(range(len(prediction) + 1))
    for index, reference_char in enumerate(reference, start=1):
        current = [index]
        for column, predicted_char in enumerate(prediction, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[-1] + 1,
                    previous[column - 1] + (reference_char != predicted_char),
                )
            )
        previous = current
    return previous[-1]


def load_reference_texts(dataset: Path) -> dict[str, str]:
    """Read reference strings locally for scoring, never for candidate selection."""
    results: dict[str, str] = {}
    with (dataset / "labels" / "plates.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name, text = row["filename"], row["plate_text"]
            if name in results or not normalize_for_evaluation(text):
                raise ValueError("Invalid or duplicate evaluation reference")
            results[name] = text
    return results


def matched_prediction_index(detections: Sequence[Detection], truth: BoundingBox) -> int | None:
    """Choose one IoU-matched prediction by detection confidence, independent of OCR."""
    ordered = sorted(
        range(len(detections)), key=lambda index: detections[index].confidence, reverse=True
    )
    return next(
        (
            index
            for index in ordered
            if intersection_over_union(detections[index].bounding_box, truth) >= 0.50
        ),
        None,
    )


def recognition_status(outcome: RecognitionOutcome | None, reference: str | None = None) -> str:
    """Describe the outcome for local verification and labelled evaluation."""
    if outcome is None:
        return "missed_detection"
    if outcome.result is None:
        if outcome.original_result is None and outcome.enhanced_result is None:
            return "unreadable"
        return "below_confidence"
    if reference is None:
        return "recognized"
    if normalize_for_evaluation(outcome.result.raw_text) == normalize_for_evaluation(reference):
        return "exact"
    return "incorrect"


@dataclass(frozen=True, slots=True)
class RecognitionMetrics:
    total_reference_plates: int
    matched_reference_plates: int
    recognized_plates: int
    unreadable_plates: int
    missed_detection_plates: int
    exact_matches: int
    incorrect_predictions: int
    exact_match_accuracy: float
    exact_match_given_detection: float | None
    character_errors: int
    reference_characters: int
    character_error_rate: float


def evaluate_recognition(
    references: Mapping[str, str], predictions: Mapping[str, OCRResult | None]
) -> RecognitionMetrics:
    """Score every reference, including detector misses and unreadable crops."""
    if not references or not predictions.keys() <= references.keys():
        raise ValueError("Predictions must refer to a non-empty reference collection")
    recognized = exact = errors = reference_characters = 0
    for name, text in references.items():
        truth = normalize_for_evaluation(text)
        if not truth:
            raise ValueError("Reference registration is empty after evaluation normalization")
        result = predictions.get(name)
        predicted = normalize_for_evaluation(result.raw_text if result is not None else None)
        recognized += bool(predicted)
        exact += predicted == truth
        errors += edit_distance(truth, predicted)
        reference_characters += len(truth)
    return RecognitionMetrics(
        total_reference_plates=len(references),
        matched_reference_plates=len(predictions),
        recognized_plates=recognized,
        unreadable_plates=len(predictions) - recognized,
        missed_detection_plates=len(references) - len(predictions),
        exact_matches=exact,
        incorrect_predictions=recognized - exact,
        exact_match_accuracy=exact / len(references),
        exact_match_given_detection=exact / len(predictions) if predictions else None,
        character_errors=errors,
        reference_characters=reference_characters,
        character_error_rate=errors / reference_characters,
    )
