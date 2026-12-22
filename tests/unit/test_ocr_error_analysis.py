"""Check alignment, threshold acceptance and failure accounting."""

import pytest

from scripts.ocr_error_analysis import align, errors_for, score
from scripts.recognition_metrics import edit_distance


@pytest.mark.parametrize(
    ("truth", "text"), [("AB08", "ABI8"), ("ABC", "A"), ("", "X"), ("AB", "BA")]
)
def test_alignment_agrees_with_levenshtein(truth: str, text: str) -> None:
    pairs = align(truth, text)
    assert "".join(a for a, _ in pairs) == truth
    assert "".join(b for _, b in pairs) == text
    assert sum(a != b for a, b in pairs) == edit_distance(truth, text)


def test_threshold_and_missing_crop_keep_total_reference_denominator() -> None:
    examples = [
        ("AB12", {"raw_text": "AB 12", "confidence": 0.7}),
        ("XY", None),
        ("A", {"raw_text": "B", "confidence": 0.2}),
    ]
    result = score(examples, 0.7)
    assert (result["accepted"], result["correct"], result["rejected"]) == (1, 1, 2)
    assert result["exact_recall"] == pytest.approx(1 / 3)
    assert result["cer"] == pytest.approx(3 / 7)


def test_error_analysis_counts_ambiguous_substitution_and_reordered_segments() -> None:
    _, errors = errors_for([("A0", {"raw_text": "AO"}), ("AB12", {"raw_text": "12 AB"})])
    assert errors["0_to_O"] == 1
    assert errors["exact_if_segments_reordered"] == 1
