"""Exercise normalization and position-aware validation of Indian registrations."""

import pytest

from anpr.domain.exceptions import InvalidDomainDataError
from anpr.domain.registration import (
    FormatReason,
    FormatStatus,
    RegistrationFormat,
    RegistrationPolicy,
    normalize_registration,
    suggest_corrections,
    validate_registration,
)


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        (" mh-12\n AB—1234 ", "MH12AB1234"),
        ("Ind\tｍｈ １２．ＡＢ １２３４", "INDMH12．AB1234"),
        ("ＩＮＤ-ｍｈ １２.ＡＢ １２３４", "MH12AB1234"),
        ("IND 23 BH 1432 C IND", "23BH1432C"),
        ("MH 12 IND 1234", "MH12IND1234"),
        ("INDMH12AB1234", "INDMH12AB1234"),
        ("IND 1234", "IND1234"),
        ("IND", "IND"),
        ("mh 12 ßß/12", "MH12ßß/12"),
        ("  - .\n", ""),
    ],
)
def test_normalization_is_idempotent(raw: str, normalized: str) -> None:
    assert normalize_registration(raw) == normalized
    assert normalize_registration(normalized) == normalized


@pytest.mark.parametrize(
    "text", ["MH12AB1234", "DL4SDH52", "DL1ZZ8", "AR152019", "TG09AB0091", "TS09AB0091", "OD09K321"]
)
def test_state_motorcycle_commercial_and_legacy_prefix_shapes(text: str) -> None:
    result = validate_registration(text, RegistrationPolicy())
    assert result.status is FormatStatus.SUPPORTED
    assert result.format is RegistrationFormat.STATE
    assert result.state_prefix == text[:2]


@pytest.mark.parametrize("text", ["23BH0001A", "26BH9999ZZ"])
def test_bharat_supported(text: str) -> None:
    result = validate_registration(text, RegistrationPolicy())
    assert result.status is FormatStatus.SUPPORTED
    assert result.format is RegistrationFormat.BHARAT
    assert result.state_prefix is None


@pytest.mark.parametrize(
    ("text", "status", "reason"),
    [
        ("23BH0000AA", FormatStatus.INVALID, FormatReason.INVALID_SERIAL),
        ("23BH1234OI", FormatStatus.INVALID, FormatReason.INVALID_BHARAT_SUFFIX),
        ("23BH123AA", FormatStatus.UNSUPPORTED, FormatReason.UNSUPPORTED_SHAPE),
        ("XX04A1234", FormatStatus.UNSUPPORTED, FormatReason.UNKNOWN_PREFIX),
        ("DAN1234", FormatStatus.UNSUPPORTED, FormatReason.UNSUPPORTED_SHAPE),
        ("72CD3456", FormatStatus.UNSUPPORTED, FormatReason.UNSUPPORTED_SHAPE),
        ("MH12AB0000", FormatStatus.INVALID, FormatReason.INVALID_SERIAL),
        ("MH/12AB1234", FormatStatus.INVALID, FormatReason.INVALID_CHARACTERS),
        ("ABCD", FormatStatus.INVALID, FormatReason.MISSING_LETTERS_OR_DIGITS),
        ("1234", FormatStatus.INVALID, FormatReason.MISSING_LETTERS_OR_DIGITS),
        ("", FormatStatus.INVALID, FormatReason.EMPTY),
    ],
)
def test_formats_distinguish_unsupported_and_invalid(
    text: str, status: FormatStatus, reason: FormatReason
) -> None:
    result = validate_registration(text, RegistrationPolicy())
    assert (result.status, result.reason) == (status, reason)


def test_policy_can_restrict_formats_and_prefixes() -> None:
    policy = RegistrationPolicy(frozenset({"DL"}), allow_bharat=False)
    assert validate_registration("DL4SDH52", policy).status is FormatStatus.SUPPORTED
    assert validate_registration("MH12AB1234", policy).reason is FormatReason.UNKNOWN_PREFIX
    assert validate_registration("23BH1234A", policy).reason is FormatReason.BHARAT_DISABLED
    with pytest.raises(InvalidDomainDataError):
        RegistrationPolicy(frozenset({"dl"}))


@pytest.mark.parametrize("char", "OIBSZG")
def test_numeric_positions_give_only_single_character_suggestions(char: str) -> None:
    policy = RegistrationPolicy()
    original = f"23BH12{char}4A"
    matches = suggest_corrections(original, validate_registration(original, policy), policy)
    assert len(matches) == 1
    candidate = matches[0]
    assert candidate.index == 6
    assert candidate.original == char
    assert candidate.replacement in "018526"
    assert candidate.text == f"23BH12{candidate.replacement}4A"
    assert candidate.reason == "positional_ocr_ambiguity"


def test_multiple_candidates_are_kept_and_neither_is_selected() -> None:
    policy = RegistrationPolicy()
    original = "MH1A1B2"
    matches = suggest_corrections(original, validate_registration(original, policy), policy)
    assert {item.text for item in matches} == {"MH1AIB2", "MH1A182"}


@pytest.mark.parametrize(
    "original", ["MH12ABO123", "23BH1OB4A", "72CD3456", "?MH12AB1234", "X" * 100]
)
def test_no_guess_for_valid_special_unrepairable_or_overlong_text(original: str) -> None:
    policy = RegistrationPolicy()
    assert suggest_corrections(original, validate_registration(original, policy), policy) == ()
