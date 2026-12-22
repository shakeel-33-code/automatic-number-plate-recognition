"""Normalization, supported Indian registration formats, and OCR review suggestions."""

import re
from dataclasses import dataclass
from enum import StrEnum
from string import ascii_uppercase, digits

from anpr.domain.exceptions import InvalidDomainDataError

# Conventional prefixes, including commonly encountered legacy codes.
INDIAN_PREFIXES = frozenset(
    [
        "AN",
        "AP",
        "AR",
        "AS",
        "BR",
        "CG",
        "CH",
        "DD",
        "DL",
        "DN",
        "GA",
        "GJ",
        "HP",
        "HR",
        "JH",
        "JK",
        "KA",
        "KL",
        "LA",
        "LD",
        "MH",
        "ML",
        "MN",
        "MP",
        "MZ",
        "NL",
        "OD",
        "OR",
        "PB",
        "PY",
        "RJ",
        "SK",
        "TG",
        "TN",
        "TR",
        "TS",
        "UA",
        "UK",
        "UP",
        "WB",
    ]
)
_STATE = re.compile(r"([A-Z]{2})([0-9]{1,2})([A-Z]{0,3})([0-9]{1,4})")
_BHARAT = re.compile(r"([0-9]{2})BH([0-9]{4})([A-Z]{1,2})")
_SPECIAL = re.compile(r"[0-9]+(?:CD|CC|UN)[0-9]+|[0-9]{2}VA[A-Z]{2}[0-9]{4}|T[0-9]{4}[A-Z].*")
_PREFIX = re.compile(r"[A-Z]{2}")
_SEPARATORS = re.compile(r"[\s.\-‐‑‒–—]+")
_ASCII = frozenset(ascii_uppercase + digits)
_FOLD = str.maketrans(
    "abcdefghijklmnopqrstuvwxyzａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ０１２３４５６７８９",
    ascii_uppercase * 3 + digits,
)
_AMBIGUITIES = dict(zip("O0I1B8S5Z2G6", "0O1I8B5S2Z6G", strict=True))


def normalize_registration(raw_text: str) -> str:
    """Fold ASCII and fullwidth Latin characters and remove display separators."""
    tokens = [token for token in _SEPARATORS.split(raw_text.translate(_FOLD)) if token]
    start = 1 if tokens and tokens[0] == "IND" else 0
    end = -1 if tokens and tokens[-1] == "IND" else len(tokens)
    without_country = "".join(tokens[start:end])
    if (start or end == -1) and (
        _STATE.fullmatch(without_country) or _BHARAT.fullmatch(without_country)
    ):
        return without_country
    return "".join(tokens)


class RegistrationFormat(StrEnum):
    STATE = "state"
    BHARAT = "bharat"


class FormatStatus(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"


class FormatReason(StrEnum):
    VALID_SHAPE = "valid_shape"
    EMPTY = "empty"
    INVALID_CHARACTERS = "invalid_characters"
    MISSING_LETTERS_OR_DIGITS = "missing_letters_or_digits"
    UNSUPPORTED_SHAPE = "unsupported_shape"
    UNKNOWN_PREFIX = "unknown_prefix"
    BHARAT_DISABLED = "bharat_disabled"
    INVALID_SERIAL = "invalid_serial"
    INVALID_BHARAT_SUFFIX = "invalid_bharat_suffix"


@dataclass(frozen=True, slots=True)
class FormatValidation:
    """Local format assessment. This does not establish issuance or existence."""

    status: FormatStatus
    reason: FormatReason
    format: RegistrationFormat | None = None
    state_prefix: str | None = None


@dataclass(frozen=True, slots=True)
class RegistrationPolicy:
    """Known prefixes and enabled formats for a deployment's review policy."""

    state_prefixes: frozenset[str] = INDIAN_PREFIXES
    allow_bharat: bool = True

    def __post_init__(self) -> None:
        if any(not _PREFIX.fullmatch(prefix) for prefix in self.state_prefixes):
            raise InvalidDomainDataError(
                "registration prefixes must be two uppercase ASCII letters"
            )


def validate_registration(text: str, policy: RegistrationPolicy) -> FormatValidation:
    """Check normalized text against enabled structural and prefix rules."""
    if not text:
        return FormatValidation(FormatStatus.INVALID, FormatReason.EMPTY)
    if not _ASCII.issuperset(text):
        return FormatValidation(FormatStatus.INVALID, FormatReason.INVALID_CHARACTERS)
    if not any(char in digits for char in text) or not any(
        char in ascii_uppercase for char in text
    ):
        return FormatValidation(FormatStatus.INVALID, FormatReason.MISSING_LETTERS_OR_DIGITS)

    bharat = _BHARAT.fullmatch(text)
    if bharat is not None:
        _, serial, suffix = bharat.groups()
        if not policy.allow_bharat:
            return FormatValidation(
                FormatStatus.UNSUPPORTED, FormatReason.BHARAT_DISABLED, RegistrationFormat.BHARAT
            )
        if serial == "0000":
            return FormatValidation(
                FormatStatus.INVALID, FormatReason.INVALID_SERIAL, RegistrationFormat.BHARAT
            )
        if "I" in suffix or "O" in suffix:
            return FormatValidation(
                FormatStatus.INVALID, FormatReason.INVALID_BHARAT_SUFFIX, RegistrationFormat.BHARAT
            )
        return FormatValidation(
            FormatStatus.SUPPORTED, FormatReason.VALID_SHAPE, RegistrationFormat.BHARAT
        )

    state = _STATE.fullmatch(text)
    if state is None:
        return FormatValidation(FormatStatus.UNSUPPORTED, FormatReason.UNSUPPORTED_SHAPE)
    prefix, _, _, serial = state.groups()
    if prefix not in policy.state_prefixes:
        return FormatValidation(
            FormatStatus.UNSUPPORTED, FormatReason.UNKNOWN_PREFIX, RegistrationFormat.STATE, prefix
        )
    if not int(serial):
        return FormatValidation(
            FormatStatus.INVALID, FormatReason.INVALID_SERIAL, RegistrationFormat.STATE, prefix
        )
    return FormatValidation(
        FormatStatus.SUPPORTED, FormatReason.VALID_SHAPE, RegistrationFormat.STATE, prefix
    )


@dataclass(frozen=True, slots=True)
class CorrectionCandidate:
    """One schema-compatible substitution, with its zero-based location and reason."""

    text: str
    index: int
    original: str
    replacement: str
    reason: str = "positional_ocr_ambiguity"


def suggest_corrections(
    text: str, validation: FormatValidation, policy: RegistrationPolicy
) -> tuple[CorrectionCandidate, ...]:
    """Suggest single substitutions that satisfy a constrained digit or letter position."""
    if (
        validation.status is FormatStatus.SUPPORTED
        or not 4 <= len(text) <= 11
        or not _ASCII.issuperset(text)
        or _SPECIAL.fullmatch(text)
    ):
        return ()

    candidates = []
    for index, original in enumerate(text):
        replacement = _AMBIGUITIES.get(original)
        if replacement is None:
            continue
        candidate = text[:index] + replacement + text[index + 1 :]
        if validate_registration(candidate, policy).status is FormatStatus.SUPPORTED:
            candidates.append(CorrectionCandidate(candidate, index, original, replacement))
    return tuple(candidates)
