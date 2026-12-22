"""Evaluate OCR observations independently of the recognition engine and media."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from anpr.application.exceptions import InvalidInputError
from anpr.domain.models import Detection, FrameMetadata, OCRResult, PlateEvent
from anpr.domain.registration import (
    CorrectionCandidate,
    FormatStatus,
    FormatValidation,
    RegistrationPolicy,
    normalize_registration,
    suggest_corrections,
    validate_registration,
)


class DecisionStatus(StrEnum):
    ACCEPTED = "accepted"
    REVIEW_REQUIRED = "review_required"
    REJECTED = "rejected"
    UNREADABLE = "unreadable"


class DecisionReason(StrEnum):
    NO_READABLE_TEXT = "no_readable_text"
    INVALID_TEXT = "invalid_text"
    UNSUPPORTED_FORMAT = "unsupported_format"
    BELOW_CONFIDENCE = "below_confidence"
    CORRECTION_SUGGESTED = "correction_suggested"
    MULTIPLE_CORRECTIONS = "multiple_corrections"
    ATTEMPTS_DISAGREE = "attempts_disagree"
    NEEDS_CORROBORATION = "needs_corroboration"
    AUTOMATIC_ACCEPTANCE_DISABLED = "automatic_acceptance_disabled"
    AGREED_UNCORRECTED_READS = "agreed_uncorrected_reads"


@dataclass(frozen=True, slots=True)
class RegistrationAttempt:
    """An unchanged OCR result and its independent normalized format assessment."""

    ocr: OCRResult
    normalized_text: str
    validation: FormatValidation

    @property
    def supported(self) -> bool:
        return self.validation.status is FormatStatus.SUPPORTED


@dataclass(frozen=True, slots=True)
class RegistrationDecision:
    """The decision, both attempts, and review-only alternatives."""

    status: DecisionStatus
    reasons: tuple[DecisionReason, ...]
    primary: RegistrationAttempt | None
    retry: RegistrationAttempt | None
    selected: RegistrationAttempt | None
    corrections: tuple[CorrectionCandidate, ...] = ()

    def to_event(
        self, detection: Detection, metadata: FrameMetadata, processed_at_utc: datetime
    ) -> PlateEvent | None:
        """Create a PlateEvent only for an accepted, observed registration."""
        if self.status is not DecisionStatus.ACCEPTED or self.selected is None:
            return None
        return PlateEvent(
            self.selected.normalized_text,
            detection,
            self.selected.ocr.confidence,
            metadata,
            processed_at_utc,
        )


@dataclass(frozen=True, slots=True)
class RecognitionDecisionPolicy:
    """Require supported, uncorrected agreement before any opt-in acceptance."""

    registration: RegistrationPolicy = RegistrationPolicy()
    minimum_confidence: float = 0.95
    automatic_acceptance: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.minimum_confidence, bool) or not 0 <= self.minimum_confidence <= 1:
            raise InvalidInputError("registration confidence must be between 0 and 1")

    def assess(self, result: OCRResult | None) -> RegistrationAttempt | None:
        """Normalize and validate a single OCR attempt without deciding its disposition."""
        if result is None:
            return None
        normalized = normalize_registration(result.raw_text)
        return RegistrationAttempt(
            result, normalized, validate_registration(normalized, self.registration)
        )

    def needs_refinement(self, primary: RegistrationAttempt | None) -> bool:
        """Retry a missing or unsupported read, or obtain evidence for opt-in acceptance."""
        return primary is None or not primary.supported or self.automatic_acceptance

    def decide(
        self,
        primary: RegistrationAttempt | None,
        retry: RegistrationAttempt | None = None,
        *,
        include_corrections: bool = True,
    ) -> RegistrationDecision:
        """Prefer a supported observation, preserving conflicts and low-confidence reads."""
        observed = tuple(attempt for attempt in (primary, retry) if attempt is not None)
        readable = tuple(attempt for attempt in observed if attempt.normalized_text)
        supported = tuple(attempt for attempt in readable if attempt.supported)
        if not readable:
            return RegistrationDecision(
                DecisionStatus.UNREADABLE, (DecisionReason.NO_READABLE_TEXT,), primary, retry, None
            )
        if not supported:
            return self._unsupported(
                primary, retry, readable, include_corrections=include_corrections
            )

        selected = supported[0]
        agrees = (
            len(supported) == 2 and supported[0].normalized_text == supported[1].normalized_text
        )
        if agrees:
            selected = max(supported, key=lambda attempt: attempt.ocr.confidence)
        reasons = []
        if len(readable) == 2 and readable[0].normalized_text != readable[1].normalized_text:
            reasons.append(DecisionReason.ATTEMPTS_DISAGREE)
        if any(attempt.ocr.confidence < self.minimum_confidence for attempt in supported):
            reasons.append(DecisionReason.BELOW_CONFIDENCE)
        if not agrees:
            reasons.append(DecisionReason.NEEDS_CORROBORATION)
        if not self.automatic_acceptance:
            reasons.append(DecisionReason.AUTOMATIC_ACCEPTANCE_DISABLED)
        return RegistrationDecision(
            DecisionStatus.REVIEW_REQUIRED if reasons else DecisionStatus.ACCEPTED,
            tuple(reasons) or (DecisionReason.AGREED_UNCORRECTED_READS,),
            primary,
            retry,
            selected,
        )

    def _unsupported(
        self,
        primary: RegistrationAttempt | None,
        retry: RegistrationAttempt | None,
        readable: tuple[RegistrationAttempt, ...],
        *,
        include_corrections: bool,
    ) -> RegistrationDecision:
        # Prefer an unsupported alphanumeric read over objectively invalid characters.
        selected = next(
            (
                attempt
                for attempt in readable
                if attempt.validation.status is FormatStatus.UNSUPPORTED
            ),
            readable[0],
        )
        unsupported = selected.validation.status is FormatStatus.UNSUPPORTED
        reasons = [
            DecisionReason.UNSUPPORTED_FORMAT if unsupported else DecisionReason.INVALID_TEXT
        ]
        if len(readable) == 2 and readable[0].normalized_text != readable[1].normalized_text:
            reasons.append(DecisionReason.ATTEMPTS_DISAGREE)
        suggestions: dict[str, CorrectionCandidate] = {}
        if include_corrections:
            for attempt in readable:
                for candidate in suggest_corrections(
                    attempt.normalized_text, attempt.validation, self.registration
                ):
                    suggestions.setdefault(candidate.text, candidate)
        if suggestions:
            reasons.append(
                DecisionReason.CORRECTION_SUGGESTED
                if len(suggestions) == 1
                else DecisionReason.MULTIPLE_CORRECTIONS
            )
        if selected.ocr.confidence < self.minimum_confidence:
            reasons.append(DecisionReason.BELOW_CONFIDENCE)
        return RegistrationDecision(
            DecisionStatus.REVIEW_REQUIRED
            if unsupported or suggestions
            else DecisionStatus.REJECTED,
            tuple(reasons),
            primary,
            retry,
            selected,
            tuple(suggestions.values()),
        )
