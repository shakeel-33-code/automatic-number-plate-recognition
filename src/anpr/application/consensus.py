"""Temporal voting over complete, observed OCR strings."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from math import fsum, isclose

from anpr.application.exceptions import InvalidInputError
from anpr.application.registration_decision import (
    DecisionReason,
    DecisionStatus,
    RegistrationDecision,
)
from anpr.domain.models import Detection, FrameMetadata, PlateEvent


class ConsensusStrategy(StrEnum):
    MAJORITY = "majority"
    WEIGHTED = "weighted"
    BEST_FRAME = "best_frame"


class ConsensusReason(StrEnum):
    NO_SUPPORTED_CANDIDATE = "no_supported_candidate"
    CONFLICT = "conflicting_supported_reads"
    TIE = "tied_candidates"
    INSUFFICIENT_SUPPORT = "insufficient_supporting_frames"
    BELOW_CONFIDENCE = "below_confidence"
    AUTOMATIC_ACCEPTANCE_DISABLED = "automatic_acceptance_disabled"
    FRAME_REVIEW_REQUIRED = "insufficient_accepted_frame_decisions"
    AGREEMENT = "corroborated_frame_decisions"


@dataclass(frozen=True, slots=True)
class TrackObservation:
    """One frame's detection and Phase 5 decision, with no pixel ownership."""

    track_id: int
    metadata: FrameMetadata
    detection: Detection
    registration: RegistrationDecision


@dataclass(frozen=True, slots=True)
class CandidateSupport:
    """Support from distinct frames and two uncalibrated ranking scores."""

    text: str
    frames: int
    weighted_votes: float
    best_frame_weight: float


@dataclass(frozen=True, slots=True)
class TrackConsensus:
    """Selected actual observation and its separate temporal evidence."""

    status: DecisionStatus
    reasons: tuple[ConsensusReason, ...]
    representative: TrackObservation | None
    candidates: tuple[CandidateSupport, ...] = ()

    @property
    def support(self) -> int:
        return self.candidates[0].frames if self.candidates else 0

    def to_event(self, processed_at_utc: datetime) -> PlateEvent | None:
        """Construct an event using original detection and OCR confidence values."""
        if self.status is not DecisionStatus.ACCEPTED or self.representative is None:
            return None
        observation = self.representative
        return observation.registration.to_event(
            observation.detection, observation.metadata, processed_at_utc
        )


@dataclass(frozen=True, slots=True)
class ConsensusPolicy:
    """Rank supported observations and require independent accepted frames for promotion."""

    strategy: ConsensusStrategy = ConsensusStrategy.MAJORITY
    minimum_support: int = 2
    minimum_confidence: float = 0.95
    automatic_acceptance: bool = False

    def __post_init__(self) -> None:
        if self.minimum_support < 2 or not 0 <= self.minimum_confidence <= 1:
            raise InvalidInputError(
                "Consensus requires at least two distinct frames and confidence in [0, 1]"
            )

    def select(self, observations: Sequence[TrackObservation]) -> TrackConsensus:
        """Choose among observed supported strings; preserve unresolved evidence for review."""
        distinct: dict[int, TrackObservation] = {}
        identity = (
            (observations[0].track_id, observations[0].metadata.source_filename)
            if observations
            else None
        )
        for observation in observations:
            number = observation.metadata.frame_number
            if (
                number is None
                or (observation.track_id, observation.metadata.source_filename) != identity
            ):
                raise InvalidInputError("Consensus requires observations of a single video track")
            distinct.setdefault(number, observation)
        by_text: dict[str, list[TrackObservation]] = {}
        for observation in distinct.values():
            attempt = observation.registration.selected
            if attempt is not None and attempt.supported:
                by_text.setdefault(attempt.normalized_text, []).append(observation)
        if not by_text:
            return _unresolved(tuple(distinct.values()))

        votes = []
        for text, group in by_text.items():
            weights = [_frame_weight(observation) for observation in group]
            votes.append(CandidateSupport(text, len(group), fsum(weights), max(weights)))
        votes.sort(key=lambda vote: (-self._score(vote), vote.text))
        winner = votes[0]
        group = by_text[winner.text]
        representative = max(group, key=_frame_weight)
        reasons = []
        if len(votes) > 1:
            reasons.append(ConsensusReason.CONFLICT)
            if isclose(self._score(winner), self._score(votes[1]), rel_tol=0.0, abs_tol=1e-12):
                reasons.append(ConsensusReason.TIE)
        elif any(
            DecisionReason.ATTEMPTS_DISAGREE in item.registration.reasons
            for item in distinct.values()
        ):
            reasons.append(ConsensusReason.CONFLICT)
        if winner.frames < self.minimum_support:
            reasons.append(ConsensusReason.INSUFFICIENT_SUPPORT)
        confident = [item for item in group if _confidence(item) >= self.minimum_confidence]
        if len(confident) < self.minimum_support:
            reasons.append(ConsensusReason.BELOW_CONFIDENCE)
        if self.automatic_acceptance:
            accepted = [
                item for item in confident if item.registration.status is DecisionStatus.ACCEPTED
            ]
            if len(accepted) < self.minimum_support:
                reasons.append(ConsensusReason.FRAME_REVIEW_REQUIRED)
            elif not reasons:
                representative = max(accepted, key=_frame_weight)
        else:
            reasons.append(ConsensusReason.AUTOMATIC_ACCEPTANCE_DISABLED)

        return TrackConsensus(
            DecisionStatus.REVIEW_REQUIRED if reasons else DecisionStatus.ACCEPTED,
            tuple(reasons) or (ConsensusReason.AGREEMENT,),
            representative,
            tuple(votes),
        )

    def _score(self, vote: CandidateSupport) -> float:
        match self.strategy:
            case ConsensusStrategy.MAJORITY:
                return vote.frames
            case ConsensusStrategy.WEIGHTED:
                return vote.weighted_votes
            case ConsensusStrategy.BEST_FRAME:
                return vote.best_frame_weight


def _confidence(observation: TrackObservation) -> float:
    result = observation.registration.selected
    return result.ocr.confidence if result is not None else 0.0


def _frame_weight(observation: TrackObservation) -> float:
    return _confidence(observation) * observation.detection.confidence


def _unresolved(observations: tuple[TrackObservation, ...]) -> TrackConsensus:
    for status in (
        DecisionStatus.REVIEW_REQUIRED,
        DecisionStatus.REJECTED,
        DecisionStatus.UNREADABLE,
    ):
        matching = [item for item in observations if item.registration.status is status]
        if matching:
            return TrackConsensus(
                status, (ConsensusReason.NO_SUPPORTED_CANDIDATE,), max(matching, key=_frame_weight)
            )
    return TrackConsensus(
        DecisionStatus.UNREADABLE, (ConsensusReason.NO_SUPPORTED_CANDIDATE,), None
    )
