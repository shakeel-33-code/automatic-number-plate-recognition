"""Temporal voting over complete, observed OCR strings."""

from collections.abc import Sequence
from dataclasses import dataclass, field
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

MAX_TRACK_CANDIDATES = 32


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
    EVIDENCE_LIMIT_REACHED = "candidate_evidence_limit_reached"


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
    confident_frames: int = 0
    accepted_frames: int = 0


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


@dataclass(slots=True)
class _CandidateEvidence:
    representative: TrackObservation
    frames: int = 0
    weighted_votes: float = 0.0
    confident_frames: int = 0
    accepted_frames: int = 0
    accepted_representative: TrackObservation | None = None

    def add(self, observation: TrackObservation, minimum_confidence: float) -> None:
        self.frames += 1
        self.weighted_votes += _frame_weight(observation)
        self.representative = _stronger(self.representative, observation)
        if _confidence(observation) >= minimum_confidence:
            self.confident_frames += 1
            if observation.registration.status is DecisionStatus.ACCEPTED:
                self.accepted_frames += 1
                self.accepted_representative = _stronger(self.accepted_representative, observation)

    def support(self, text: str) -> CandidateSupport:
        return CandidateSupport(
            text,
            self.frames,
            self.weighted_votes,
            _frame_weight(self.representative),
            self.confident_frames,
            self.accepted_frames,
        )


@dataclass(slots=True)
class TrackEvidence:
    """Summarize distinct frame evidence without storing the full observation history."""

    minimum_confidence: float
    candidates: dict[str, _CandidateEvidence] = field(default_factory=dict)
    fallback: dict[DecisionStatus, TrackObservation] = field(default_factory=dict)
    disagreement: bool = False
    overflow: bool = False

    def add(self, observation: TrackObservation) -> None:
        """Consume one observation for a new source frame."""
        decision = observation.registration
        self.disagreement |= DecisionReason.ATTEMPTS_DISAGREE in decision.reasons
        attempt = decision.selected
        if attempt is None or not attempt.supported:
            self.fallback[decision.status] = _stronger(
                self.fallback.get(decision.status), observation
            )
            return
        text = attempt.normalized_text
        candidate = self.candidates.get(text)
        if candidate is None:
            if len(self.candidates) == MAX_TRACK_CANDIDATES:
                self.overflow = True
                weakest = min(self.candidates, key=self._retention_rank)
                del self.candidates[weakest]
            candidate = self.candidates[text] = _CandidateEvidence(observation)
        candidate.add(observation, self.minimum_confidence)

    def _retention_rank(self, text: str) -> tuple[int, float, str]:
        candidate = self.candidates[text]
        return candidate.frames, candidate.weighted_votes, text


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
        evidence = TrackEvidence(self.minimum_confidence)
        distinct: set[int] = set()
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
            if number not in distinct:
                distinct.add(number)
                evidence.add(observation)
        return self.evaluate(evidence)

    def evaluate(self, evidence: TrackEvidence) -> TrackConsensus:
        """Rank the accumulated evidence, independent of any diagnostic history window."""
        if not evidence.candidates:
            return _unresolved(evidence.fallback)
        votes = self.rank(
            tuple(candidate.support(text) for text, candidate in evidence.candidates.items())
        )
        winner = votes[0]
        winner_evidence = evidence.candidates[winner.text]
        reasons = []
        if len(votes) > 1 or evidence.disagreement or evidence.overflow:
            reasons.append(ConsensusReason.CONFLICT)
        if len(votes) > 1 and isclose(
            self._score(winner), self._score(votes[1]), rel_tol=0.0, abs_tol=1e-12
        ):
            reasons.append(ConsensusReason.TIE)
        if evidence.overflow:
            reasons.append(ConsensusReason.EVIDENCE_LIMIT_REACHED)
        reasons.extend(self._support_reasons(winner))
        representative = winner_evidence.representative
        if not reasons and winner_evidence.accepted_representative is not None:
            representative = winner_evidence.accepted_representative
        return TrackConsensus(
            DecisionStatus.REVIEW_REQUIRED if reasons else DecisionStatus.ACCEPTED,
            tuple(reasons) or (ConsensusReason.AGREEMENT,),
            representative,
            votes,
        )

    def rank(self, candidates: Sequence[CandidateSupport]) -> tuple[CandidateSupport, ...]:
        """Rank saved evidence with this strategy and a stable lexical tie-break."""
        return tuple(sorted(candidates, key=lambda vote: (-self._score(vote), vote.text)))

    def _support_reasons(self, winner: CandidateSupport) -> list[ConsensusReason]:
        reasons = []
        if winner.frames < self.minimum_support:
            reasons.append(ConsensusReason.INSUFFICIENT_SUPPORT)
        if winner.confident_frames < self.minimum_support:
            reasons.append(ConsensusReason.BELOW_CONFIDENCE)
        if not self.automatic_acceptance:
            reasons.append(ConsensusReason.AUTOMATIC_ACCEPTANCE_DISABLED)
        elif winner.accepted_frames < self.minimum_support:
            reasons.append(ConsensusReason.FRAME_REVIEW_REQUIRED)
        return reasons

    def merge_agreeing(self, earlier: TrackConsensus, later: TrackConsensus) -> TrackConsensus:
        """Combine disjoint, uncontested evidence without promoting a review decision."""
        a, b = earlier.candidates[0], later.candidates[0]
        support = CandidateSupport(
            a.text,
            a.frames + b.frames,
            fsum((a.weighted_votes, b.weighted_votes)),
            max(a.best_frame_weight, b.best_frame_weight),
            a.confident_frames + b.confident_frames,
            a.accepted_frames + b.accepted_frames,
        )
        assert earlier.representative is not None and later.representative is not None
        reasons = self._support_reasons(support)
        if not reasons and earlier.status is DecisionStatus.REVIEW_REQUIRED:
            reasons.append(ConsensusReason.FRAME_REVIEW_REQUIRED)
        return TrackConsensus(
            earlier.status,
            tuple(reasons) or (ConsensusReason.AGREEMENT,),
            _stronger(earlier.representative, later.representative),
            (support,),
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


def _stronger(first: TrackObservation | None, second: TrackObservation) -> TrackObservation:
    if first is None or _frame_weight(second) > _frame_weight(first):
        return second
    return first


def _unresolved(observations: dict[DecisionStatus, TrackObservation]) -> TrackConsensus:
    for status in (
        DecisionStatus.REVIEW_REQUIRED,
        DecisionStatus.REJECTED,
        DecisionStatus.UNREADABLE,
    ):
        observation = observations.get(status)
        if observation is not None:
            return TrackConsensus(status, (ConsensusReason.NO_SUPPORTED_CANDIDATE,), observation)
    return TrackConsensus(
        DecisionStatus.UNREADABLE, (ConsensusReason.NO_SUPPORTED_CANDIDATE,), None
    )
