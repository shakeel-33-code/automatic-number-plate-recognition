"""Cover consensus strategies, conservative acceptance and source-scoped deduplication."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from anpr.application.consensus import (
    ConsensusPolicy,
    ConsensusReason,
    ConsensusStrategy,
    TrackObservation,
)
from anpr.application.deduplication import DuplicateSuppressor
from anpr.application.exceptions import InvalidInputError
from anpr.application.registration_decision import DecisionStatus, RecognitionDecisionPolicy
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult

A, B = "MH12AB1234", "DL4SA5678"


def observation(
    frame: int, text: str | None, confidence: float = 0.98, *, accepted: bool = False
) -> TrackObservation:
    policy = RecognitionDecisionPolicy(automatic_acceptance=accepted)
    attempt = policy.assess(OCRResult(text, confidence) if text else None)
    decision = policy.decide(attempt, attempt if accepted else None)
    return TrackObservation(
        1,
        FrameMetadata("video.mp4", frame, frame / 10),
        Detection(BoundingBox(0, 0, 10, 5), 0.9),
        decision,
    )


@pytest.mark.parametrize(
    ("strategy", "winner"),
    [
        (ConsensusStrategy.MAJORITY, A),
        (ConsensusStrategy.WEIGHTED, A),
        (ConsensusStrategy.BEST_FRAME, B),
    ],
)
def test_voting_strategies(strategy: ConsensusStrategy, winner: str) -> None:
    reads = [observation(1, A, 0.6), observation(2, A, 0.6), observation(3, B, 0.99)]
    vote = ConsensusPolicy(strategy).select(reads)
    assert vote.candidates[0].text == winner
    assert vote.status is DecisionStatus.REVIEW_REQUIRED
    assert ConsensusReason.CONFLICT in vote.reasons
    assert vote.representative in reads
    assert vote.to_event(datetime.now(UTC)) is None


def test_weighted_vote_can_disagree_with_majority_and_tie_is_deterministic() -> None:
    reads = [observation(1, A, 0.2), observation(2, A, 0.2), observation(3, B, 0.9)]
    assert ConsensusPolicy(ConsensusStrategy.WEIGHTED).select(reads).candidates[0].text == B
    tied = ConsensusPolicy().select([observation(1, A), observation(2, B)])
    assert tied.candidates[0].text == min(A, B)
    assert ConsensusReason.TIE in tied.reasons


def test_single_frame_two_crop_reads_are_only_one_vote() -> None:
    first = observation(1, A, accepted=True)
    policy = ConsensusPolicy(automatic_acceptance=True)
    result = policy.select([first, first])
    assert result.support == 1 and result.status is DecisionStatus.REVIEW_REQUIRED
    assert ConsensusReason.INSUFFICIENT_SUPPORT in result.reasons
    assert policy.select([first, observation(2, A)]).status is DecisionStatus.REVIEW_REQUIRED
    confirmed = policy.select([first, observation(2, A, accepted=True)])
    assert confirmed.status is DecisionStatus.ACCEPTED
    event = confirmed.to_event(datetime.now(UTC))
    assert event is not None and event.registration_number == A
    assert event.ocr_confidence == 0.98 and event.detection.confidence == 0.9
    assert (
        ConsensusPolicy().select([first, observation(2, A, accepted=True)]).status
        is DecisionStatus.REVIEW_REQUIRED
    )


def test_unreadable_rejected_and_unsupported_remain_available() -> None:
    policy = ConsensusPolicy()
    assert policy.select([]).status is DecisionStatus.UNREADABLE
    assert policy.select([observation(1, None)]).status is DecisionStatus.UNREADABLE
    assert policy.select([observation(1, "?$$")]).status is DecisionStatus.REJECTED
    unresolved = policy.select([observation(1, "XX12A1234"), observation(2, None)])
    assert (
        unresolved.status is DecisionStatus.REVIEW_REQUIRED
        and unresolved.representative is not None
    )
    assert unresolved.support == 0


def test_consensus_rejects_mixed_track_identity() -> None:
    first = observation(1, A)
    with pytest.raises(InvalidInputError):
        ConsensusPolicy().select([first, replace(observation(2, A), track_id=2)])
    with pytest.raises(InvalidInputError):
        ConsensusPolicy().select([replace(first, metadata=FrameMetadata("still.jpg"))])


def test_conflicting_crop_prevents_opt_in_acceptance() -> None:
    policy = RecognitionDecisionPolicy(automatic_acceptance=True)
    disagreement = policy.decide(
        policy.assess(OCRResult(A, 0.99)), policy.assess(OCRResult(B, 0.99))
    )
    conflicting = replace(observation(3, A), registration=disagreement)
    result = ConsensusPolicy(automatic_acceptance=True).select(
        [
            observation(1, A, accepted=True),
            observation(2, A, accepted=True),
            conflicting,
        ]
    )
    assert result.status is DecisionStatus.REVIEW_REQUIRED
    assert ConsensusReason.CONFLICT in result.reasons


def test_deduplication_gap_source_overlap_and_capacity() -> None:
    dedup = DuplicateSuppressor(5, capacity=2)
    assert dedup.record("a", 1, A, 0, 1) is None
    assert dedup.record("b", 1, A, 2, 3) is None
    assert dedup.record("a", 2, A, 2, 3) == 1
    assert dedup.record("a", 3, A, 8, 9) == 1  # Inclusive 5-second gap.
    assert dedup.record("a", 4, A, 15, 16) is None
    assert dedup.record("a", 5, A, 15.5, 17) is None  # Overlap is independent.
    assert dedup.record("a", 6, A, None, None) is None
    assert dedup.record("a", 7, A, 18, 19, status=DecisionStatus.ACCEPTED) is None
    assert dedup.record("b", 2, A, 4, 5) is None  # Old cache entry was evicted.
    disabled = DuplicateSuppressor(0)
    assert disabled.record("a", 1, A, 0, 1) is None
    assert disabled.record("a", 2, A, 1, 2) is None
