"""Bounded source- and media-time-scoped suppression of fragmented track records."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING

from anpr.application.consensus import ConsensusPolicy, ConsensusReason
from anpr.application.exceptions import InvalidInputError
from anpr.application.registration_decision import DecisionStatus

if TYPE_CHECKING:
    from anpr.application.video_processing import FinalizedTrack


@dataclass(frozen=True, slots=True)
class _RecentVisit:
    track_id: int
    last_seen_seconds: float


class DuplicateSuppressor:
    """Merge short non-overlapping reappearances of the same observed candidate."""

    def __init__(self, window_seconds: float, capacity: int = 2048) -> None:
        if not isfinite(window_seconds) or window_seconds < 0 or capacity < 1:
            raise InvalidInputError(
                "Duplicate window must be finite and non-negative; capacity must be positive"
            )
        self._window = window_seconds
        self._capacity = capacity
        self._recent: OrderedDict[tuple[str, str, DecisionStatus], _RecentVisit] = OrderedDict()
        self._pending: OrderedDict[tuple[str, int], FinalizedTrack] = OrderedDict()

    def add(
        self, track: FinalizedTrack, policy: ConsensusPolicy, history_size: int
    ) -> Iterator[FinalizedTrack]:
        """Stage a visit until it can no longer receive evidence from another track."""
        key = _visit_key(track)
        if self._window == 0 or key is None:
            yield track
            return

        matches = []
        overlaps = False
        for current_key, current in self._pending.items():
            if _visit_key(current) != key:
                continue
            gap = _media_gap(current, track)
            if gap is None:
                overlaps = True
            elif gap <= self._window:
                matches.append((current_key, current))
        if len(matches) == 1 and not overlaps:
            current_key, current = matches[0]
            del self._pending[current_key]
            earlier, later = sorted((current, track), key=_source_order)
            track = replace(
                earlier,
                last_seen=later.last_seen,
                observation_count=earlier.observation_count + later.observation_count,
                history=(earlier.history + later.history)[-history_size:],
                consensus=policy.merge_agreeing(earlier.consensus, later.consensus),
                fragment_count=earlier.fragment_count + later.fragment_count,
            )
        self._pending[track.source_id, track.track_id] = track
        if len(self._pending) > self._capacity:
            _, oldest = self._pending.popitem(last=False)
            yield oldest

    def expire(self, watermark: float) -> Iterator[FinalizedTrack]:
        """Release visits beyond the window of every active or future track."""
        expired = []
        for key, visit in self._pending.items():
            last = visit.last_seen.video_timestamp_seconds
            assert last is not None
            if watermark - last > self._window:
                expired.append(key)
        for key in expired:
            yield self._pending.pop(key)

    def finish(self) -> Iterator[FinalizedTrack]:
        """Release every remaining visit at end of source."""
        remaining = sorted(self._pending.values(), key=_source_order)
        self._pending.clear()
        yield from remaining

    def record(
        self,
        source_id: str,
        track_id: int,
        registration: str,
        first_seen_seconds: float | None,
        last_seen_seconds: float | None,
        *,
        status: DecisionStatus = DecisionStatus.REVIEW_REQUIRED,
    ) -> int | None:
        """Return the preceding canonical track ID when this visit is a duplicate."""
        if (
            self._window == 0
            or not registration
            or first_seen_seconds is None
            or last_seen_seconds is None
        ):
            return None
        if not (
            isfinite(first_seen_seconds)
            and isfinite(last_seen_seconds)
            and 0 <= first_seen_seconds <= last_seen_seconds
        ):
            raise InvalidInputError("Duplicate suppression requires valid media timestamps")
        key = (source_id, registration, status)
        previous = self._recent.get(key)
        duplicate_of = None
        if previous is not None:
            gap = first_seen_seconds - previous.last_seen_seconds
            if previous.track_id != track_id and 0 <= gap <= self._window:
                duplicate_of = previous.track_id
            if last_seen_seconds < previous.last_seen_seconds:
                return duplicate_of
        self._recent[key] = _RecentVisit(
            duplicate_of if duplicate_of is not None else track_id, last_seen_seconds
        )
        self._recent.move_to_end(key)
        if len(self._recent) > self._capacity:
            self._recent.popitem(last=False)
        return duplicate_of


def _source_order(track: FinalizedTrack) -> tuple[int, int]:
    assert track.first_seen.frame_number is not None
    return track.first_seen.frame_number, track.track_id


def _visit_key(track: FinalizedTrack) -> tuple[str, str, DecisionStatus] | None:
    vote = track.consensus
    if (
        track.first_seen.video_timestamp_seconds is None
        or track.last_seen.video_timestamp_seconds is None
        or len(vote.candidates) != 1
        or ConsensusReason.CONFLICT in vote.reasons
    ):
        return None
    return track.source_id, vote.candidates[0].text, vote.status


def _media_gap(first: FinalizedTrack, second: FinalizedTrack) -> float | None:
    earlier, later = sorted((first, second), key=_source_order)
    earlier_end = earlier.last_seen.frame_number
    later_start = later.first_seen.frame_number
    assert earlier_end is not None and later_start is not None
    if earlier_end >= later_start:
        return None
    end = earlier.last_seen.video_timestamp_seconds
    start = later.first_seen.video_timestamp_seconds
    assert end is not None and start is not None
    return start - end if start >= end else None
