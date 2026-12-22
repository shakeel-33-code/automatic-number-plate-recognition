"""Bounded source- and media-time-scoped suppression of fragmented track records."""

from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite

from anpr.application.exceptions import InvalidInputError
from anpr.application.registration_decision import DecisionStatus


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
