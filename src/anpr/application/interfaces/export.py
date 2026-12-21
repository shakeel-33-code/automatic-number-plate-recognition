"""Provider-independent result export contract."""

from collections.abc import Iterable
from typing import Protocol

from anpr.domain.models import PlateEvent


class ResultExporter(Protocol):
    """Write standardized recognition events to an initialized destination."""

    def export(self, events: Iterable[PlateEvent]) -> None:
        """Consume the supplied events once and finalize the result.

        Accept lazy iterables and process records incrementally where supported.
        An empty iterable is a successful export with zero recognition records.
        Raise ExportError for destination write or finalization failures. Preserve
        errors raised by the source iterable so upstream failures remain visible.

        The caller owns the iterable. The exporter manages its output resources,
        releases them on success or failure, and protects existing destinations
        and incomplete output according to the configured destination policy.
        """
        ...
