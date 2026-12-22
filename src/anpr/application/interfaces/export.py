"""Provider-independent result export contract."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Protocol

from anpr.domain.models import PlateEvent

if TYPE_CHECKING:
    from anpr.application.reporting import ProcessingSummary, ReportRecord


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


class ReportExporter(Protocol):
    """Consume consolidated recognition outcomes and a final processing summary."""

    def export_report(
        self, records: Iterable[ReportRecord], summary: Callable[[], ProcessingSummary]
    ) -> None:
        """Consume records once, then obtain measured statistics and finalize the report.

        The summary callback is invoked only after successful record exhaustion. The caller
        owns the iterable and provides one record per consolidated outcome. Preserve source
        exceptions, raise ExportError for output failures and permit empty successful runs.
        """
        ...
