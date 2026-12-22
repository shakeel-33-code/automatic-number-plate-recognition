"""Capture the same committed recognition records for Excel and the JSON report."""

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from anpr.application.exceptions import ExportError
from anpr.application.interfaces import ReportExporter
from anpr.application.reporting import ProcessingSummary, ReportRecord


class JsonRecordingExporter:
    """Stream a temporary JSONL copy while the workbook consumes the original records."""

    def __init__(self, exporter: ReportExporter, spool: Path) -> None:
        self._exporter = exporter
        self._spool = spool

    def export_report(
        self, records: Iterable[ReportRecord], summary: Callable[[], ProcessingSummary]
    ) -> None:
        try:
            stream = self._spool.open("x", encoding="utf-8")
        except OSError as exc:
            raise ExportError("Unable to prepare recognition JSON output") from exc
        with stream:

            def measured_summary() -> ProcessingSummary:
                try:
                    stream.flush()
                except OSError as exc:
                    raise ExportError("Unable to finalize recognition JSON output") from exc
                return summary()

            self._exporter.export_report(self._record(records, stream), measured_summary)

    @staticmethod
    def _record(records: Iterable[ReportRecord], stream: TextIO) -> Iterator[ReportRecord]:
        for serial, record in enumerate(records, 1):
            payload = {"serial_number": serial, **asdict(record)}
            try:
                stream.write(
                    json.dumps(payload, default=str, ensure_ascii=False, allow_nan=False) + "\n"
                )
            except OSError as exc:
                raise ExportError("Unable to write recognition JSON output") from exc
            yield record
