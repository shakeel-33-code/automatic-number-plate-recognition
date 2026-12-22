"""Tests for structured log formatting and application logger configuration."""

import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from io import StringIO

import pytest

from anpr.core.logging import JsonFormatter, configure_logging, scoped_logging


@pytest.fixture
def application_logger() -> Iterator[logging.Logger]:
    logger = logging.getLogger("anpr")
    original_handlers = logger.handlers[:]
    original_level = logger.level
    original_propagation = logger.propagate

    for handler in original_handlers:
        logger.removeHandler(handler)
    try:
        yield logger
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        for handler in original_handlers:
            logger.addHandler(handler)
        logger.setLevel(original_level)
        logger.propagate = original_propagation


def test_formatter_serializes_metadata_and_context() -> None:
    record = logging.LogRecord(
        "anpr.example", logging.INFO, "example.py", 1, "Processed %d frames", (3,), None
    )
    record.__dict__["context"] = {"frame_number": 3}

    payload = json.loads(JsonFormatter().format(record))

    assert payload["level"] == "INFO"
    assert payload["logger"] == "anpr.example"
    assert payload["message"] == "Processed 3 frames"
    assert payload["context"] == {"frame_number": 3}
    assert datetime.fromisoformat(payload["timestamp"]).tzinfo == UTC


def test_configuration_is_repeatable_and_filters_by_level(
    application_logger: logging.Logger,
) -> None:
    stream = StringIO()
    configure_logging("WARNING", stream=stream)
    configure_logging("WARNING", stream=stream)

    application_logger.info("Hidden by the configured level")
    application_logger.warning("Visible warning")

    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["message"] == "Visible warning"
    assert len(application_logger.handlers) == 1


def test_exception_logging_preserves_traceback(application_logger: logging.Logger) -> None:
    stream = StringIO()
    configure_logging(stream=stream)

    try:
        raise ValueError("Invalid input")
    except ValueError:
        application_logger.exception("Processing failed")

    payload = json.loads(stream.getvalue())
    assert payload["level"] == "ERROR"
    assert payload["message"] == "Processing failed"
    assert "ValueError: Invalid input" in payload["exception"]


def test_optional_stack_and_context(application_logger: logging.Logger) -> None:
    stream = StringIO()
    configure_logging(stream=stream)

    application_logger.info("Frame read", extra={"context": {"frame_number": 7}}, stack_info=True)

    payload = json.loads(stream.getvalue())
    assert payload["context"] == {"frame_number": 7}
    assert "Stack (most recent call last)" in payload["stack"]


def test_configuration_preserves_unrelated_handlers(application_logger: logging.Logger) -> None:
    existing_handler = logging.NullHandler()
    application_logger.addHandler(existing_handler)

    configure_logging(stream=StringIO())

    assert existing_handler in application_logger.handlers
    assert len(application_logger.handlers) == 2


def test_run_scope_restores_prior_state(application_logger: logging.Logger) -> None:
    original_stream = StringIO()
    run_stream = StringIO()
    configure_logging("WARNING", stream=original_stream)
    prior_handlers = application_logger.handlers[:]
    with scoped_logging("INFO", run_stream):
        application_logger.info("Run message")
    assert "Run message" in run_stream.getvalue()
    assert application_logger.handlers == prior_handlers
    assert application_logger.level == logging.WARNING
    application_logger.warning("Original message")
    assert "Original message" in original_stream.getvalue()
