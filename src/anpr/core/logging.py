"""Structured JSON logging for the ANPR application namespace."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TextIO


class JsonFormatter(logging.Formatter):
    """Serialize log records as single-line JSON, including ``extra={"context": ...}``."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if "context" in record.__dict__:
            payload["context"] = record.__dict__["context"]
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(payload, ensure_ascii=False, default=str, allow_nan=False)


def configure_logging(level: str = "INFO", *, stream: TextIO | None = None) -> None:
    """Configure the application logger and replace previously configured JSON handlers."""
    logger = logging.getLogger("anpr")
    logger.setLevel(level)
    logger.propagate = False

    for handler in logger.handlers[:]:
        if isinstance(handler.formatter, JsonFormatter):
            logger.removeHandler(handler)
            handler.close()

    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)


@contextmanager
def scoped_logging(level: str, stream: TextIO) -> Iterator[None]:
    """Route run logs to the supplied stream and restore the caller's logging state."""
    logger = logging.getLogger("anpr")
    prior_level, prior_propagation = logger.level, logger.propagate
    previous = [
        handler for handler in logger.handlers if isinstance(handler.formatter, JsonFormatter)
    ]
    for handler in previous:
        logger.removeHandler(handler)
    configure_logging(level, stream=stream)
    try:
        yield
    finally:
        for handler in logger.handlers[:]:
            if isinstance(handler.formatter, JsonFormatter):
                logger.removeHandler(handler)
                handler.close()
        for handler in previous:
            logger.addHandler(handler)
        logger.setLevel(prior_level)
        logger.propagate = prior_propagation
