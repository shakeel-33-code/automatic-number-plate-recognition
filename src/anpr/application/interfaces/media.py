"""Context-managed, streaming media input contract."""

from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol

from anpr.application.models import Frame


class FrameSource(Protocol):
    """Open image or video sources without loading the entire media into memory."""

    def open(self, path: Path) -> AbstractContextManager[Iterator[Frame]]:
        """Return a context manager providing a lazy iterator of source frames.

        A readable image yields one frame with image metadata. A readable video
        yields selected frames in source order with one-based source frame numbers
        and elapsed timestamps in seconds, or None for unavailable timestamps.
        Iterator exhaustion indicates normal completion. Raise InvalidInputError
        for unsupported or invalid input and MediaProcessingError for read or
        decoding failures, including sources with no decodable frames.

        The caller consumes the iterator inside the context. The source owns and
        releases media resources on context exit, including early termination and
        exceptions. Yielded images remain valid and stable after subsequent reads.
        """
        ...
