"""Provider-independent exceptions exposed at the application boundary."""

from anpr.domain.exceptions import ANPRError


class InvalidInputError(ANPRError):
    """An input source or image violates the application's input contract."""


class ModelInitializationError(ANPRError):
    """A detection or recognition model could not be initialized."""


class DetectionError(ANPRError):
    """An operational failure occurred during plate detection."""


class RecognitionError(ANPRError):
    """An operational failure occurred during character recognition."""


class RecognitionUnavailableError(RecognitionError):
    """The configured recognizer cannot safely process any more requests in this run."""


class MediaProcessingError(ANPRError):
    """Reading, decoding, or preprocessing media failed."""


class ExportError(ANPRError):
    """An output destination could not be written or finalized."""
