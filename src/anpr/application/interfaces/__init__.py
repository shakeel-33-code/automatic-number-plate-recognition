"""Application contracts implemented by interchangeable infrastructure adapters."""

from anpr.application.interfaces.export import ReportExporter, ResultExporter
from anpr.application.interfaces.media import FrameSource
from anpr.application.interfaces.vision import ImagePreprocessor, PlateDetector, PlateRecognizer

__all__ = [
    "FrameSource",
    "ImagePreprocessor",
    "PlateDetector",
    "PlateRecognizer",
    "ReportExporter",
    "ResultExporter",
]
