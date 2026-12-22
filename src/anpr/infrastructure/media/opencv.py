"""Context-managed, bounded local image and video decoding."""

import os
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from anpr.application.exceptions import InvalidInputError, MediaProcessingError
from anpr.application.models import Frame, ImageArray, validate_bgr_image
from anpr.domain.models import FrameMetadata

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"})


def read_image(path: Path, *, max_bytes: int, max_pixels: int) -> ImageArray:
    """Read a bounded local BGR image, including Windows paths with Unicode names."""
    if max_bytes < 1 or max_pixels < 1:
        raise InvalidInputError("Image size limits must be positive")
    if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
        raise InvalidInputError(f"Expected a supported local image file: {path}")
    try:
        with path.open("rb") as source:
            size = os.fstat(source.fileno()).st_size
            if not 0 < size <= max_bytes:
                raise InvalidInputError("Image file is empty or exceeds the configured size limit")
            encoded = source.read(size + 1)
            if len(encoded) != size:
                raise InvalidInputError("Image file changed size while it was being read")
        image = cast(
            ImageArray, cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        )
    except (OSError, cv2.error) as exc:
        raise InvalidInputError(f"Unable to read image: {path}") from exc
    _validate_dimensions(image, max_pixels)
    return image


def _validate_dimensions(image: ImageArray, max_pixels: int) -> None:
    validate_bgr_image(image)
    height, width = image.shape[:2]
    if height * width > max_pixels:
        raise InvalidInputError("Decoded image exceeds the configured pixel limit")


class DecodeEnd(StrEnum):
    NOT_FINISHED = "not_finished"
    EXHAUSTED = "exhausted"
    ENDED_BEFORE_REPORTED_COUNT = "ended_before_reported_count"
    DECODED_BEYOND_REPORTED_COUNT = "decoded_beyond_reported_count"
    CLOSED_EARLY = "closed_early"
    FAILED = "failed"


@dataclass(slots=True)
class DecodeStats:
    """Per-session media diagnostics. Container properties are advisory."""

    source_fps: float | None = None
    reported_frames: int | None = None
    decoded_frames: int = 0
    sampled_frames: int = 0
    decoder_timestamps: int = 0
    fps_fallback_timestamps: int = 0
    missing_timestamps: int = 0
    last_timestamp_seconds: float | None = None
    end: DecodeEnd = DecodeEnd.NOT_FINISHED

    @property
    def decoded_duration_seconds(self) -> float | None:
        """Nominal duration of the decoded frames at source FPS, when available."""
        return self.decoded_frames / self.source_fps if self.source_fps is not None else None


class OpenCVFrames(Iterator[Frame]):
    """A lazy frame iterator with backend diagnostics specific to its open session."""

    def __init__(self, frames: Generator[Frame, None, None], stats: DecodeStats) -> None:
        self._frames = frames
        self.stats = stats

    def __next__(self) -> Frame:
        return next(self._frames)


class OpenCVFrameSource:
    """Decode one image or every Nth video frame, retaining original source numbering."""

    def __init__(
        self,
        sampling_interval: int = 1,
        *,
        max_image_bytes: int = 64 * 1024**2,
        max_video_bytes: int = 32 * 1024**3,
        max_pixels: int = 40_000_000,
    ) -> None:
        if type(sampling_interval) is not int or sampling_interval < 1:
            raise InvalidInputError("Frame sampling interval must be a positive integer")
        if min(max_image_bytes, max_video_bytes, max_pixels) < 1:
            raise InvalidInputError("Media size limits must be positive")
        self._sampling_interval = sampling_interval
        self._max_image_bytes = max_image_bytes
        self._max_video_bytes = max_video_bytes
        self._max_pixels = max_pixels

    @contextmanager
    def open(self, path: Path) -> Iterator[OpenCVFrames]:
        """Own the decoder and close the iterator when its context exits."""
        suffix = path.suffix.lower()
        is_image = suffix in IMAGE_SUFFIXES
        if not (is_image or suffix in VIDEO_SUFFIXES) or not path.is_file():
            raise InvalidInputError("Expected a supported local image or video file")
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise MediaProcessingError("Unable to inspect local media") from exc
        if not 0 < size <= (self._max_image_bytes if is_image else self._max_video_bytes):
            raise InvalidInputError("Media file is empty or exceeds the configured size limit")

        stats = DecodeStats()
        if is_image:
            yield from self._session(self._image_frames(path, stats), stats)
            return

        capture = cv2.VideoCapture()
        try:
            try:
                if not capture.open(str(path)):
                    raise MediaProcessingError(
                        "Video codec is unavailable or the video cannot be opened"
                    )
                fps = capture.get(cv2.CAP_PROP_FPS)
                if isfinite(fps) and 0.1 <= fps <= 1000.0:
                    stats.source_fps = fps
                count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                if isfinite(count) and count >= 1:
                    stats.reported_frames = round(count)
            except cv2.error as exc:
                raise MediaProcessingError("OpenCV could not open or inspect the video") from exc
            yield from self._session(self._video_frames(capture, path.name, stats), stats)
        finally:
            capture.release()

    @staticmethod
    def _session(
        frames: Generator[Frame, None, None], stats: DecodeStats
    ) -> Iterator[OpenCVFrames]:
        try:
            yield OpenCVFrames(frames, stats)
        finally:
            frames.close()
            if stats.end is DecodeEnd.NOT_FINISHED:
                stats.end = DecodeEnd.CLOSED_EARLY

    def _image_frames(self, path: Path, stats: DecodeStats) -> Generator[Frame, None, None]:
        try:
            image = read_image(path, max_bytes=self._max_image_bytes, max_pixels=self._max_pixels)
        except InvalidInputError as exc:
            stats.end = DecodeEnd.FAILED
            raise MediaProcessingError("Unable to decode a valid local image frame") from exc
        stats.decoded_frames = stats.sampled_frames = 1
        stats.end = DecodeEnd.EXHAUSTED
        yield Frame(image, FrameMetadata(path.name))

    def _video_frames(
        self, capture: cv2.VideoCapture, filename: str, stats: DecodeStats
    ) -> Generator[Frame, None, None]:
        origin_seconds = 0.0
        try:
            while True:
                success, decoded = capture.read()
                if not success:
                    break
                image = cast(ImageArray, decoded)
                _validate_dimensions(image, self._max_pixels)
                stats.decoded_frames += 1
                number = stats.decoded_frames
                position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if number == 1 and isfinite(position) and position >= 0.0:
                    origin_seconds = position
                timestamp = _record_timestamp(position - origin_seconds, stats)
                if (number - 1) % self._sampling_interval == 0:
                    stats.sampled_frames += 1
                    yield Frame(image, FrameMetadata(filename, number, timestamp))
            if not stats.decoded_frames:
                raise MediaProcessingError("Video contains no decodable frames")
        except (InvalidInputError, cv2.error, MediaProcessingError) as exc:
            stats.end = DecodeEnd.FAILED
            if isinstance(exc, MediaProcessingError):
                raise
            raise MediaProcessingError("Unable to decode a valid video frame") from exc
        stats.end = DecodeEnd.EXHAUSTED
        if stats.reported_frames is not None:
            if stats.decoded_frames < stats.reported_frames:
                stats.end = DecodeEnd.ENDED_BEFORE_REPORTED_COUNT
            elif stats.decoded_frames > stats.reported_frames:
                stats.end = DecodeEnd.DECODED_BEYOND_REPORTED_COUNT


def _record_timestamp(position: float, stats: DecodeStats) -> float | None:
    previous = stats.last_timestamp_seconds
    if isfinite(position) and (
        (previous is None and position > 0) or (previous is not None and position > previous)
    ):
        stats.decoder_timestamps += 1
    else:
        fps = stats.source_fps
        fallback = (stats.decoded_frames - 1) / fps if fps is not None else None
        if fallback is None or (previous is not None and fallback <= previous):
            stats.missing_timestamps += 1
            return None
        position = fallback
        stats.fps_fallback_timestamps += 1
    stats.last_timestamp_seconds = position
    return position
