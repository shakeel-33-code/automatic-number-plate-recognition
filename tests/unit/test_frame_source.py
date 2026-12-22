"""Verify local media decoding, source timestamps and context-managed cleanup."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr.application.exceptions import InvalidInputError, MediaProcessingError
from anpr.application.interfaces import FrameSource
from anpr.application.models import ImageArray
from anpr.infrastructure.media.opencv import DecodeEnd, OpenCVFrameSource
from scripts.verify_video import annotate_video


class FakeCapture:
    def __init__(self, timestamps: list[float], fps: float = 10.0, reported: int = 0) -> None:
        self.timestamps = timestamps
        self.fps = fps
        self.reported = reported
        self.index = 0
        self.released = False
        self.opens = True
        self.corrupt = False

    def open(self, path: str) -> bool:
        return self.opens

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FPS:
            return self.fps
        if property_id == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.reported)
        return self.timestamps[self.index - 1]

    def read(self) -> tuple[bool, ImageArray | None]:
        if self.index == len(self.timestamps):
            return False, None
        self.index += 1
        return True, np.full((4, 6, 3), self.index, dtype=np.uint8) if not self.corrupt else None

    def release(self) -> None:
        self.released = True


def fake_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture: FakeCapture) -> Path:
    path = tmp_path / "local.mp4"
    path.write_bytes(b"fake video")
    monkeypatch.setattr(cv2, "VideoCapture", lambda: capture)
    return path


def test_sampled_frames_preserve_number_timestamp_and_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = FakeCapture([0, 100, 200, 300, 400, 500], reported=6)
    source = OpenCVFrameSource(3)
    path = fake_video(tmp_path, monkeypatch, capture)
    with source.open(path) as frames:
        assert capture.index == 0
        first = next(frames)
        second = next(frames)
        assert first.metadata.frame_number == 1
        assert second.metadata.frame_number == 4
        assert second.metadata.video_timestamp_seconds == pytest.approx(0.3)
        assert int(first.image[0, 0, 0]) == 1
        assert list(frames) == []
        assert frames.stats.decoded_frames == 6
        assert frames.stats.sampled_frames == 2
        assert frames.stats.end is DecodeEnd.EXHAUSTED
        assert frames.stats.decoded_duration_seconds == pytest.approx(0.6)
    assert capture.released


def test_invalid_timing_stays_explicit_and_fallback_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = FakeCapture([0, 0, 0], fps=0, reported=5)
    path = fake_video(tmp_path, monkeypatch, capture)
    with OpenCVFrameSource().open(path) as frames:
        assert [frame.metadata.video_timestamp_seconds for frame in frames] == [None] * 3
        assert frames.stats.missing_timestamps == 3
        assert frames.stats.end is DecodeEnd.ENDED_BEFORE_REPORTED_COUNT
        assert frames.stats.decoded_duration_seconds is None
    assert capture.released
    capture = FakeCapture([0, 100, 100, 400], fps=10)
    path = fake_video(tmp_path, monkeypatch, capture)
    with OpenCVFrameSource().open(path) as frames:
        assert [frame.metadata.video_timestamp_seconds for frame in frames] == pytest.approx(
            [0, 0.1, 0.2, 0.4]
        )
        assert frames.stats.fps_fallback_timestamps == 2


def test_early_exit_closes_iterator_and_releases_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = FakeCapture([0, 100, 200])
    path = fake_video(tmp_path, monkeypatch, capture)
    with OpenCVFrameSource().open(path) as frames:
        next(frames)
    assert capture.released and frames.stats.end is DecodeEnd.CLOSED_EARLY
    assert list(frames) == []


@pytest.mark.parametrize("failure", ["no_frames", "open", "corrupt", "consumer"])
def test_failure_releases_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    capture = FakeCapture([] if failure == "no_frames" else [0, 100])
    capture.opens = failure != "open"
    capture.corrupt = failure == "corrupt"
    path = fake_video(tmp_path, monkeypatch, capture)
    with (
        pytest.raises(RuntimeError if failure == "consumer" else MediaProcessingError),
        OpenCVFrameSource().open(path) as frames,
    ):
        for _ in frames:
            if failure == "consumer":
                raise RuntimeError("consumer failure")
    assert capture.released


def test_image_contract_and_corrupted_media(tmp_path: Path) -> None:
    source: FrameSource = OpenCVFrameSource(5)
    path = tmp_path / "car.png"
    assert cv2.imwrite(str(path), np.zeros((10, 14, 3), dtype=np.uint8))
    with source.open(path) as frames:
        records = list(frames)
    assert len(records) == 1 and records[0].image.shape == (10, 14, 3)
    assert records[0].metadata.frame_number is None
    path.write_bytes(b"corrupt image")
    with pytest.raises(MediaProcessingError), source.open(path) as frames:
        next(frames)
    with pytest.raises(InvalidInputError), source.open(tmp_path / "unknown.txt"):
        pass


def test_real_local_avi_and_sampled_frame_count(tmp_path: Path) -> None:
    path = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (32, 24))
    try:
        assert writer.isOpened()
        for index in range(7):
            writer.write(np.full((24, 32, 3), index * 20, dtype=np.uint8))
    finally:
        writer.release()
    with OpenCVFrameSource(3).open(path) as frames:
        decoded = list(frames)
        assert frames.stats.decoded_frames == 7
    assert [item.metadata.frame_number for item in decoded] == [1, 4, 7]
    assert all(item.image.shape == (24, 32, 3) for item in decoded)
    analyses = tmp_path / "analyses.jsonl"
    analyses.write_text(
        "\n".join(json.dumps({"frame_number": number, "plates": []}) for number in (1, 4, 7)),
        encoding="utf-8",
    )
    annotated = tmp_path / "annotated.mp4"
    assert annotate_video(path, annotated, analyses) == 7
    with OpenCVFrameSource().open(annotated) as frames:
        assert len(list(frames)) == 7
        assert frames.stats.source_fps == pytest.approx(10)
        assert frames.stats.decoded_duration_seconds == pytest.approx(0.7)
    with pytest.raises(FileExistsError):
        annotate_video(path, annotated, analyses)
