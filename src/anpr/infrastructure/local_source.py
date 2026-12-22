"""Transactional source staging, media artifacts, and incremental report records."""

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import BinaryIO

import cv2
from pydantic import TypeAdapter

from anpr.application.batch import CompletedSource, SourceProgress, SourceStatistics
from anpr.application.exceptions import MediaProcessingError
from anpr.application.models import Frame
from anpr.application.plate_extraction import extract_plate
from anpr.application.reporting import ReportRecord
from anpr.application.video_processing import AnalyzedFrame
from anpr.bootstrap import ProcessingDependencies
from anpr.domain.models import Detection
from anpr.infrastructure.media.annotation import annotate_image, annotate_video, overlay_row, write_png
from anpr.infrastructure.media.opencv import VIDEO_SUFFIXES

logger = logging.getLogger(__name__)
_RECORD = TypeAdapter(ReportRecord)


class LocalSourceProcessor:
    """Stage a completed source on disk before allowing its records into the workbook."""

    def __init__(self, dependencies: ProcessingDependencies, run_directory: Path, total_sources: int,
                 progress: Callable[[SourceProgress], None], *, annotate: bool, save_crops: bool,
                 crop_padding: float) -> None:
        self._dependencies = dependencies
        self._run = run_directory.resolve()
        self._total = total_sources
        self._progress = progress
        self._annotate = annotate
        self._save_crops = save_crops
        self._padding = crop_padding

    @contextmanager
    def open(self, path: Path, index: int) -> Iterator[CompletedSource]:
        stats = SourceStatistics(video=path.suffix.lower() in VIDEO_SUFFIXES)
        started = perf_counter()
        with TemporaryDirectory(prefix=".source-", dir=self._run) as temporary:
            stage = Path(temporary)
            spool = stage / "records.jsonl"
            try:
                with spool.open("xb") as records:
                    if stats.video:
                        self._video(path, index, stage, records, stats, started)
                    else:
                        self._image(path, stage, records, stats)
                self._publish(stage, index, path, stats.video)
            except cv2.error as exc:
                raise MediaProcessingError("OpenCV failed during source processing") from exc
            stats.duration_seconds = perf_counter() - started
            yield CompletedSource(self._read(spool), stats)

    @staticmethod
    def _record(stream: BinaryIO, record: ReportRecord, stats: SourceStatistics) -> None:
        stream.write(_RECORD.dump_json(record) + b"\n")
        stats.statuses[record.status] += 1

    @staticmethod
    def _read(path: Path) -> Iterator[ReportRecord]:
        with path.open("rb") as source:
            for line in source:
                yield _RECORD.validate_json(line)

    def _image(self, path: Path, stage: Path, records: BinaryIO, stats: SourceStatistics) -> None:
        with self._dependencies.media.open(path) as frames:
            frame = next(frames)
            analyzed = self._dependencies.images.process(frame)
            stats.detection_calls = 1
            stats.detection_ms = analyzed.detection_ms
            stats.detections = len(analyzed.plates)
            for plate in analyzed.plates:
                outcome = plate.outcome
                stats.ocr_calls += 1 + (outcome.refinement is not None)
                stats.ocr_ms += outcome.initial.ocr_ms + (outcome.refinement.ocr_ms if outcome.refinement else 0)
                self._record(records, ReportRecord.from_image(frame.metadata, plate.detection, outcome.decision,
                                                               plate.processed_at_utc), stats)
            if self._annotate:
                annotate_image(analyzed, stage / "annotated.png")
            self._crops(stage, frame, [plate.detection for plate in analyzed.plates])

    def _video(self, path: Path, index: int, stage: Path, records: BinaryIO,
               stats: SourceStatistics, started: float) -> None:
        overlay_path = stage / "overlay.jsonl"
        with self._dependencies.media.open(path) as frames, overlay_path.open("x", encoding="utf-8") as overlays:
            for item in self._dependencies.videos.process(str(path.resolve()), frames):
                if isinstance(item, AnalyzedFrame):
                    stats.detection_calls += 1
                    stats.detection_ms += item.detection_ms
                    stats.detections += len(item.plates)
                    stats.ocr_calls += item.ocr_calls
                    stats.ocr_ms += item.ocr_ms
                    if self._annotate:
                        overlays.write(json.dumps(overlay_row(item), allow_nan=False) + "\n")
                    self._crops(stage, item.frame, [plate.observation.detection for plate in item.plates])
                    self._progress(SourceProgress(index, self._total, path.name, "frame",
                        frames.stats.sampled_frames, frames.stats.decoded_frames, frames.stats.reported_frames,
                        stats.detections, stats.ocr_calls, perf_counter() - started))
                else:
                    stats.tracks += 1
                    stats.observations_consolidated += item.observation_count - 1
                    record = ReportRecord.from_track(item, datetime.now(UTC))
                    if record is None:
                        stats.duplicate_tracks += 1
                    else:
                        self._record(records, record, stats)
            stats.decoded_frames = frames.stats.decoded_frames
            stats.sampled_frames = frames.stats.sampled_frames
            stats.decode_end = frames.stats.end.value
        if self._annotate:
            count = annotate_video(path, stage / "annotated.mp4", overlay_path)
            if count != stats.decoded_frames:
                raise MediaProcessingError("Annotated video frame count changed during replay")

    def _crops(self, stage: Path, frame: Frame, detections: Sequence[Detection]) -> None:
        if not self._save_crops or not detections:
            return
        directory = stage / "plate_crops"
        directory.mkdir(exist_ok=True)
        number = frame.metadata.frame_number or 1
        for index, detection in enumerate(detections, 1):
            crop = extract_plate(frame.image, detection.bounding_box, self._padding)
            write_png(directory / f"frame_{number:09d}_plate_{index:03d}.png", crop)

    def _publish(self, stage: Path, index: int, source: Path, video: bool) -> None:
        # Use a source ordinal in every artifact name, including when basenames repeat.
        stem = f"{index:05d}_{source.stem[:48]}"
        pairs: list[tuple[Path, Path]] = []
        suffix = ".mp4" if video else ".png"
        annotation = stage / f"annotated{suffix}"
        if annotation.exists():
            pairs.append((annotation, self._run / "annotated" / ("videos" if video else "images") / f"{stem}{suffix}"))
        crops = stage / "plate_crops"
        if crops.exists():
            pairs.append((crops, self._run / "plate_crops" / stem))
        published = []
        try:
            for original, target in pairs:
                if not original.resolve().is_relative_to(self._run) or not target.resolve().is_relative_to(self._run):
                    raise MediaProcessingError("Artifact path is outside its run directory")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise FileExistsError(target)
                original.rename(target)
                published.append((original, target))
        except OSError:
            for original, target in reversed(published):
                try:
                    target.rename(original)
                except OSError:
                    logger.warning("Could not roll back an incomplete optional artifact")
            raise
