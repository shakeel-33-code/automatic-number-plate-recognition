"""Stream local video verification and optionally write frame-aligned annotated MP4 files."""

import argparse
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from tempfile import mkdtemp, mkstemp
from time import perf_counter
from typing import Any

import cv2

from anpr.application.consensus import ConsensusPolicy, ConsensusStrategy
from anpr.application.exceptions import MediaProcessingError
from anpr.application.models import ImageArray
from anpr.application.tracking import IoUPlateTracker, TrackingPolicy
from anpr.application.video_processing import AnalyzedFrame, VideoProcessor
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.domain.exceptions import ANPRError
from anpr.infrastructure.media.opencv import VIDEO_SUFFIXES, OpenCVFrameSource
from anpr.infrastructure.recognition.factory import build_recognizer
from scripts.verify_recognition import build_detector
from scripts.verify_registration import build_registration_service

logger = logging.getLogger(__name__)


def _draw_label(image: ImageArray, label: str, x: int, y: int, scale: float) -> None:
    """Keep outlined overlay text within the visible frame."""
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, _), _ = cv2.getTextSize(label, font, scale, 1)
    if text_width > max(1, width - 8):
        scale *= max(1, width - 8) / text_width
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    point = (
        max(2, min(x, width - text_width - 3)),
        max(text_height + 2, min(y, height - baseline - 2)),
    )
    cv2.putText(image, label, point, font, scale, (0, 0, 0), 3)
    cv2.putText(image, label, point, font, scale, (255, 255, 255), 1)


def annotate_video(source: Path, destination: Path, analyses: Path) -> int:
    """Write every decoded frame once at source FPS; overlay sampled detections only."""
    writer: cv2.VideoWriter | None = None
    if destination.exists():
        raise FileExistsError(destination)
    descriptor, filename = mkstemp(
        suffix=".mp4", prefix="annotated_partial_", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(filename)
    count = 0
    try:
        with OpenCVFrameSource().open(source) as frames, analyses.open(encoding="utf-8") as lines:
            fps = frames.stats.source_fps
            if fps is None:
                raise MediaProcessingError("Annotated output requires valid source FPS")
            row = json.loads(line) if (line := lines.readline()) else None
            for frame in frames:
                image = frame.image.copy()
                height, width = image.shape[:2]
                if writer is None:
                    # Common MPEG-4 codecs require even dimensions.
                    if width % 2 or height % 2:
                        raise MediaProcessingError("Annotated MP4 requires even frame dimensions")
                    writer = cv2.VideoWriter(
                        str(temporary), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise MediaProcessingError("Unable to open annotated MP4 writer")
                    expected_shape = image.shape
                if image.shape != expected_shape:
                    raise MediaProcessingError("Video changes frame dimensions during annotation")
                number = frame.metadata.frame_number
                if row is not None and row["frame_number"] == number:
                    for plate in row["plates"]:
                        box = plate["box"]
                        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), (0, 240, 0), 2)
                        lines_text = [
                            f"T{plate['track_id']} det {plate['detection_confidence']:.2f} "
                            f"{plate['registration'] or 'unreadable'}",
                            f"OCR {plate['ocr_confidence']:.2f} votes {plate['support']} "
                            f"{plate['status']}",
                        ]
                        for index, label in enumerate(lines_text):
                            _draw_label(image, label, x1 - 3, max(32, y1 - 20) + 15 * index, 0.40)
                    message = f"Frame {number} | sampled | {len(row['plates'])} detections"
                    row = json.loads(line) if (line := lines.readline()) else None
                else:
                    message = f"Frame {number} | not sampled"
                _draw_label(image, message, 8, 20, 0.52)
                writer.write(image)
                count += 1
            if row is not None:
                raise MediaProcessingError("Annotation replay ended before analysis records")
        if writer is None:
            raise MediaProcessingError("No frames available for annotation")
        writer.release()
        writer = None
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise MediaProcessingError("Annotated video writer did not produce a file")
        temporary.rename(destination)
    finally:
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)
    return count


def _overlay_row(item: AnalyzedFrame) -> dict[str, Any]:
    plates = []
    for plate in item.plates:
        vote, observation = plate.consensus, plate.observation
        selected = vote.representative.registration.selected if vote.representative else None
        plates.append(
            {
                "track_id": observation.track_id,
                "box": asdict(observation.detection.bounding_box),
                "detection_confidence": observation.detection.confidence,
                "registration": selected.normalized_text if selected else None,
                "ocr_confidence": selected.ocr.confidence if selected else 0.0,
                "support": vote.support,
                "status": vote.status,
                "observation": asdict(observation),
            }
        )
    return {
        "frame_number": item.frame.metadata.frame_number,
        "timestamp_seconds": item.frame.metadata.video_timestamp_seconds,
        "plates": plates,
        "detection_ms": item.detection_ms,
        "ocr_ms": item.ocr_ms,
        "processing_ms": item.processing_ms,
        "ocr_calls": item.ocr_calls,
    }


def verify_source(
    path: Path,
    output: Path,
    processor: VideoProcessor,
    policy: ConsensusPolicy,
    sampling: int,
    *,
    annotated: bool,
) -> dict[str, Any]:
    """Record every sampled observation and finalized track incrementally."""
    directory = output / f"{path.stem}_sample_{sampling}"
    directory.mkdir(exist_ok=False)
    process = import_module("psutil").Process()
    peak_rss = process.memory_info().rss
    totals: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    strategies: Counter[str] = Counter()
    detection_ms = ocr_ms = processing_ms = 0.0
    started_at = datetime.now(UTC)
    start = perf_counter()
    with (
        OpenCVFrameSource(sampling).open(path) as frames,
        (directory / "frames.jsonl").open("x", encoding="utf-8") as observations,
        (directory / "tracks.jsonl").open("x", encoding="utf-8") as records,
        (directory / "consolidated.jsonl").open("x", encoding="utf-8") as consolidated,
    ):
        for item in processor.process(str(path.resolve()), frames):
            if isinstance(item, AnalyzedFrame):
                totals["detection_calls"] += 1
                totals["detections"] += len(item.plates)
                totals["ocr_calls"] += item.ocr_calls
                detection_ms += item.detection_ms
                ocr_ms += item.ocr_ms
                processing_ms += item.processing_ms
                observations.write(
                    json.dumps(_overlay_row(item), ensure_ascii=False, allow_nan=False) + "\n"
                )
                peak_rss = max(peak_rss, process.memory_info().rss)
            else:
                totals["tracks"] += 1
                totals["observations_consolidated"] += item.observation_count - 1
                comparisons = {
                    strategy.value: replace(policy, strategy=strategy).select(item.history)
                    for strategy in ConsensusStrategy
                }
                texts = {
                    strategy: (
                        vote.representative.registration.selected.normalized_text
                        if vote.representative and vote.representative.registration.selected
                        else None
                    )
                    for strategy, vote in comparisons.items()
                }
                strategies["comparable_tracks"] += 1
                strategies["all_agree"] += len(set(texts.values())) == 1
                processed_at = datetime.now(UTC)
                event = item.to_event(processed_at)
                row = {
                    **asdict(item),
                    "strategy_candidates": texts,
                    "processed_at_utc": processed_at.isoformat(),
                    "accepted_event": asdict(event) if event else None,
                }
                line = json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n"
                records.write(line)
                if item.duplicate_of is None:
                    totals["consolidated_records"] += 1
                    statuses[item.consensus.status] += 1
                    totals["accepted_events"] += event is not None
                    consolidated.write(line)
                else:
                    totals["duplicate_tracks_suppressed"] += 1
        stats = frames.stats
    elapsed = perf_counter() - start
    completed_at = datetime.now(UTC)
    annotations = None
    if annotated:
        annotations = annotate_video(path, directory / "annotated.mp4", directory / "frames.jsonl")
    summary = {
        "source": path.name,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "sampling_interval": sampling,
        "decode": asdict(stats),
        "decoded_duration_seconds": stats.decoded_duration_seconds,
        **{
            key: totals[key]
            for key in (
                "detection_calls",
                "detections",
                "ocr_calls",
                "tracks",
                "observations_consolidated",
                "duplicate_tracks_suppressed",
                "consolidated_records",
                "accepted_events",
            )
        },
        "final_statuses": dict(statuses),
        "strategies": dict(strategies),
        "mean_detection_ms": detection_ms / totals["detection_calls"]
        if totals["detection_calls"]
        else None,
        "mean_ocr_ms": ocr_ms / totals["ocr_calls"] if totals["ocr_calls"] else None,
        "mean_sampled_processing_ms": processing_ms / stats.sampled_frames
        if stats.sampled_frames
        else None,
        "elapsed_seconds": elapsed,
        "processing_fps": stats.sampled_frames / elapsed,
        "decoded_fps": stats.decoded_frames / elapsed,
        "peak_sampled_rss_mib": peak_rss / 2**20,
        "annotated_frames": annotations,
    }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--sampling", nargs="+", type=int)
    parser.add_argument("--annotated", action="store_true")
    parser.add_argument(
        "--excel", action="store_true", help="Export one workbook per sampling interval"
    )
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        configure_logging(settings.log_level)
        if any(path.suffix.lower() not in VIDEO_SUFFIXES for path in args.videos):
            raise MediaProcessingError("Verification expects local video paths")
        intervals = args.sampling or [settings.frame_sampling_interval]
        if any(interval < 1 for interval in intervals) or len(set(intervals)) != len(intervals):
            raise ValueError("Sampling intervals must be unique positive integers")
        started = perf_counter()
        reader = build_recognizer(settings)
        ocr_initialization_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        detector = build_detector(settings)
        detection_initialization_ms = (perf_counter() - started) * 1000
        consensus = ConsensusPolicy(
            settings.track_consensus_strategy,
            settings.track_consensus_minimum_support,
            settings.registration_minimum_confidence,
            settings.registration_automatic_acceptance,
        )
        tracking = TrackingPolicy(
            settings.tracking_iou_threshold,
            settings.tracking_max_gap_seconds,
            settings.tracking_max_gap_source_frames,
            settings.tracking_max_active_tracks,
        )
        processor = VideoProcessor(
            detector,
            build_registration_service(settings, reader),
            lambda: IoUPlateTracker(tracking),
            consensus,
            history_size=settings.track_observation_history,
            duplicate_window_seconds=settings.duplicate_suppression_window_seconds,
        )
        root = settings.output_dir / "video_verification"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="run_", dir=root))
        summaries = []
        for path in args.videos:
            for interval in intervals:
                summary = verify_source(
                    path, output, processor, consensus, interval, annotated=args.annotated
                )
                summaries.append(summary)
                print(
                    f"{path.name}, sample {interval}: {summary['detections']} detections, "
                    f"{summary['tracks']} tracks, {summary['processing_fps']:.2f} FPS",
                    flush=True,
                )
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "detector_device": detector.device,
                    "detection_model": settings.model_path.name,
                    "detection_confidence": settings.detection_confidence,
                    "input_resolution": settings.input_image_size,
                    "ocr_provider": settings.ocr_provider,
                    "ocr_device": reader.device,
                    "ocr_initialization_ms": ocr_initialization_ms,
                    "detector_initialization_ms": detection_initialization_ms,
                    "tracking": asdict(tracking),
                    "consensus": asdict(consensus),
                    "history_size": settings.track_observation_history,
                    "duplicate_window_seconds": settings.duplicate_suppression_window_seconds,
                    "runs": summaries,
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        if args.excel:
            from anpr.infrastructure.exporting.excel import ExcelResultExporter
            from scripts.export_artifacts import ArtifactReport

            for interval in intervals:
                report = ArtifactReport(
                    [], [output / f"{path.stem}_sample_{interval}" for path in args.videos]
                )
                destination = settings.excel_output_path
                if len(intervals) > 1:
                    destination = destination.with_name(
                        f"{destination.stem}_sample_{interval}.xlsx"
                    )
                ExcelResultExporter(destination, overwrite=settings.excel_overwrite).export_report(
                    report.records(), report.summary
                )
        print(f"Private artifacts: {output}")
        return 0
    except (ANPRError, OSError, ValueError, cv2.error) as exc:
        logger.error(
            "Video verification failed", extra={"context": {"error_type": type(exc).__name__}}
        )
        print(f"Video verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
