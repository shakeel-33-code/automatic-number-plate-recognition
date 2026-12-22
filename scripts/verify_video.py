"""Stream local video verification and optionally write frame-aligned annotated MP4 files."""

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import cv2

from anpr.application.consensus import ConsensusPolicy, ConsensusStrategy
from anpr.application.exceptions import MediaProcessingError
from anpr.application.tracking import TrackingPolicy
from anpr.application.video_processing import AnalyzedFrame, VideoProcessor
from anpr.bootstrap import build_detector, build_registration_service, build_video_processor
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.core.paths import source_identifier
from anpr.domain.exceptions import ANPRError
from anpr.infrastructure.media.annotation import annotate_video as annotate_video
from anpr.infrastructure.media.annotation import overlay_row as _overlay_row
from anpr.infrastructure.media.opencv import VIDEO_SUFFIXES, OpenCVFrameSource
from anpr.infrastructure.recognition.factory import build_recognizer

logger = logging.getLogger(__name__)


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
                totals["tracks"] += item.fragment_count
                totals["observations_consolidated"] += item.within_track_observations
                totals["duplicate_tracks_suppressed"] += item.suppressed_fragments
                comparisons = {
                    strategy.value: replace(policy, strategy=strategy).rank(
                        item.consensus.candidates
                    )
                    for strategy in ConsensusStrategy
                }
                representative = item.consensus.representative
                selected = representative.registration.selected if representative else None
                texts = {
                    strategy: ranked[0].text
                    if ranked
                    else (selected.normalized_text if selected else None)
                    for strategy, ranked in comparisons.items()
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
        stats = frames.stats
    elapsed = perf_counter() - start
    completed_at = datetime.now(UTC)
    annotations = None
    if annotated:
        annotations = annotate_video(path, directory / "annotated.mp4", directory / "frames.jsonl")
    summary = {
        "source": path.name,
        "source_id": source_identifier(path),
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
        processor = build_video_processor(
            settings, detector, build_registration_service(settings, reader)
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
