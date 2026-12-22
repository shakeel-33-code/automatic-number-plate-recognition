"""Controlled Phase 3.1 experiments on the local ANPR dataset."""

import argparse
import csv
import gc
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter
from typing import cast

import cv2
import numpy as np
import torch

from anpr.application.exceptions import DetectionError, ModelInitializationError
from anpr.application.models import ImageArray, validate_bgr_image
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.domain.models import BoundingBox, Detection
from anpr.infrastructure.detection.yolo import YOLOPlateDetector
from scripts.evaluation_media import (
    MAX_BYTES,
    MAX_PIXELS,
    REPEAT_ORIGINS,
    FrameSample,
    create_failure_contact_sheets,
    extract_video_samples,
    image_features,
    read_labeled_image,
    reconstruct_repeat_frame,
)
from scripts.evaluation_metrics import (
    ImageLabel,
    PredictionRecord,
    encode_detections,
    encode_records,
    evaluate_records,
    intersection_over_union,
    load_labels,
    load_prediction_records,
    match_detections,
    simulate_empty_detection_retry,
)
from scripts.verify_detection import _write_png, read_image

THRESHOLDS = (0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70)
RESOLUTIONS = (640, 960, 1280)
CACHE_THRESHOLD = 0.10
DIAGNOSTIC_THRESHOLD = 0.01


@dataclass
class ResolutionRun:
    resolution: int
    device: str = "unavailable"
    records: list[PredictionRecord] = field(default_factory=list)
    video_records: list[PredictionRecord] = field(default_factory=list)
    pilot_count: int = 0
    cold_ms: float | None = None
    peak_allocated_mib: float | None = None
    peak_reserved_mib: float | None = None
    free_before_mib: float | None = None
    oom: str | None = None


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as destination:
        json.dump(value, destination, indent=2, allow_nan=False)
        destination.write("\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_detector(
    settings: Settings, size: int, confidence: float, device: str | None = None
) -> YOLOPlateDetector:
    return YOLOPlateDetector(
        settings.model_path,
        confidence_threshold=confidence,
        iou_threshold=settings.detection_iou_threshold,
        image_size=size,
        device=device or settings.inference_device,
    )


def timed_detection(detector: YOLOPlateDetector, name: str, image: ImageArray) -> PredictionRecord:
    device = torch.device(detector.device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    detections = detector.detect(image)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return PredictionRecord(name, tuple(detections), (perf_counter() - started) * 1000)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_out_of_memory(error: BaseException) -> bool:
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, torch.OutOfMemoryError) or "out of memory" in str(current).lower():
            return True
        current = current.__cause__
    return False


def choose_pilot(
    baseline: Sequence[PredictionRecord], labels: Mapping[str, ImageLabel]
) -> list[str]:
    missed = sorted(record.filename for record in baseline if not record.detections)
    detected = sorted(
        (record.filename for record in baseline if record.detections),
        key=lambda name: (labels[name].box().width * labels[name].box().height, name),
    )
    # Retain every zero-detection case and a deterministic size-spanning control group.
    control_count = min(33, len(detected))
    controls = [
        detected[round(index * (len(detected) - 1) / max(control_count - 1, 1))]
        for index in range(control_count)
    ]
    return missed + controls


def run_resolution(
    settings: Settings,
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    pilot: Sequence[str],
    video_frames: Sequence[FrameSample],
    size: int,
    output: Path,
) -> ResolutionRun:
    """Run pilot images and video frames first, then extend the cache without reruns."""
    run = ResolutionRun(size)
    detector: YOLOPlateDetector | None = None
    device: torch.device | None = None
    try:
        detector = make_detector(settings, size, CACHE_THRESHOLD)
        run.device = detector.device
        device = torch.device(run.device)
        if device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            run.free_before_mib = free_bytes / 1024**2
            torch.cuda.reset_peak_memory_stats(device)
        warmup_image = read_labeled_image(dataset, labels[pilot[0]])
        run.cold_ms = timed_detection(detector, "warmup", warmup_image).detection_ms

        for name in pilot:
            run.records.append(
                timed_detection(detector, name, read_labeled_image(dataset, labels[name]))
            )
        run.pilot_count = len(run.records)
        for frame in video_frames:
            run.video_records.append(timed_detection(detector, frame.key, frame.image))
        pilot_metrics = evaluate_records(run.records, labels, threshold=0.50)
        print(
            f"{size}: pilot {run.pilot_count} images, F1={pilot_metrics.f1:.4f}, "
            f"{len(run.video_records)} video samples",
            flush=True,
        )

        completed = set(pilot)
        for name in sorted(labels):
            if name in completed:
                continue
            run.records.append(
                timed_detection(detector, name, read_labeled_image(dataset, labels[name]))
            )
            if len(run.records) % 100 == 0:
                print(f"{size}: {len(run.records)}/{len(labels)} images", flush=True)
    except (DetectionError, ModelInitializationError, RuntimeError) as exc:
        if not is_out_of_memory(exc):
            raise
        run.oom = str(exc.__cause__ or exc)
        print(f"{size}: GPU memory limit reached after {len(run.records)} images", flush=True)
    finally:
        if device is not None and device.type == "cuda":
            run.peak_allocated_mib = torch.cuda.max_memory_allocated(device) / 1024**2
            run.peak_reserved_mib = torch.cuda.max_memory_reserved(device) / 1024**2
        del detector
        clear_cuda()
    write_json(output / f"predictions_{size}_conf010.json", encode_records(run.records))
    write_json(output / f"video_predictions_{size}_conf010.json", encode_records(run.video_records))
    return run


def compare_predictions(first: Sequence[Detection], second: Sequence[Detection]) -> bool:
    return len(first) == len(second) and all(
        a.bounding_box == b.bounding_box and abs(a.confidence - b.confidence) < 1e-5
        for a, b in zip(first, second, strict=True)
    )


def positive_control(
    detector: YOLOPlateDetector,
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    baseline: Sequence[PredictionRecord],
    output: Path,
) -> dict[str, object]:
    """Encode a known positive slide to test the same decoder independently of traffic content."""
    record = max(
        (item for item in baseline if item.detections),
        key=lambda item: max(detection.confidence for detection in item.detections),
    )
    image = read_labeled_image(dataset, labels[record.filename])
    slide, truth = reconstruct_repeat_frame(image, labels[record.filename].box())
    directory = output / "video_frames" / "positive_control"
    directory.mkdir(parents=True)
    _write_png(directory / "lossless_slide.png", slide)
    video_path = directory / "positive_control.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter.fourcc(*"mp4v"), 25.0, (640, 480))
    try:
        if not writer.isOpened():
            raise ValueError("Unable to encode positive-control clip")
        for _ in range(3):
            writer.write(slide)
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Unable to decode positive-control clip")
        decoded = cast(ImageArray, frame)
    finally:
        capture.release()
    validate_bgr_image(decoded)
    path = directory / "decoded_frame.png"
    _write_png(path, decoded)
    decoded_png = read_image(path, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS)
    original = detector.detect(image)
    resized = detector.detect(slide)
    video = detector.detect(decoded)
    standalone = detector.detect(decoded_png)
    return {
        "source_image": record.filename,
        "original_detections": encode_detections(original),
        "lossless_slide_detections": encode_detections(resized),
        "decoded_video_detections": encode_detections(video),
        "standalone_png_detections": encode_detections(standalone),
        "video_png_pixels_equal": bool(np.array_equal(decoded, decoded_png)),
        "video_png_predictions_equal": compare_predictions(video, standalone),
        "transformed_truth_iou": max(
            (intersection_over_union(item.bounding_box, truth) for item in video), default=None
        ),
    }


def compare_video_paths(
    settings: Settings,
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    baseline: Sequence[PredictionRecord],
    frames: Sequence[FrameSample],
    output: Path,
) -> dict[str, object]:
    detector = make_detector(settings, 640, 0.50)
    try:
        original_results = {
            name: encode_detections(detector.detect(read_labeled_image(dataset, labels[name])))
            for name in sorted(set(REPEAT_ORIGINS.values()))
        }
        comparisons = []
        for frame in frames:
            video = detector.detect(frame.image)
            image = read_image(frame.saved_path, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS)
            standalone = detector.detect(image)
            comparisons.append(
                {
                    "source_filename": frame.source_filename,
                    "frame_number": frame.frame_number,
                    "shape": list(frame.image.shape),
                    "dtype": str(frame.image.dtype),
                    "pixel_equal": bool(np.array_equal(frame.image, image)),
                    "predictions_equal": compare_predictions(video, standalone),
                    "video_detections": encode_detections(video),
                    "standalone_detections": encode_detections(standalone),
                }
            )
        control = positive_control(detector, dataset, labels, baseline, output)
        return {
            "repeat_originals_at_baseline": original_results,
            "comparisons": comparisons,
            "positive_control": control,
        }
    finally:
        del detector
        clear_cuda()


def candidate_features(
    detections: Sequence[Detection], truth: BoundingBox
) -> dict[str, float | int | None]:
    matches = [
        (item.confidence, intersection_over_union(item.bounding_box, truth)) for item in detections
    ]
    valid = [(score, overlap) for score, overlap in matches if overlap >= 0.50]
    return {
        "candidate_count": len(detections),
        "max_confidence": max((score for score, _ in matches), default=None),
        "max_iou": max((overlap for _, overlap in matches), default=None),
        "best_matching_confidence": max((score for score, _ in valid), default=None),
    }


def effective_size(truth: BoundingBox, image: ImageArray, size: int) -> tuple[float, float]:
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    return truth.width * round(width * scale) / width, truth.height * round(height * scale) / height


def diagnose_failed_and_repeat(
    settings: Settings,
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    failures: Sequence[str],
    frames: Sequence[FrameSample],
    output: Path,
) -> tuple[dict[str, tuple[Detection, ...]], list[dict[str, object]]]:
    detector = make_detector(settings, 640, DIAGNOSTIC_THRESHOLD)
    low_candidates: dict[str, tuple[Detection, ...]] = {}
    repeat_rows: list[dict[str, object]] = []
    try:
        for name in failures:
            low_candidates[name] = tuple(detector.detect(read_labeled_image(dataset, labels[name])))
        for name in sorted(set(REPEAT_ORIGINS.values())):
            image = read_labeled_image(dataset, labels[name])
            truth = labels[name].box()
            slide, transformed = reconstruct_repeat_frame(image, truth)
            original_candidates = low_candidates.get(name)
            if original_candidates is None:
                original_candidates = tuple(detector.detect(image))
            for kind, pixels, box, candidates, frame_number, mae in (
                ("original", image, truth, original_candidates, None, None),
                ("lossless_resize", slide, transformed, tuple(detector.detect(slide)), None, None),
            ):
                repeat_rows.append(
                    repeat_row(name, kind, frame_number, pixels, box, candidates, mae)
                )
            for frame in frames:
                if (
                    frame.source_filename != "repeat_test.mp4"
                    or REPEAT_ORIGINS[frame.frame_number] != name
                ):
                    continue
                crop_diff = cv2.absdiff(
                    slide[transformed.y1 : transformed.y2, transformed.x1 : transformed.x2],
                    frame.image[transformed.y1 : transformed.y2, transformed.x1 : transformed.x2],
                )
                candidates = tuple(detector.detect(frame.image))
                repeat_rows.append(
                    repeat_row(
                        name,
                        "decoded_video",
                        frame.frame_number,
                        frame.image,
                        transformed,
                        candidates,
                        float(crop_diff.mean()),
                    )
                )
    finally:
        del detector
        clear_cuda()
    write_json(
        output / "failed_candidates_conf001.json",
        {name: encode_detections(items) for name, items in low_candidates.items()},
    )
    write_csv(output / "repeat_video_comparison.csv", repeat_rows)
    return low_candidates, repeat_rows


def repeat_row(
    filename: str,
    kind: str,
    frame_number: int | None,
    image: ImageArray,
    truth: BoundingBox,
    candidates: Sequence[Detection],
    compression_mae: float | None,
) -> dict[str, object]:
    height, width = image.shape[:2]
    effective_width, effective_height = effective_size(truth, image, 640)
    return {
        "source_image": filename,
        "input_kind": kind,
        "frame_number": frame_number,
        "width": width,
        "height": height,
        "plate_width_px": truth.width,
        "plate_height_px": truth.height,
        "effective_plate_width_at_640": effective_width,
        "effective_plate_height_at_640": effective_height,
        "plate_compression_mae": compression_mae,
        "detections_over_050": sum(item.confidence > 0.50 for item in candidates),
        **candidate_features(candidates, truth),
    }


def summarize_features(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    keys = (
        "image_width_px",
        "image_height_px",
        "plate_width_px",
        "plate_height_px",
        "plate_area_ratio",
        "plate_brightness",
        "image_brightness",
        "plate_laplacian_variance",
        "plate_contrast_std",
        "plate_aspect_ratio",
        "dominant_edge_angle_deg",
    )
    result: dict[str, object] = {"count": len(rows)}
    for key in keys:
        values = [float(value) for row in rows if isinstance((value := row[key]), (int, float))]
        if key == "dominant_edge_angle_deg":
            values = [abs(value) for value in values]
        result[key] = {"median": median(values) if values else None, "measured": len(values)}
    return result


def analyze_failures(
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    baseline: Sequence[PredictionRecord],
    low_candidates: Mapping[str, Sequence[Detection]],
    output: Path,
) -> dict[str, object]:
    rows = []
    missed_rows = []
    categories = {
        "matching_score_below_050": 0,
        "candidates_without_matching_iou": 0,
        "no_candidate_over_001": 0,
        "unexpected_score_over_050": 0,
    }
    for record in baseline:
        label = labels[record.filename]
        truth = label.box()
        image = read_labeled_image(dataset, label, verify_hash=True)
        matched = match_detections(record.detections, [truth]).tp
        features: dict[str, object] = {
            "filename": record.filename,
            "baseline_detections": len(record.detections),
            "baseline_matched": matched,
            **image_features(image, truth),
        }
        rows.append(features)
        if not record.detections:
            diagnostic = candidate_features(low_candidates[record.filename], truth)
            score = diagnostic["best_matching_confidence"]
            if isinstance(score, float):
                category = (
                    "matching_score_below_050" if score <= 0.50 else "unexpected_score_over_050"
                )
            elif diagnostic["candidate_count"]:
                category = "candidates_without_matching_iou"
            else:
                category = "no_candidate_over_001"
            categories[category] += 1
            missed_rows.append({**features, **diagnostic, "diagnostic_category": category})
    write_csv(output / "image_quality.csv", rows)
    write_csv(output / "failed_images.csv", missed_rows)
    sheets = create_failure_contact_sheets(
        dataset, labels, [str(row["filename"]) for row in missed_rows], low_candidates, output
    )
    detected = [row for row in rows if row["baseline_detections"]]
    height_bins = []
    for lower, upper in ((0, 15), (15, 25), (25, 40), (40, 1000)):
        group = [
            row
            for row in rows
            if isinstance(row["plate_height_px"], int) and lower < row["plate_height_px"] <= upper
        ]
        height_bins.append(
            {
                "lower_exclusive_px": lower,
                "upper_inclusive_px": upper,
                "images": len(group),
                "images_detected": sum(bool(row["baseline_detections"]) for row in group),
            }
        )
    return {
        "missed": summarize_features(missed_rows),
        "with_detections": summarize_features(detected),
        "categories": categories,
        "height_bins": height_bins,
        "contact_sheets": [str(path.relative_to(output)) for path in sheets],
    }


def cpu_comparison(
    settings: Settings,
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    gpu_records: Sequence[PredictionRecord],
    pilot: Sequence[str],
) -> dict[str, object]:
    names = [pilot[round(index * (len(pilot) - 1) / 9)] for index in range(10)]
    detector = make_detector(settings, 640, CACHE_THRESHOLD, "cpu")
    try:
        cold = timed_detection(detector, "warmup", read_labeled_image(dataset, labels[names[0]]))
        cpu_records = [
            timed_detection(detector, name, read_labeled_image(dataset, labels[name]))
            for name in names
        ]
        gpu_lookup = {item.filename: item for item in gpu_records}
        gpu_subset = [gpu_lookup[name] for name in names]
        return {
            "images": names,
            "cpu_cold_ms": cold.detection_ms,
            "cpu_mean_ms": sum(item.detection_ms for item in cpu_records) / len(names),
            "gpu_mean_ms": sum(item.detection_ms for item in gpu_subset) / len(names),
        }
    finally:
        del detector
        clear_cuda()


def write_additional_metrics(
    dataset: Path,
    labels: Mapping[str, ImageLabel],
    baseline: Sequence[PredictionRecord],
    runs: Sequence[ResolutionRun],
    output: Path,
) -> None:
    """Publish per-image matches, controlled video scores, and cached retry simulations."""
    match_rows: list[dict[str, object]] = []
    for record in baseline:
        truth = labels[record.filename].box()
        result = match_detections(record.detections, [truth])
        match_rows.append(
            {
                "filename": record.filename,
                "gt_x1": truth.x1,
                "gt_y1": truth.y1,
                "gt_x2": truth.x2,
                "gt_y2": truth.y2,
                "tp": result.tp,
                "fp": result.fp,
                "fn": result.fn,
                "matched_iou": result.matched_ious[0] if result.matched_ious else None,
                **candidate_features(record.detections, truth),
            }
        )
    write_csv(output / "baseline_matches.csv", match_rows)

    truths: dict[str, BoundingBox] = {}
    for number, name in REPEAT_ORIGINS.items():
        original = read_labeled_image(dataset, labels[name])
        _, truth = reconstruct_repeat_frame(original, labels[name].box())
        truths[f"repeat_test.mp4__frame_{number:06d}"] = truth
    video_rows: list[dict[str, object]] = []
    for run in runs:
        for record in run.video_records:
            if record.filename not in truths:
                continue
            truth = truths[record.filename]
            for threshold in THRESHOLDS:
                detections = record.at_threshold(threshold)
                result = match_detections(detections, [truth])
                video_rows.append(
                    {
                        "resolution": run.resolution,
                        "confidence": threshold,
                        "frame": record.filename,
                        "tp": result.tp,
                        "fp": result.fp,
                        "fn": result.fn,
                        "matched_iou": result.matched_ious[0] if result.matched_ious else None,
                        **candidate_features(detections, truth),
                    }
                )
    write_csv(output / "repeat_resolution_matches.csv", video_rows)

    completed = {run.resolution: run.records for run in runs if len(run.records) == len(labels)}
    retry_rows: list[dict[str, object]] = []
    if 640 in completed:
        primary = completed[640]
        retries = sum(not record.at_threshold(0.25) for record in primary)
        for size in (960, 1280):
            if size not in completed:
                continue
            for threshold in (0.25, 0.50):
                combined = simulate_empty_detection_retry(
                    primary, completed[size], primary_threshold=0.25, retry_threshold=threshold
                )
                retry_rows.append(
                    {
                        "primary_resolution": 640,
                        "primary_confidence": 0.25,
                        "retry_resolution": size,
                        "retry_confidence": threshold,
                        "images_retried": retries,
                        "timing_basis": "sum of cached warmed inference times",
                        **asdict(evaluate_records(combined, labels, threshold=0.0)),
                    }
                )
    write_csv(output / "empty_detection_retry_simulation.csv", retry_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("Dataset"))
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("output/detection_evaluation"))
    arguments = parser.parse_args()
    settings = Settings()
    configure_logging(settings.log_level)
    labels = load_labels(arguments.dataset)
    baseline = load_prediction_records(arguments.baseline_run / "images" / "results.json")
    baseline_summary = json.loads((arguments.baseline_run / "summary.json").read_text())
    if set(labels) != {record.filename for record in baseline}:
        raise ValueError("Baseline predictions and annotation manifest differ")
    if (
        (
            baseline_summary["input_size"]
            if "input_size" in baseline_summary
            else baseline_summary["image_size"]
        )
        != 640
        or baseline_summary["confidence_threshold"] != 0.50
        or baseline_summary["iou_threshold"] != settings.detection_iou_threshold
    ):
        raise ValueError("Baseline settings differ from the requested controlled experiment")
    for label in labels.values():
        read_labeled_image(arguments.dataset, label, verify_hash=True)

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        mkdtemp(prefix=f"run_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_", dir=arguments.output_dir)
    )
    print(f"Evaluation artifacts: {run_dir}", flush=True)
    hash_before = hashlib.sha256(settings.model_path.read_bytes()).hexdigest()
    baseline_metrics = evaluate_records(baseline, labels, threshold=0.50)
    alternate_metrics = evaluate_records(
        baseline, labels, threshold=0.50, one_based_inclusive=False
    )
    pilot = choose_pilot(baseline, labels)
    frames, video_audit = extract_video_samples(arguments.dataset, run_dir)
    write_json(run_dir / "video_decode_audit.json", video_audit)
    video_comparisons = compare_video_paths(
        settings, arguments.dataset, labels, baseline, frames, run_dir
    )
    write_json(run_dir / "video_path_comparison.json", video_comparisons)

    runs = [
        run_resolution(settings, arguments.dataset, labels, pilot, frames, size, run_dir)
        for size in RESOLUTIONS
    ]
    threshold_rows: list[dict[str, object]] = []
    pilot_rows: list[dict[str, object]] = []
    video_rows: list[dict[str, object]] = []
    memory_rows: list[dict[str, object]] = []
    for run in runs:
        memory_rows.append(
            {
                "resolution": run.resolution,
                "device": run.device,
                "images_completed": len(run.records),
                "cold_ms": run.cold_ms,
                "peak_allocated_mib": run.peak_allocated_mib,
                "peak_reserved_mib": run.peak_reserved_mib,
                "free_before_mib": run.free_before_mib,
                "oom": run.oom,
            }
        )
        if run.pilot_count == len(pilot):
            for threshold in THRESHOLDS:
                pilot_rows.append(
                    {
                        "resolution": run.resolution,
                        "confidence": threshold,
                        **asdict(
                            evaluate_records(
                                run.records[: run.pilot_count], labels, threshold=threshold
                            )
                        ),
                    }
                )
        if len(run.records) == len(labels):
            for threshold in THRESHOLDS:
                threshold_rows.append(
                    {
                        "resolution": run.resolution,
                        "confidence": threshold,
                        **asdict(evaluate_records(run.records, labels, threshold=threshold)),
                    }
                )
        for record in run.video_records:
            video_rows.append(
                {
                    "resolution": run.resolution,
                    "frame": record.filename,
                    "detection_ms": record.detection_ms,
                    "max_confidence": max(
                        (item.confidence for item in record.detections), default=None
                    ),
                    **{
                        f"count_conf_{int(threshold * 100):03d}": len(
                            record.at_threshold(threshold)
                        )
                        for threshold in THRESHOLDS
                    },
                }
            )
    write_csv(run_dir / "threshold_resolution_comparison.csv", threshold_rows)
    write_csv(run_dir / "pilot_comparison.csv", pilot_rows)
    write_csv(run_dir / "video_frame_thresholds.csv", video_rows)
    write_csv(run_dir / "inference_memory.csv", memory_rows)
    write_additional_metrics(arguments.dataset, labels, baseline, runs, run_dir)

    failures = [record.filename for record in baseline if not record.detections]
    low_candidates, repeat_rows = diagnose_failed_and_repeat(
        settings, arguments.dataset, labels, failures, frames, run_dir
    )
    failure_summary = analyze_failures(arguments.dataset, labels, baseline, low_candidates, run_dir)
    cached_640 = {record.filename: record for record in runs[0].records}
    baseline_differences = [
        record.filename
        for record in baseline
        if record.filename in cached_640
        and not compare_predictions(
            record.detections, cached_640[record.filename].at_threshold(0.50)
        )
    ]
    cpu_result = (
        cpu_comparison(settings, arguments.dataset, labels, runs[0].records, pilot)
        if len(runs[0].records) == len(labels)
        else None
    )
    hash_after = hashlib.sha256(settings.model_path.read_bytes()).hexdigest()
    if hash_before != hash_after:
        raise RuntimeError("Checkpoint hash changed during evaluation")
    overview = {
        "baseline": asdict(baseline_metrics),
        "baseline_alternate_coordinate_convention": asdict(alternate_metrics),
        "image_hashes_verified": len(labels),
        "annotation_convention": (
            "VOC one-based inclusive, alternate zero-based half-open sensitivity"
        ),
        "pilot_count": len(pilot),
        "pilot_zero_detection_cases": len(failures),
        "baseline_cached_prediction_differences": len(baseline_differences),
        "baseline_cached_difference_files": baseline_differences,
        "threshold_resolution_metrics": threshold_rows,
        "pilot_metrics": pilot_rows,
        "memory": memory_rows,
        "failure_analysis": failure_summary,
        "video_decode": video_audit,
        "video_comparison": video_comparisons,
        "repeat_comparison": repeat_rows,
        "cpu_gpu_comparison": cpu_result,
        "checkpoint_sha256": hash_after,
        "nms_iou": settings.detection_iou_threshold,
    }
    write_json(run_dir / "evaluation_results.json", overview)
    print(f"Evaluation completed: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
