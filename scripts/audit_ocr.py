"""Audit Phase 4 labels, input pixels, scores and geometry before benchmarking OCR."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from anpr.application.models import ImageArray
from anpr.application.plate_extraction import extract_plate
from anpr.application.recognition import select_candidate
from anpr.domain.models import BoundingBox, Detection, OCRResult
from scripts.evaluation_media import MAX_BYTES, MAX_PIXELS, read_labeled_image
from scripts.evaluation_metrics import load_labels
from scripts.recognition_metrics import (
    evaluate_recognition,
    load_reference_texts,
    matched_prediction_index,
    normalize_for_evaluation,
)
from scripts.verify_detection import read_image


def from_artifact(value: dict[str, Any] | None) -> OCRResult | None:
    if value is None:
        return None
    result = OCRResult(value["raw_text"], value["confidence"])
    if normalize_for_evaluation(result.raw_text) != value["normalized_for_evaluation"]:
        raise ValueError("Cached OCR normalization disagrees with the current scorer")
    return result


def check_outcome(outcome: dict[str, Any], threshold: float) -> OCRResult | None:
    original = from_artifact(outcome["original"])
    enhanced = from_artifact(outcome["enhanced"])
    selected = from_artifact(outcome["selected"])
    should_retry = original is None or original.confidence < threshold
    if (
        bool(outcome["retried"]) != should_retry
        or select_candidate(original, enhanced, threshold) != selected
    ):
        raise ValueError("Cached OCR acceptance or retry differs from the current policy")
    return selected


def crop_quality(image: ImageArray, box: BoundingBox) -> dict[str, int | float | str]:
    """Measure native unpadded crop geometry and grayscale quality proxies."""
    pixels = image[box.y1 : box.y2, box.x1 : box.x2]
    gray = cast(ImageArray, cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY))
    ratio = box.width / box.height
    return {
        "width": box.width,
        "height": box.height,
        "aspect_ratio": ratio,
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "layout_proxy": "wide" if ratio >= 2.5 else "compact",
    }


def compare_crop(path: Path, image: ImageArray, box: BoundingBox, padding: float) -> None:
    recorded = read_image(path, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS)
    if not np.array_equal(recorded, extract_plate(image, box, padding)):
        raise ValueError(f"Recorded crop pixels disagree with source pixels for {path.name}")


def choose_pilot(cases: list[dict[str, Any]], previous_pilot: set[str]) -> list[str]:
    """Cover the height range and sharpness ordering without using OCR scores or labels."""
    ordered = sorted(
        (row for row in cases if row["filename"] not in previous_pilot),
        key=lambda row: (row["gt_quality"]["height"], row["gt_quality"]["laplacian_variance"]),
    )
    return [ordered[(index * len(ordered)) // 50]["filename"] for index in range(50)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("Dataset"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = args.baseline
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    phase4 = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (baseline / "evaluation_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    texts = load_reference_texts(args.dataset)
    labels = load_labels(args.dataset)
    names = {row["filename"] for row in records}
    if labels.keys() != texts.keys() or labels.keys() != names or len(records) != len(names):
        raise ValueError("Reference and evaluation filenames must match one to one")

    gt_predictions: dict[str, OCRResult | None] = {}
    predicted: dict[str, OCRResult | None] = {}
    cases: list[dict[str, Any]] = []
    alternate_match_changes = verified_detections = 0
    duplicate_input_hashes: Counter[str] = Counter()

    for row in records:
        name = row["filename"]
        if (
            texts[name] != row["reference_text"]
            or normalize_for_evaluation(texts[name]) != row["normalized_reference"]
        ):
            raise ValueError("Cached labels disagree with the annotation manifest")
        label = labels[name]
        duplicate_input_hashes[label.sha256] += 1
        image = read_labeled_image(args.dataset, label, verify_hash=True)
        truth = label.box()
        alternate = label.box(one_based_inclusive=False)
        gt = row["ground_truth"]
        gt_file = baseline / "ground_truth/plate_crops" / gt["original_crop"]
        compare_crop(gt_file, image, truth, phase4["crop_padding"])
        gt_predictions[name] = check_outcome(gt["outcome"], phase4["ocr_confidence"])

        plates = row["predicted"]["plates"]
        detections = [
            Detection(BoundingBox(*item["bounding_box"]), item["confidence"]) for item in plates
        ]
        index = matched_prediction_index(detections, truth)
        if index != row["predicted"]["matched_index"]:
            raise ValueError("Saved detection correspondence differs from IoU recomputation")
        alternate_match_changes += index != matched_prediction_index(detections, alternate)
        for detection, plate in zip(detections, plates, strict=True):
            path = baseline / "predicted/plate_crops" / plate["original_crop"]
            compare_crop(path, image, detection.bounding_box, phase4["crop_padding"])
            check_outcome(plate["recognition"], phase4["ocr_confidence"])
            verified_detections += 1
        match = plates[index] if index is not None else None
        pred_file = baseline / "predicted/plate_crops" / match["original_crop"] if match else None
        if match is not None:
            predicted[name] = from_artifact(match["recognition"]["selected"])
        cases.append(
            {
                "filename": name,
                "reference": texts[name],
                "gt_crop": str(gt_file),
                "pred_crop": str(pred_file) if pred_file is not None else None,
                "gt_quality": crop_quality(image, truth),
                "pred_quality": crop_quality(image, detections[index].bounding_box)
                if index is not None
                else None,
                "gt_baseline": gt["outcome"],
                "pred_baseline": match["recognition"] if match else None,
                "detection_ms": row["predicted"]["detection_ms"],
            }
        )

    gt_metrics = asdict(evaluate_recognition(texts, gt_predictions))
    e2e_metrics = asdict(evaluate_recognition(texts, predicted))
    if gt_metrics != phase4["ground_truth"] or e2e_metrics != phase4["end_to_end"]:
        raise ValueError("Recomputed Phase 4 metrics differ from saved metrics")
    previous = json.loads((baseline / "pilot_comparison.json").read_text(encoding="utf-8"))
    pilot = choose_pilot(cases, set(previous["images"]))
    for name, contents in {
        "cases.json": cases,
        "pilot.json": pilot,
        "audit.json": {
            "source_images_verified": len(records),
            "distinct_source_hashes": len(duplicate_input_hashes),
            "reference_crops_pixel_verified": len(records),
            "predicted_crops_pixel_verified": verified_detections,
            "alternate_convention_changes_match": alternate_match_changes,
            "ground_truth": gt_metrics,
            "end_to_end": e2e_metrics,
            "earlier_phase4_latency": phase4["mean_measured_pipeline_wall_ms_remaining_images"],
        },
    }.items():
        with (output / name).open("x", encoding="utf-8") as target:
            json.dump(contents, target, indent=2, allow_nan=False)
    print(f"Audited {len(records)} source images and {verified_detections} predicted crops")


if __name__ == "__main__":
    main()
