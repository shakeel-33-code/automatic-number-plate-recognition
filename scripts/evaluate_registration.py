"""Score registration policy and selective crop retries against the cached Phase 4.1 run."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any, TypedDict

from anpr.application.registration_decision import (
    DecisionStatus,
    RecognitionDecisionPolicy,
    RegistrationDecision,
)
from anpr.application.registration_recognition import CropPadding, RegistrationRecognitionService
from anpr.core.config import Settings
from anpr.domain.models import BoundingBox, OCRResult
from anpr.domain.registration import RegistrationPolicy
from anpr.infrastructure.recognition.factory import build_recognizer
from scripts.benchmark_ocr import read_crop
from scripts.evaluation_metrics import intersection_over_union, load_labels
from scripts.recognition_metrics import edit_distance, normalize_for_evaluation

VARIANTS = {
    "unpad": CropPadding(0.0, 0.0),
    "wide": CropPadding(0.08, 0.03),
    "tall": CropPadding(0.03, 0.08),
}


@dataclass(frozen=True, slots=True)
class Case:
    filename: str
    truth: str
    box: BoundingBox | None
    reference_box: BoundingBox
    primary: OCRResult | None
    reference_read: OCRResult | None
    cached_ms: float


def read_result(entry: dict[str, Any] | None) -> OCRResult | None:
    result = entry["result"] if entry is not None else None
    return OCRResult(result["raw_text"], result["confidence"]) if result is not None else None


def load_cases(phase: Path, baseline: Path, dataset: Path) -> tuple[list[Case], set[str]]:
    raw = json.loads((phase / "paddleocr_full.json").read_text(encoding="utf-8"))
    if raw["provider"] != "paddleocr" or raw["device"] != "cpu":
        raise ValueError("Expected the cached Phase 4.1 CPU PaddleOCR run")
    predictions = {row["filename"]: row for row in raw["records"]}
    sources = load_labels(dataset)
    cases = []
    with (baseline / "evaluation_results.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            name = row["filename"]
            candidate = row["predicted"]
            index = candidate["matched_index"]
            pred = predictions[name]["pred"]
            if (pred is None) != (index is None):
                raise ValueError("Cached OCR is inconsistent with the audited box correspondence")
            cases.append(
                Case(
                    name,
                    normalize_for_evaluation(row["reference_text"]),
                    BoundingBox(*candidate["plates"][index]["bounding_box"])
                    if index is not None
                    else None,
                    sources[name].box(),
                    read_result(pred),
                    read_result(predictions[name]["gt"]),
                    candidate["detection_ms"] + (pred["ocr_ms"] if pred else 0.0),
                )
            )
    if {row.filename for row in cases} != sources.keys() or len(cases) != len(sources):
        raise ValueError("Evaluation inputs must cover each source annotation once")
    pilot = set(json.loads((phase / "pilot.json").read_text(encoding="utf-8")))
    return cases, pilot


def working_text(decision: RegistrationDecision, *, suggestions: bool = False) -> str:
    """Project a supported read or a unique, conflict-free review suggestion for scoring."""
    selected = decision.selected
    if selected is not None and selected.supported:
        return selected.normalized_text
    if suggestions and len(decision.corrections) == 1:
        original, retry = decision.primary, decision.retry
        if original is None or retry is None or original.normalized_text == retry.normalized_text:
            return decision.corrections[0].text
    return ""


def score(rows: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    """Score on every reference and count exact changes against the raw OCR baseline."""
    count = len(rows)
    baseline = [row["texts"]["A"] == row["reference"] for row in rows]
    texts = [row["texts"][stage] for row in rows]
    exact = [text == row["reference"] for text, row in zip(texts, rows, strict=True)]
    character_count = sum(len(row["reference"]) for row in rows)
    errors = sum(
        edit_distance(row["reference"], text) for text, row in zip(texts, rows, strict=True)
    )
    statuses = [row["status"].get(stage) for row in rows]
    totals = Counter(statuses)
    accepted = totals[DecisionStatus.ACCEPTED]
    accepted_correct = sum(
        result and status == DecisionStatus.ACCEPTED
        for result, status in zip(exact, statuses, strict=True)
    )
    retries = [row["retry"] for row in rows if row["retry"] is not None and stage in "EFG"]
    suggestions = [row["suggestions"].get(stage, "") for row in rows]
    applied = [(text, row) for text, row in zip(suggestions, rows, strict=True) if text]
    return {
        "images": count,
        "exact": sum(exact),
        "exact_accuracy": sum(exact) / count,
        "character_errors": errors,
        "reference_characters": character_count,
        "character_error_rate": errors / character_count,
        "coverage": sum(bool(text) for text in texts) / count,
        "working_text_precision": sum(exact) / sum(bool(text) for text in texts)
        if any(texts)
        else None,
        "accepted": accepted if None not in totals else None,
        "accepted_precision": accepted_correct / accepted if accepted else None,
        "review": totals[DecisionStatus.REVIEW_REQUIRED] if None not in totals else None,
        "review_rate": totals[DecisionStatus.REVIEW_REQUIRED] / count
        if None not in totals
        else None,
        "rejected": totals[DecisionStatus.REJECTED] if None not in totals else None,
        "rejection_rate": totals[DecisionStatus.REJECTED] / count if None not in totals else None,
        "unreadable": totals[DecisionStatus.UNREADABLE] if None not in totals else None,
        "gains_vs_A": sum(
            after and not before for before, after in zip(baseline, exact, strict=True)
        ),
        "losses_vs_A": sum(
            before and not after for before, after in zip(baseline, exact, strict=True)
        ),
        "suggestions_projected": len(applied),
        "suggestions_exact": sum(text == row["reference"] for text, row in applied),
        "suggestions_wrong": sum(text != row["reference"] for text, row in applied),
        "retry_count": len(retries),
        "mean_extra_ocr_ms_per_retry": mean(row["ocr_ms"] for row in retries) if retries else None,
        "mean_extra_ocr_ms_per_image": sum(row["ocr_ms"] for row in retries) / count,
        "mean_pipeline_component_sum_ms": mean(
            row["cached_ms"]
            + row["decision_ms"][stage]
            + (
                row["retry"]["ocr_ms"] + row["retry"]["extraction_ms"]
                if row["retry"] is not None and stage in "EFG"
                else 0
            )
            for row in rows
        ),
    }


def evaluate_case(
    case: Case,
    dataset: Path,
    policy: RecognitionDecisionPolicy,
    service: RegistrationRecognitionService,
) -> dict[str, Any]:
    started = perf_counter()
    primary = policy.assess(case.primary)
    normalization_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    original = policy.decide(primary, include_corrections=False)
    validation_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    supervised = policy.decide(primary)
    suggestions_ms = (perf_counter() - started) * 1000
    retry = None
    if case.box is not None and policy.needs_refinement(primary):
        image = read_crop(dataset / "images" / case.filename)
        retry = service.refine(image, case.box, primary)
    started = perf_counter()
    refined = policy.decide(primary, retry.attempt if retry else None, include_corrections=False)
    refinement_decision_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    combined = policy.decide(primary, retry.attempt if retry else None)
    combined_decision_ms = (perf_counter() - started) * 1000
    c, d = working_text(original), working_text(supervised, suggestions=True)
    e, f = working_text(refined), working_text(combined, suggestions=True)
    return {
        "filename": case.filename,
        "reference": case.truth,
        "cached_ms": case.cached_ms,
        "retry": asdict(retry) if retry else None,
        "decisions": {"D": asdict(supervised), "F": asdict(combined)},
        "texts": {
            "A": normalize_for_evaluation(case.primary.raw_text if case.primary else None),
            "B": primary.normalized_text if primary else "",
            "C": c,
            "D": d,
            "E": e,
            "F": f,
            "G": combined.selected.normalized_text if combined.selected else "",
        },
        "suggestions": {"D": d if d != c else "", "F": f if f != e else ""},
        "status": {
            "C": original.status,
            "D": supervised.status,
            "E": refined.status,
            "F": combined.status,
            "G": combined.status,
        },
        "decision_ms": {
            "A": 0.0,
            "B": normalization_ms,
            "C": normalization_ms + validation_ms,
            "D": normalization_ms + suggestions_ms,
            "E": normalization_ms + refinement_decision_ms,
            "F": normalization_ms + combined_decision_ms,
            "G": normalization_ms + combined_decision_ms,
        },
    }


class CropGeometry(TypedDict):
    filename: str
    cohort: str
    iou: float
    reference_area_outside_detector: float
    detector_area_outside_reference: float
    horizontal_center_offset_px: float
    vertical_center_offset_px: float
    left_inset_px: int
    right_inset_px: int
    top_inset_px: int
    bottom_inset_px: int
    reference_aspect_ratio: float
    detector_aspect_ratio: float


def crop_geometry(cases: list[Case], output: Path) -> dict[str, dict[str, float | int]]:
    """Measure edge intrusion and excess background in matched native detector boxes."""
    rows: list[CropGeometry] = []
    for case in cases:
        ref, box = case.reference_box, case.box
        if box is None:
            continue
        iou = intersection_over_union(ref, box)
        areas = ref.width * ref.height, box.width * box.height
        intersection = iou * sum(areas) / (1 + iou)
        ref_exact = (
            normalize_for_evaluation(case.reference_read.raw_text if case.reference_read else None)
            == case.truth
        )
        pred_exact = (
            normalize_for_evaluation(case.primary.raw_text if case.primary else None) == case.truth
        )
        left, right = box.x1 - ref.x1, ref.x2 - box.x2
        top, bottom = box.y1 - ref.y1, ref.y2 - box.y2
        rows.append(
            {
                "filename": case.filename,
                "cohort": f"reference_{int(ref_exact)}_prediction_{int(pred_exact)}",
                "iou": iou,
                "reference_area_outside_detector": 1 - intersection / areas[0],
                "detector_area_outside_reference": 1 - intersection / areas[1],
                "horizontal_center_offset_px": (left - right) / 2,
                "vertical_center_offset_px": (top - bottom) / 2,
                "left_inset_px": left,
                "right_inset_px": right,
                "top_inset_px": top,
                "bottom_inset_px": bottom,
                "reference_aspect_ratio": ref.width / ref.height,
                "detector_aspect_ratio": box.width / box.height,
            }
        )
    with (output / "crop_geometry.csv").open("x", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = {}
    for cohort in sorted({row["cohort"] for row in rows}):
        group = [row for row in rows if row["cohort"] == cohort]
        summaries[str(cohort)] = {
            "count": len(group),
            "median_iou": median(row["iou"] for row in group),
            "median_reference_area_outside_detector": median(
                row["reference_area_outside_detector"] for row in group
            ),
            "median_detector_area_outside_reference": median(
                row["detector_area_outside_reference"] for row in group
            ),
            "median_reference_aspect_ratio": median(row["reference_aspect_ratio"] for row in group),
            "median_detector_aspect_ratio": median(row["detector_aspect_ratio"] for row in group),
            "left_or_right_inset_at_least_2px": sum(
                max(row["left_inset_px"], row["right_inset_px"]) >= 2 for row in group
            ),
            "top_or_bottom_inset_at_least_2px": sum(
                max(row["top_inset_px"], row["bottom_inset_px"]) >= 2 for row in group
            ),
            "median_absolute_horizontal_center_offset_px": median(
                abs(row["horizontal_center_offset_px"]) for row in group
            ),
            "median_absolute_vertical_center_offset_px": median(
                abs(row["vertical_center_offset_px"]) for row in group
            ),
        }
    return summaries


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as target:
        json.dump(value, target, indent=2, allow_nan=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-41", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("Dataset"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-strategy", choices=VARIANTS)
    args = parser.parse_args()
    settings = Settings()
    if (
        settings.ocr_provider != "paddleocr"
        or settings.ocr_device != "cpu"
        or settings.plate_crop_padding != 0.05
    ):
        raise ValueError("The experiment requires PaddleOCR on CPU with 5% baseline padding")
    policy = RecognitionDecisionPolicy(
        RegistrationPolicy(
            settings.enabled_registration_prefixes, settings.registration_allow_bharat
        ),
        settings.registration_minimum_confidence,
    )
    cases, pilot = load_cases(args.phase_41, args.baseline, args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.full_strategy is None:
        write_json(args.output / "geometry_summary.json", crop_geometry(cases, args.output))
    started = perf_counter()
    reader = build_recognizer(settings)
    initialization_ms = (perf_counter() - started) * 1000
    strategies = (args.full_strategy,) if args.full_strategy is not None else tuple(VARIANTS)
    summary = {}
    for name in strategies:
        started = perf_counter()
        service = RegistrationRecognitionService(
            reader, policy, settings.plate_crop_padding, VARIANTS[name]
        )
        selected = (
            cases
            if args.full_strategy is not None
            else [case for case in cases if case.filename in pilot]
        )
        rows = [evaluate_case(case, args.dataset, policy, service) for case in selected]
        other = [row for row in rows if row["filename"] not in pilot]
        summary[name] = {
            "padding": asdict(VARIANTS[name]),
            "evaluation_wall_seconds": perf_counter() - started,
            "results": {stage: score(rows, stage) for stage in "ABCDEFG"},
            "outside_pilot": {stage: score(other, stage) for stage in "ABCDEFG"} if other else None,
        }
        write_json(args.output / f"{name}_cases.json", rows)
        print(f"{name}: scored {len(rows)} images", flush=True)
    write_json(
        args.output / "results.json", {"initialization_ms": initialization_ms, "variants": summary}
    )


if __name__ == "__main__":
    main()
