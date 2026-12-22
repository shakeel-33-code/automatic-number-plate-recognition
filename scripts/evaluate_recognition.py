"""Compare OCR enhancement strategies, then evaluate the selected policy on local labels."""

import argparse
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from anpr.application.interfaces import PlateRecognizer
from anpr.application.models import ImageArray
from anpr.application.plate_extraction import extract_plate
from anpr.application.recognition import (
    PlateRecognitionService,
    RecognitionOutcome,
    select_candidate,
)
from anpr.core.config import Settings
from anpr.core.logging import configure_logging
from anpr.domain.models import Detection, OCRResult
from anpr.infrastructure.preprocessing.opencv import OpenCVPlatePreprocessor
from anpr.infrastructure.recognition.factory import build_recognizer
from scripts.evaluation_media import read_labeled_image
from scripts.evaluation_metrics import ImageLabel, load_labels
from scripts.recognition_metrics import (
    evaluate_recognition,
    load_reference_texts,
    matched_prediction_index,
    normalize_for_evaluation,
    recognition_status,
)
from scripts.verify_recognition import (
    VerifiedPlate,
    build_detector,
    create_run_directory,
    encode_ocr,
    encode_outcome,
    recognize_detections,
    save_crop_artifacts,
    save_prediction_artifacts,
)

STRATEGIES = ("resized", "grayscale_resized", "clahe_resized")


@dataclass(frozen=True, slots=True, eq=False)
class Attempt:
    image: ImageArray
    result: OCRResult | None
    preprocessing_ms: float
    ocr_ms: float


@dataclass(frozen=True, slots=True, eq=False)
class PilotPlate:
    crop: ImageArray
    attempts: dict[str, Attempt]
    extraction_ms: float

    def outcome(self, strategy: str, threshold: float) -> RecognitionOutcome:
        original = self.attempts["original"]
        initial = select_candidate(original.result, None, threshold)
        if initial is not None or strategy == "original":
            return RecognitionOutcome(
                initial, original.result, None, None, original.ocr_ms, 0.0, 0.0
            )
        retry = self.attempts[strategy]
        return RecognitionOutcome(
            select_candidate(original.result, retry.result, threshold),
            original.result,
            retry.result,
            retry.image,
            original.ocr_ms,
            retry.preprocessing_ms,
            retry.ocr_ms,
        )


@dataclass(frozen=True, slots=True, eq=False)
class PilotCase:
    image: ImageArray
    ground_truth: PilotPlate
    detections: tuple[Detection, ...]
    predicted: tuple[PilotPlate, ...]
    matched_index: int | None
    detection_ms: float


def make_strategies(settings: Settings) -> dict[str, OpenCVPlatePreprocessor]:
    height = settings.ocr_preprocess_target_height
    width = settings.ocr_preprocess_max_width
    return {
        "resized": OpenCVPlatePreprocessor(target_height=height, max_width=width, grayscale=False),
        "grayscale_resized": OpenCVPlatePreprocessor(
            target_height=height, max_width=width, grayscale=True
        ),
        "clahe_resized": OpenCVPlatePreprocessor(
            target_height=height, max_width=width, grayscale=True, clahe=True
        ),
    }


def choose_pilot(labels: Mapping[str, ImageLabel], count: int = 30) -> list[str]:
    ordered = sorted(
        labels, key=lambda name: (labels[name].box().height, labels[name].box().width, name)
    )
    hard = [name for name in ("PB11.jpg", "ML31.jpg", "OD22.jpg") if name in labels]
    available = [name for name in ordered if name not in hard]
    sample_count = min(count - len(hard), len(available))
    sample = [
        available[round(index * (len(available) - 1) / max(sample_count - 1, 1))]
        for index in range(sample_count)
    ]
    return hard + sample


def measure_attempt(
    reader: PlateRecognizer, image: ImageArray, preprocessing_ms: float = 0.0
) -> Attempt:
    started = perf_counter()
    result = reader.recognize(image)
    return Attempt(image, result, preprocessing_ms, (perf_counter() - started) * 1000)


def measure_pilot_plate(
    image: ImageArray,
    box: ImageLabel | Detection,
    reader: PlateRecognizer,
    strategies: Mapping[str, OpenCVPlatePreprocessor],
    padding: float,
) -> PilotPlate:
    started = perf_counter()
    crop = extract_plate(
        image, box.box() if isinstance(box, ImageLabel) else box.bounding_box, padding
    )
    extraction_ms = (perf_counter() - started) * 1000
    attempts = {"original": measure_attempt(reader, crop)}
    for name, preprocessor in strategies.items():
        started = perf_counter()
        enhanced = preprocessor.preprocess(crop)
        preprocessing_ms = (perf_counter() - started) * 1000
        attempts[name] = measure_attempt(reader, enhanced, preprocessing_ms)
    return PilotPlate(crop, attempts, extraction_ms)


def pilot_predictions(
    cases: Mapping[str, PilotCase],
    strategy: str,
    threshold: float,
    *,
    predicted: bool,
    conditional: bool,
) -> dict[str, OCRResult | None]:
    results = {}
    for name, case in cases.items():
        if predicted and case.matched_index is None:
            continue
        plate = (
            case.predicted[case.matched_index]
            if predicted and case.matched_index is not None
            else case.ground_truth
        )
        results[name] = (
            plate.outcome(strategy, threshold).result
            if conditional
            else plate.attempts[strategy].result
        )
    return results


def compare_pilot(
    cases: Mapping[str, PilotCase], references: Mapping[str, str], threshold: float
) -> tuple[list[dict[str, object]], str]:
    rows = []
    best_strategy = STRATEGIES[0]
    best_matches = -1
    for strategy in ("original", *STRATEGIES):
        gt_raw = evaluate_recognition(
            references,
            pilot_predictions(cases, strategy, threshold, predicted=False, conditional=False),
        )
        end_raw = evaluate_recognition(
            references,
            pilot_predictions(cases, strategy, threshold, predicted=True, conditional=False),
        )
        gt_conditional = evaluate_recognition(
            references,
            pilot_predictions(cases, strategy, threshold, predicted=False, conditional=True),
        )
        end_conditional = evaluate_recognition(
            references,
            pilot_predictions(cases, strategy, threshold, predicted=True, conditional=True),
        )
        plates = [
            plate for case in cases.values() for plate in (case.ground_truth, *case.predicted)
        ]
        attempts = [plate.attempts[strategy] for plate in plates]
        combined_matches = gt_conditional.exact_matches + end_conditional.exact_matches
        rows.append(
            {
                "strategy": strategy,
                "ground_truth_raw": asdict(gt_raw),
                "end_to_end_raw": asdict(end_raw),
                "ground_truth_conditional": asdict(gt_conditional),
                "end_to_end_conditional": asdict(end_conditional),
                "mean_ocr_ms": sum(attempt.ocr_ms for attempt in attempts) / len(attempts),
                "mean_preprocessing_ms": sum(attempt.preprocessing_ms for attempt in attempts)
                / len(attempts),
                "combined_conditional_exact_matches": combined_matches,
            }
        )
        print(
            f"Pilot {strategy}: GT raw {gt_raw.exact_matches}/{len(references)}, "
            f"GT accepted {gt_conditional.exact_matches}, "
            f"E2E accepted {end_conditional.exact_matches}",
            flush=True,
        )
        # Choose a single global fallback from aggregate pilot results. Prefer simpler
        # strategies on ties; individual candidate selection never receives the truth.
        if strategy != "original" and combined_matches > best_matches:
            best_matches = combined_matches
            best_strategy = strategy
    return rows, best_strategy


def encode_attempts(plate: PilotPlate) -> dict[str, object]:
    return {
        name: {
            "result": encode_ocr(attempt.result),
            "ocr_ms": attempt.ocr_ms,
            "preprocessing_ms": attempt.preprocessing_ms,
        }
        for name, attempt in plate.attempts.items()
    }


def baseline_candidate(outcome: RecognitionOutcome, threshold: float) -> OCRResult | None:
    return select_candidate(outcome.original_result, None, threshold)


@dataclass(slots=True)
class RecognitionTiming:
    crops: int = 0
    retries: int = 0
    preprocessing_ms: float = 0.0
    ocr_ms: float = 0.0

    def add(self, outcome: RecognitionOutcome) -> None:
        self.crops += 1
        self.retries += outcome.retried
        self.preprocessing_ms += outcome.preprocessing_ms
        self.ocr_ms += outcome.ocr_ms

    def summary(self) -> dict[str, float | int]:
        ocr_calls = self.crops + self.retries
        return {
            "plate_crops": self.crops,
            "ocr_calls": ocr_calls,
            "retries": self.retries,
            "retry_frequency": self.retries / self.crops if self.crops else 0.0,
            "mean_ocr_inference_ms": self.ocr_ms / ocr_calls if ocr_calls else 0.0,
            "mean_preprocessing_ms_per_retry": self.preprocessing_ms / self.retries
            if self.retries
            else 0.0,
            "mean_recognition_ms_per_crop": (self.ocr_ms + self.preprocessing_ms) / self.crops
            if self.crops
            else 0.0,
        }


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as destination:
        json.dump(value, destination, indent=2, allow_nan=False)
        destination.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("Dataset"))
    parser.add_argument(
        "--pilot-only", action="store_true", help="Evaluate only the representative pilot"
    )
    parser.add_argument("--download-ocr-models", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    configure_logging(settings.log_level)
    labels = load_labels(args.dataset)
    references = load_reference_texts(args.dataset)
    if labels.keys() != references.keys():
        raise ValueError("Reference text and bounding-box manifests differ")
    output = create_run_directory(settings.output_dir, "evaluation")
    print(f"Recognition evaluation outputs: {output}", flush=True)
    started = perf_counter()
    detector = build_detector(settings)
    detector_initialization_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    reader = build_recognizer(settings, download_enabled=args.download_ocr_models)
    reader_initialization_ms = (perf_counter() - started) * 1000
    strategies = make_strategies(settings)
    pilot_names = choose_pilot(labels)
    cases: dict[str, PilotCase] = {}
    for index, name in enumerate(pilot_names, start=1):
        label = labels[name]
        image = read_labeled_image(args.dataset, label, verify_hash=True)
        started = perf_counter()
        detections = tuple(detector.detect(image))
        detection_ms = (perf_counter() - started) * 1000
        ground_truth = measure_pilot_plate(
            image, label, reader, strategies, settings.plate_crop_padding
        )
        predicted = tuple(
            measure_pilot_plate(image, detection, reader, strategies, settings.plate_crop_padding)
            for detection in detections
        )
        cases[name] = PilotCase(
            image,
            ground_truth,
            detections,
            predicted,
            matched_prediction_index(detections, label.box()),
            detection_ms,
        )
        if index % 5 == 0 or index == len(pilot_names):
            print(f"Pilot images processed: {index}/{len(pilot_names)}", flush=True)
    pilot_references = {name: references[name] for name in pilot_names}
    pilot_rows, selected = compare_pilot(cases, pilot_references, settings.ocr_confidence)
    write_json(
        output / "pilot_comparison.json",
        {"images": pilot_names, "selected_strategy": selected, "strategies": pilot_rows},
    )
    write_json(
        output / "pilot_attempts.json",
        {
            name: {
                "ground_truth": encode_attempts(case.ground_truth),
                "matched_index": case.matched_index,
                "predictions": [encode_attempts(plate) for plate in case.predicted],
            }
            for name, case in cases.items()
        },
    )
    print(f"Selected enhancement strategy: {selected}", flush=True)

    service = PlateRecognitionService(reader, strategies[selected], settings.ocr_confidence)
    evaluated_names = (
        pilot_names if args.pilot_only else pilot_names + sorted(set(labels) - set(pilot_names))
    )
    ground_truth_results: dict[str, OCRResult | None] = {}
    ground_truth_initial: dict[str, OCRResult | None] = {}
    ground_truth_raw: dict[str, OCRResult | None] = {}
    predicted_results: dict[str, OCRResult | None] = {}
    predicted_initial: dict[str, OCRResult | None] = {}
    predicted_raw: dict[str, OCRResult | None] = {}
    gt_timing = RecognitionTiming()
    detected_timing = RecognitionTiming()
    pipeline_times: list[float] = []
    detection_times: list[float] = []
    actual_wall_times: list[float] = []
    failure_counts: dict[str, dict[str, int]] = {"ground_truth": {}, "end_to_end": {}}
    total_detections = 0
    with (
        (output / "evaluation_results.jsonl").open("x", encoding="utf-8") as destination,
        (output / "failures.jsonl").open("x", encoding="utf-8") as failures,
    ):
        for index, name in enumerate(evaluated_names, start=1):
            label = labels[name]
            reference = references[name]
            if name in cases:
                case = cases[name]
                image = case.image
                gt_crop = case.ground_truth.crop
                gt_extraction_ms = case.ground_truth.extraction_ms
                gt_outcome = case.ground_truth.outcome(selected, settings.ocr_confidence)
                detections = case.detections
                plates = [
                    VerifiedPlate(
                        detection,
                        plate.crop,
                        plate.outcome(selected, settings.ocr_confidence),
                        plate.extraction_ms,
                    )
                    for detection, plate in zip(detections, case.predicted, strict=True)
                ]
                detection_ms = case.detection_ms
                matched = case.matched_index
            else:
                image = read_labeled_image(args.dataset, label, verify_hash=True)
                started = perf_counter()
                detections = tuple(detector.detect(image))
                detection_ms = (perf_counter() - started) * 1000
                plates = recognize_detections(
                    image, detections, service, settings.plate_crop_padding
                )
                actual_wall_times.append((perf_counter() - started) * 1000)
                matched = matched_prediction_index(detections, label.box())
                started = perf_counter()
                gt_crop = extract_plate(image, label.box(), settings.plate_crop_padding)
                gt_extraction_ms = (perf_counter() - started) * 1000
                gt_outcome = service.recognize_with_details(gt_crop)

            gt_timing.add(gt_outcome)
            ground_truth_results[name] = gt_outcome.result
            ground_truth_initial[name] = baseline_candidate(gt_outcome, settings.ocr_confidence)
            ground_truth_raw[name] = gt_outcome.original_result
            predicted_outcome = plates[matched].outcome if matched is not None else None
            if predicted_outcome is not None:
                predicted_results[name] = predicted_outcome.result
                predicted_initial[name] = baseline_candidate(
                    predicted_outcome, settings.ocr_confidence
                )
                predicted_raw[name] = predicted_outcome.original_result
            for plate in plates:
                detected_timing.add(plate.outcome)
            total_detections += len(detections)
            detection_times.append(detection_ms)
            pipeline_ms = detection_ms + sum(
                plate.extraction_ms + plate.outcome.ocr_ms + plate.outcome.preprocessing_ms
                for plate in plates
            )
            pipeline_times.append(pipeline_ms)
            gt_reason = recognition_status(gt_outcome, reference)
            predicted_reason = recognition_status(predicted_outcome, reference)
            for evaluation, reason in (
                ("ground_truth", gt_reason),
                ("end_to_end", predicted_reason),
            ):
                counts = failure_counts[evaluation]
                counts[reason] = counts.get(reason, 0) + 1

            gt_artifacts = save_crop_artifacts(
                output / "ground_truth" / "plate_crops", Path(name).stem, gt_crop, gt_outcome
            )
            detected_artifacts = save_prediction_artifacts(
                output / "predicted", Path(name).stem, image, plates, matched, reference
            )
            record = {
                "filename": name,
                "reference_text": reference,
                "normalized_reference": normalize_for_evaluation(reference),
                "ground_truth": {
                    "outcome": encode_outcome(gt_outcome),
                    "failure_reason": gt_reason,
                    "extraction_ms": gt_extraction_ms,
                    **gt_artifacts,
                },
                "predicted": {
                    "matched_index": matched,
                    "failure_reason": predicted_reason,
                    "detection_ms": detection_ms,
                    "pipeline_stage_ms": pipeline_ms,
                    "plates": detected_artifacts,
                },
            }
            destination.write(json.dumps(record, allow_nan=False) + "\n")
            if gt_reason != "exact" or predicted_reason != "exact":
                failures.write(
                    json.dumps(
                        {
                            "filename": name,
                            "reference_text": reference,
                            "ground_truth_reason": gt_reason,
                            "end_to_end_reason": predicted_reason,
                            "ground_truth_prediction": encode_ocr(gt_outcome.result),
                            "predicted_crop_prediction": encode_ocr(
                                predicted_outcome.result if predicted_outcome else None
                            ),
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
            if index % 25 == 0 or index == len(evaluated_names):
                print(f"Evaluation images: {index}/{len(evaluated_names)}", flush=True)

    evaluated_references = {name: references[name] for name in evaluated_names}
    gt_metrics = evaluate_recognition(evaluated_references, ground_truth_results)
    e2e_metrics = evaluate_recognition(evaluated_references, predicted_results)
    gt_original_metrics = evaluate_recognition(evaluated_references, ground_truth_initial)
    e2e_original_metrics = evaluate_recognition(evaluated_references, predicted_initial)
    remaining = {name: references[name] for name in evaluated_names if name not in cases}
    summary = {
        "selected_strategy": selected,
        "pilot_images": len(cases),
        "images_evaluated": len(evaluated_names),
        "detection_confidence": settings.detection_confidence,
        "input_size": settings.input_image_size,
        "nms_iou": settings.detection_iou_threshold,
        "crop_padding": settings.plate_crop_padding,
        "ocr_confidence": settings.ocr_confidence,
        "detector_device": detector.device,
        "ocr_device": reader.device,
        "detector_initialization_ms": detector_initialization_ms,
        "ocr_initialization_ms": reader_initialization_ms,
        "ground_truth": asdict(gt_metrics),
        "end_to_end": asdict(e2e_metrics),
        "ground_truth_original_accepted": asdict(gt_original_metrics),
        "end_to_end_original_accepted": asdict(e2e_original_metrics),
        "ground_truth_original_raw": asdict(
            evaluate_recognition(evaluated_references, ground_truth_raw)
        ),
        "end_to_end_original_raw": asdict(
            evaluate_recognition(evaluated_references, predicted_raw)
        ),
        "ground_truth_retry_exact_gain": gt_metrics.exact_matches
        - gt_original_metrics.exact_matches,
        "end_to_end_retry_exact_gain": e2e_metrics.exact_matches
        - e2e_original_metrics.exact_matches,
        "total_detector_predictions": total_detections,
        "unmatched_detector_predictions": total_detections - len(predicted_results),
        "ground_truth_timing": gt_timing.summary(),
        "predicted_crop_timing": detected_timing.summary(),
        "mean_detection_ms": sum(detection_times) / len(detection_times),
        "mean_pipeline_stage_ms": sum(pipeline_times) / len(pipeline_times),
        "mean_measured_pipeline_wall_ms_remaining_images": sum(actual_wall_times)
        / len(actual_wall_times)
        if actual_wall_times
        else None,
        "failure_counts": failure_counts,
        "nonpilot_ground_truth": asdict(
            evaluate_recognition(
                remaining, {name: ground_truth_results[name] for name in remaining}
            )
        )
        if remaining
        else None,
        "nonpilot_end_to_end": asdict(
            evaluate_recognition(
                remaining,
                {name: value for name, value in predicted_results.items() if name in remaining},
            )
        )
        if remaining
        else None,
    }
    write_json(output / "summary.json", summary)
    print(
        f"Completed {len(evaluated_names)} images. "
        f"Exact GT {gt_metrics.exact_matches}/{len(evaluated_names)}, "
        f"end-to-end {e2e_metrics.exact_matches}/{len(evaluated_names)}. Output: {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
