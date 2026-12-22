"""Test a wider crop on the matched pilot boxes without changing detector defaults."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from anpr.application.plate_extraction import extract_plate
from anpr.core.config import Settings
from anpr.domain.models import BoundingBox
from anpr.infrastructure.recognition.factory import build_recognizer
from scripts.benchmark_ocr import read_crop
from scripts.ocr_error_analysis import score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("Dataset"))
    args = parser.parse_args()
    root = args.directory
    settings = Settings()
    cases = {
        row["filename"]: row
        for row in json.loads((root / "cases.json").read_text(encoding="utf-8"))
    }
    control = json.loads((root / "paddleocr_pilot.json").read_text(encoding="utf-8"))
    original = {row["filename"]: row["pred"] for row in control["records"] if row["pred"]}
    if settings.ocr_provider != "paddleocr":
        raise ValueError("The comparison requires the same PaddleOCR provider as the pilot")
    records = {}
    with (args.baseline / "evaluation_results.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["filename"] in original:
                records[row["filename"]] = row["predicted"]
    reader = build_recognizer(settings)
    variant = []
    durations = []
    for name, case in records.items():
        box = BoundingBox(*case["plates"][case["matched_index"]]["bounding_box"])
        crop = extract_plate(read_crop(args.dataset / "images" / name), box, padding=0.15)
        started = perf_counter()
        result = reader.recognize(crop)
        durations.append((perf_counter() - started) * 1000)
        variant.append({"filename": name, "result": asdict(result) if result else None})
    rows = {
        "padded_05": score(
            [(cases[name]["reference"], item["result"]) for name, item in original.items()], 0.0
        ),
        "padded_15": score(
            [(cases[row["filename"]]["reference"], row["result"]) for row in variant], 0.0
        ),
        "padded_15_mean_ocr_ms": mean(durations),
        "padded_15_rows": variant,
    }
    with (root / "padding_trial.json").open("x", encoding="utf-8") as target:
        json.dump(rows, target, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
