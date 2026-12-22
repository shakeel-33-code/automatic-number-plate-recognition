"""Benchmark the configured provider on identical saved, lossless plate crops."""

import argparse
import json
from dataclasses import asdict
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time
from typing import cast

import cv2
import numpy as np

from anpr.application.models import ImageArray, validate_plate_image
from anpr.core.config import Settings
from anpr.infrastructure.recognition.factory import build_recognizer


def read_crop(path: Path) -> ImageArray:
    with path.open("rb") as source:
        data = source.read(16 * 1024 * 1024 + 1)
    if not 0 < len(data) <= 16 * 1024 * 1024:
        raise ValueError("Saved crop has an invalid file size")
    image = cast(ImageArray, cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR))
    validate_plate_image(image)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    directory = args.directory
    cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    pilot = set(json.loads((directory / "pilot.json").read_text(encoding="utf-8")))
    cases = [row for row in cases if args.full or row["filename"] in pilot]
    if not cases:
        raise ValueError("The selected benchmark has no labelled crops")
    phase = "full" if args.full else "pilot"
    process = import_module("psutil").Process()
    rss_before = process.memory_info().rss
    started = perf_counter()
    adapter = build_recognizer(settings)
    initialization_ms = (perf_counter() - started) * 1000
    image = read_crop(Path(cases[0]["gt_crop"]))
    started = perf_counter()
    adapter.recognize(image)
    first_call_ms = (perf_counter() - started) * 1000
    peak_sampled_rss = process.memory_info().rss
    cpu_start = process_time()
    run_start = perf_counter()
    versions = {"numpy": np.__version__, "opencv": cv2.__version__}
    selected = (
        ("paddleocr", "paddlepaddle", "paddlex")
        if settings.ocr_provider == "paddleocr"
        else ("easyocr", "torch")
    )
    versions.update({package: version(package) for package in selected})

    results = []
    for index, row in enumerate(cases, start=1):
        record = {"filename": row["filename"], "gt": None, "pred": None}
        for kind in ("gt", "pred"):
            path = row[f"{kind}_crop"]
            if path is None:
                continue
            image = read_crop(Path(path))
            started = perf_counter()
            result = adapter.recognize(image)
            elapsed_ms = (perf_counter() - started) * 1000
            peak_sampled_rss = max(peak_sampled_rss, process.memory_info().rss)
            record[kind] = {"result": asdict(result) if result else None, "ocr_ms": elapsed_ms}
        results.append(record)
        if index % 100 == 0 or index == len(cases):
            print(f"{settings.ocr_provider} {phase}: {index}/{len(cases)} images", flush=True)

    measurement = {
        "provider": settings.ocr_provider,
        "device": adapter.device,
        "versions": versions,
        "initialization_ms": initialization_ms,
        "warmup_ms": first_call_ms,
        "wall_seconds": perf_counter() - run_start,
        "cpu_seconds": process_time() - cpu_start,
        "rss_before_mib": rss_before / 2**20,
        "peak_sampled_rss_mib": peak_sampled_rss / 2**20,
        "records": results,
    }
    path = directory / f"{settings.ocr_provider}_{phase}.json"
    with path.open("x", encoding="utf-8") as target:
        json.dump(measurement, target, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
