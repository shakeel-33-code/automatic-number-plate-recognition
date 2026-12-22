"""Render local comparison sheets with raw and scored OCR readings."""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anpr.application.models import ImageArray
from scripts.benchmark_ocr import read_crop
from scripts.recognition_metrics import edit_distance, normalize_for_evaluation
from scripts.verify_detection import _write_png


def put(
    image: ImageArray, text: str, x: int, y: int, *, color: tuple[int, int, int] = (30, 30, 30)
) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 1, cv2.LINE_AA)


def paste(image: ImageArray, item: ImageArray, x: int, y: int, width: int, height: int) -> None:
    scale = min(width / item.shape[1], height / item.shape[0])
    resized = cv2.resize(
        item, (max(1, round(item.shape[1] * scale)), max(1, round(item.shape[0] * scale)))
    )
    h, w = resized.shape[:2]
    image[y : y + h, x : x + w] = resized


def show_read(
    image: ImageArray, name: str, result: dict[str, Any] | None, truth: str, x: int, y: int
) -> None:
    raw = result["raw_text"] if result else ""
    normalized = normalize_for_evaluation(raw)
    confidence = f"{result['confidence']:.3f}" if result else "--"
    status_color = (35, 112, 34) if normalized == truth else (44, 52, 145)
    display_raw = raw.encode("ascii", errors="backslashreplace").decode().replace("\n", " / ")
    distance = edit_distance(truth, normalized)
    put(image, f"{name} raw  {display_raw[:35] or '--'}", x, y)
    put(
        image,
        f"{normalized[:24] or '--'}   score {confidence}   edits {distance}",
        x,
        y + 21,
        color=status_color,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("Dataset"))
    parser.add_argument("--layout-review", action="store_true")
    args = parser.parse_args()
    root = args.directory
    cases = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    paddle = {
        row["filename"]: row
        for row in json.loads((root / "paddleocr_full.json").read_text(encoding="utf-8"))["records"]
    }
    classifications: dict[str, list[dict[str, Any]]] = {
        "recovered": [],
        "both_failed": [],
        "baseline_exact": [],
        "detection_miss": [],
    }
    ordered_cases = sorted(cases, key=lambda item: item["gt_quality"]["height"])
    for row in ordered_cases:
        name = row["filename"]
        truth = normalize_for_evaluation(row["reference"])
        baseline = row["pred_baseline"]
        result = paddle[name]["pred"]
        if baseline is None:
            group = "detection_miss"
        elif (
            baseline["selected"]
            and normalize_for_evaluation(baseline["selected"]["raw_text"]) == truth
        ):
            group = "baseline_exact"
        elif (
            result
            and result["result"]
            and normalize_for_evaluation(result["result"]["raw_text"]) == truth
        ):
            group = "recovered"
        else:
            group = "both_failed"
        classifications[group].append(row)
    if args.layout_review:
        classifications = {
            f"{layout}_layout": [
                row for row in ordered_cases if row["gt_quality"]["layout_proxy"] == layout
            ]
            for layout in ("wide", "compact")
        }

    sheets = root / "contact_sheets"
    sheets.mkdir(exist_ok=True)
    selection: dict[str, list[str]] = {}
    for category, candidates in classifications.items():
        count = min(6, len(candidates))
        if not count:
            continue
        rows = [
            candidates[round(index * (len(candidates) - 1) / max(1, count - 1))]
            for index in range(count)
        ]
        canvas = np.full((60 + 301 * count, 1240, 3), 248, dtype=np.uint8)
        put(canvas, category.replace("_", " ").upper(), 20, 26)
        put(canvas, "Original vehicle", 20, 49)
        put(canvas, "Reference crop", 286, 49)
        put(canvas, "Predicted crop", 752, 49)
        selection[category] = []
        for index, row in enumerate(rows):
            name = row["filename"]
            selection[category].append(name)
            top = 64 + index * 301
            original = read_crop(args.dataset / "images" / name)
            paste(canvas, original, 20, top + 24, 245, 263)
            put(canvas, f"{name} | GT height {row['gt_quality']['height']} px", 20, top + 16)
            cv2.line(canvas, (20, top + 298), (1220, top + 298), (185, 185, 185), 1)
            truth = normalize_for_evaluation(row["reference"])
            put(canvas, f"Reference  {row['reference']}", 286, top + 16)
            for lane, x, field in (("gt", 286, "gt_crop"), ("pred", 752, "pred_crop")):
                if row[field] is None:
                    put(canvas, "No detection matched the reference", x, top + 52)
                    continue
                paste(canvas, read_crop(Path(row[field])), x, top + 28, 445, 125)
                easy = row[f"{lane}_baseline"]
                show_read(canvas, "EasyOCR first pass", easy["original"], truth, x, top + 179)
                show_read(canvas, "EasyOCR accepted", easy["selected"], truth, x, top + 222)
                show_read(canvas, "PaddleOCR", paddle[name][lane]["result"], truth, x, top + 265)
        _write_png(sheets / f"{category}.png", canvas)
    manifest = "layout_selection.json" if args.layout_review else "selection.json"
    with (sheets / manifest).open("x", encoding="utf-8") as destination:
        json.dump(selection, destination, indent=2)


if __name__ == "__main__":
    main()
