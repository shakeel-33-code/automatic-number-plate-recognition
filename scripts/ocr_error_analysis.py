"""Score OCR providers, calibrate acceptance, and align character errors."""

import argparse
import csv
import json
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.recognition_metrics import edit_distance, normalize_for_evaluation

CALIBRATION = (0.0, 0.25, 0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)
AMBIGUOUS_PAIRS = (("O", "0"), ("I", "1"), ("B", "8"), ("S", "5"), ("Z", "2"), ("G", "6"))


def align(reference: str, predicted: str) -> list[tuple[str, str]]:
    """Return a minimum-cost alignment with stable match, substitution, deletion tie order."""
    table = [list(range(len(predicted) + 1))]
    for row, left in enumerate(reference, 1):
        line = [row]
        for column, right in enumerate(predicted, 1):
            line.append(
                min(
                    table[row - 1][column - 1] + (left != right),
                    line[-1] + 1,
                    table[row - 1][column] + 1,
                )
            )
        table.append(line)
    row, column = len(reference), len(predicted)
    output = []
    while row or column:
        if (
            row
            and column
            and table[row][column]
            == table[row - 1][column - 1] + (reference[row - 1] != predicted[column - 1])
        ):
            output.append((reference[row - 1], predicted[column - 1]))
            row -= 1
            column -= 1
        elif row and table[row][column] == table[row - 1][column] + 1:
            output.append((reference[row - 1], ""))
            row -= 1
        else:
            output.append(("", predicted[column - 1]))
            column -= 1
    return list(reversed(output))


def score(
    pairs: list[tuple[str, dict[str, Any] | None]], threshold: float
) -> dict[str, int | float | None]:
    accepted = correct = errors = characters = 0
    for reference, result in pairs:
        truth = normalize_for_evaluation(reference)
        selected = result is not None and result["confidence"] >= threshold
        text = (
            normalize_for_evaluation(result["raw_text"]) if selected and result is not None else ""
        )
        accepted += bool(text)
        correct += text == truth
        errors += edit_distance(truth, text)
        characters += len(truth)
    return {
        "total": len(pairs),
        "accepted": accepted,
        "correct": correct,
        "incorrect": accepted - correct,
        "rejected": len(pairs) - accepted,
        "accepted_precision": correct / accepted if accepted else None,
        "exact_recall": correct / len(pairs) if pairs else None,
        "coverage": accepted / len(pairs) if pairs else None,
        "edits": errors,
        "reference_characters": characters,
        "cer": errors / characters if characters else None,
    }


def group_values(quality: dict[str, Any]) -> dict[str, str]:
    def bucket(value: float, edges: tuple[int, ...], labels: tuple[str, ...]) -> str:
        return labels[sum(value >= edge for edge in edges)]

    return {
        "height_px": bucket(
            quality["height"], (16, 25, 41, 61), ("<16", "16-24", "25-40", "41-60", ">60")
        ),
        "width_px": bucket(quality["width"], (56, 80, 112), ("<56", "56-79", "80-111", ">=112")),
        "brightness": bucket(quality["brightness"], (95, 155), ("<95", "95-154", ">=155")),
        "contrast": bucket(quality["contrast"], (40, 60), ("<40", "40-59", ">=60")),
        "laplacian_variance": bucket(
            quality["laplacian_variance"], (4500, 10000), ("<4500", "4500-9999", ">=10000")
        ),
        "aspect_ratio_layout_proxy": quality["layout_proxy"],
    }


def errors_for(
    pairs: list[tuple[str, dict[str, Any] | None]],
) -> tuple[Counter[tuple[str, str]], dict[str, int]]:
    matrix: Counter[tuple[str, str]] = Counter()
    totals: Counter[str] = Counter()
    for reference, result in pairs:
        truth = normalize_for_evaluation(reference)
        raw = result["raw_text"] if result else ""
        text = normalize_for_evaluation(raw)
        totals["unreadable_or_missing"] += not text
        totals["nonempty_shorter"] += bool(text) and len(text) < len(truth)
        totals["nonempty_longer"] += len(text) > len(truth)
        operations = align(truth, text)
        if sum(left != right for left, right in operations) != edit_distance(truth, text):
            raise ValueError("Character alignment failed the distance cross-check")
        matrix.update(operations)
        tokens = tuple(filter(None, map(normalize_for_evaluation, raw.split())))
        if text != truth and 2 <= len(tokens) <= 5:
            totals["exact_if_segments_reordered"] += any(
                "".join(p) == truth for p in permutations(tokens)
            )
    totals["substitutions"] = sum(n for (a, b), n in matrix.items() if a and b and a != b)
    totals["deletions"] = sum(n for (a, b), n in matrix.items() if a and not b)
    totals["insertions"] = sum(n for (a, b), n in matrix.items() if not a and b)
    for a, b in AMBIGUOUS_PAIRS:
        totals[f"{a}_to_{b}"] = matrix[(a, b)]
        totals[f"{b}_to_{a}"] = matrix[(b, a)]
    return matrix, dict(totals)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    pilot = set(json.loads((directory / "pilot.json").read_text(encoding="utf-8")))
    providers = {}
    for path in sorted(directory.glob("*_pilot.json")) + sorted(directory.glob("*_full.json")):
        providers[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    for name, key in (("phase4_accepted", "selected"), ("phase4_first_pass", "original")):
        records = []
        for case in cases:
            record = {"filename": case["filename"], "gt": None, "pred": None}
            for lane in ("gt", "pred"):
                baseline = case[f"{lane}_baseline"]
                if baseline is not None:
                    ocr_ms = (
                        baseline["ocr_ms"] if key == "selected" else baseline["original_ocr_ms"]
                    )
                    record[lane] = {"result": baseline[key], "ocr_ms": ocr_ms}
            records.append(record)
        providers[name] = {"provider": name, "device": "cpu", "records": records}

    metrics = []
    calibrations = []
    cohorts = []
    confusions = []
    error_summary = []
    for title, run in providers.items():
        by_name = {row["filename"]: row for row in run["records"]}
        eligible = [case for case in cases if case["filename"] in by_name]
        if len(eligible) != len(by_name):
            raise ValueError("A benchmark output contains an unknown filename")
        for scope in ("pilot", "full"):
            subset = (
                [case for case in eligible if case["filename"] in pilot]
                if scope == "pilot"
                else eligible
            )
            if scope == "full" and len(subset) != len(cases):
                continue
            for lane in ("gt", "pred", "end_to_end"):
                field = "gt" if lane == "gt" else "pred"
                relevant = [
                    case for case in subset if lane != "pred" or case["pred_crop"] is not None
                ]
                attempts = [by_name[case["filename"]][field] for case in relevant]
                pairs = [
                    (case["reference"], attempt["result"] if attempt else None)
                    for case, attempt in zip(relevant, attempts, strict=True)
                ]
                times = [attempt["ocr_ms"] for attempt in attempts if attempt is not None]
                prefix = {"run": title, "scope": scope, "lane": lane}
                metrics.append(
                    {
                        **prefix,
                        **score(pairs, 0.0),
                        "mean_ms_per_crop": mean(times) if times else None,
                    }
                )
                if scope == "pilot" and title.endswith("_full"):
                    continue
                for threshold in CALIBRATION:
                    calibrations.append(
                        {**prefix, "threshold": threshold, **score(pairs, threshold)}
                    )
                if scope != "full":
                    continue
                matrix, errors = errors_for(pairs)
                error_summary.append({**prefix, **errors})
                for (truth, text), count in sorted(matrix.items()):
                    confusions.append(
                        {
                            **prefix,
                            "reference": truth or "<gap>",
                            "prediction": text or "<gap>",
                            "count": count,
                        }
                    )
                groups: dict[tuple[str, str], list[tuple[str, dict[str, Any] | None]]] = {}
                for case, pair in zip(relevant, pairs, strict=True):
                    quality = case["pred_quality"] if lane == "pred" else case["gt_quality"]
                    for feature, bucket in group_values(quality).items():
                        groups.setdefault((feature, bucket), []).append(pair)
                for (feature, bucket), group in sorted(groups.items()):
                    cohorts.append(
                        {**prefix, "feature": feature, "group": bucket, **score(group, 0.0)}
                    )

    for name, rows in (
        ("provider_metrics", metrics),
        ("confidence_calibration", calibrations),
        ("crop_quality_metrics", cohorts),
        ("character_confusion_matrix", confusions),
        ("character_errors", error_summary),
    ):
        # Counter-based error rows can omit zero-valued fields. Use a regular schema in the CSV.
        schema = list(dict.fromkeys(key for row in rows for key in row))
        save_csv(
            directory / f"{name}.csv", [{key: row.get(key, 0) for key in schema} for row in rows]
        )


if __name__ == "__main__":
    main()
