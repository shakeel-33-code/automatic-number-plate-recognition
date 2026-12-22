"""Score privately labelled synthetic verification clips outside the inference pipeline."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from anpr.domain.geometry import intersection_over_union
from anpr.domain.models import BoundingBox
from scripts.recognition_metrics import normalize_for_evaluation


def _box(data: dict[str, int]) -> BoundingBox:
    return BoundingBox(data["x1"], data["y1"], data["x2"], data["y2"])


def score_clip(directory: Path, fixture: dict[str, Any]) -> dict[str, Any]:
    """Match sampled detections to fixture boxes and score each track against its visible labels."""
    metrics: Counter[str] = Counter()
    track_labels: dict[int, Counter[str]] = defaultdict(Counter)
    with (directory / "frames.jsonl").open(encoding="utf-8") as observations:
        for line in observations:
            row = json.loads(line)
            number = row["frame_number"]
            interval = next(
                item
                for item in fixture["intervals"]
                if item["first_frame"] <= number <= item["last_frame"]
            )
            truths = interval["plates"]
            metrics["sampled_frames"] += 1
            metrics["reference_plates"] += len(truths)
            metrics["empty_frames"] += not truths
            remaining = set(range(len(truths)))
            for plate in sorted(row["plates"], key=lambda item: -item["detection_confidence"]):
                overlaps = {
                    index: intersection_over_union(
                        _box(plate["box"]), BoundingBox(*truths[index]["box"])
                    )
                    for index in remaining
                }
                match = (
                    max(overlaps, key=lambda index: (overlaps[index], -index)) if overlaps else None
                )
                if match is None or overlaps[match] < 0.5:
                    metrics["false_positives"] += 1
                    continue
                remaining.remove(match)
                metrics["matched_detections"] += 1
                truth = normalize_for_evaluation(truths[match]["reference"])
                track_labels[plate["track_id"]][truth] += 1
                selected = plate["observation"]["registration"]["selected"]
                metrics["exact_frame_reads"] += (
                    selected is not None and selected["normalized_text"] == truth
                )
            metrics["missed_plates"] += len(remaining)

    rows = []
    with (directory / "tracks.jsonl").open(encoding="utf-8") as records:
        for line in records:
            track = json.loads(line)
            labels = track_labels[track["track_id"]]
            if len(labels) == 1:
                truth = next(iter(labels))
                metrics["single_identity_tracks"] += 1
                for strategy, candidate in track["strategy_candidates"].items():
                    metrics[f"{strategy}_exact_tracks"] += candidate == truth
            elif len(labels) > 1:
                metrics["mixed_identity_tracks"] += 1
            else:
                metrics["unmatched_tracks"] += 1
            rows.append(
                {
                    "track_id": track["track_id"],
                    "first_frame": track["first_seen"]["frame_number"],
                    "last_frame": track["last_seen"]["frame_number"],
                    "matched_labels": len(labels),
                    "label_support_counts": sorted(labels.values(), reverse=True),
                    "strategies_exact_for_single_identity": {
                        strategy: candidate == next(iter(labels))
                        for strategy, candidate in track["strategy_candidates"].items()
                    }
                    if len(labels) == 1
                    else None,
                    "candidate_count": len(track["consensus"]["candidates"]),
                    "status": track["consensus"]["status"],
                    "duplicate_of": track["duplicate_of"],
                }
            )
    names = (
        "sampled_frames",
        "reference_plates",
        "empty_frames",
        "matched_detections",
        "false_positives",
        "missed_plates",
        "exact_frame_reads",
        "single_identity_tracks",
        "mixed_identity_tracks",
        "unmatched_tracks",
        "majority_exact_tracks",
        "weighted_exact_tracks",
        "best_frame_exact_tracks",
    )
    return {"metrics": {name: metrics[name] for name in names}, "tracks": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixtures = json.loads(args.manifest.read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    results = {}
    for row in summary["runs"]:
        name = row["source"]
        if name not in fixtures:
            continue
        directory = f"{Path(name).stem}_sample_{row['sampling_interval']}"
        results[directory] = score_clip(args.run / directory, fixtures[name])
    if not results:
        raise ValueError("No verification runs match the synthetic fixture manifest")
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(results, target, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
