"""Score a Phase 2 PlateDetector against the local single-box photo subset."""

import csv
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from anpr.application.interfaces import PlateDetector
from anpr.domain.models import BoundingBox

ROOT = Path(__file__).resolve().parent


def iou(a: BoundingBox, b: BoundingBox) -> float:
    w = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    h = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return w * h / (a.width * a.height + b.width * b.height - w * h)


def evaluate(
    detector: PlateDetector,
    *,
    limit: int | None = None,
    dataset: Path = ROOT,
    one_based_inclusive: bool,
) -> dict[str, object]:
    """Count at most one match at IoU >= 0.50 per labelled image."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    total = predicted = matched = 0
    elapsed = 0.0
    misses = []
    extra = []
    with (dataset / "labels/plates.csv").open(encoding="utf8", newline="") as table:
        for row in csv.DictReader(table):
            if limit is not None and total >= limit:
                break
            name = row["filename"]
            if Path(name).name != name:
                raise ValueError("Invalid photo name")
            data = (dataset / "images" / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Unexpected content for {name}")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode {name}")
            offset = int(one_based_inclusive)
            truth = BoundingBox(
                int(row["xmin"]) - offset,
                int(row["ymin"]) - offset,
                int(row["xmax"]),
                int(row["ymax"]),
            )
            start = perf_counter()
            hits = detector.detect(image.astype(np.uint8, copy=False))
            elapsed += perf_counter() - start
            total += 1
            predicted += len(hits)
            found = any(iou(hit.bounding_box, truth) >= 0.5 for hit in hits)
            matched += int(found)
            if not found:
                misses.append(name)
            if len(hits) > int(found):
                extra.append(name)
    if not total:
        raise ValueError("No labels found")
    return dict(
        images=total,
        tp=matched,
        fp=predicted - matched,
        fn=total - matched,
        precision=matched / predicted if predicted else None,
        recall=matched / total,
        mean_detector_ms=elapsed * 1000 / total,
        detector_fps=total / elapsed if elapsed else None,
        missed_files=misses,
        extra_prediction_files=extra,
    )
