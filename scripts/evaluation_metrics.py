"""Typed, provider-independent metrics for local detector evaluation."""

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from anpr.domain.models import BoundingBox, Detection


@dataclass(frozen=True, slots=True)
class ImageLabel:
    filename: str
    width: int
    height: int
    coordinates: tuple[int, int, int, int]
    sha256: str

    def box(self, *, one_based_inclusive: bool = True) -> BoundingBox:
        x1, y1, x2, y2 = self.coordinates
        offset = int(one_based_inclusive)
        box = BoundingBox(x1 - offset, y1 - offset, x2, y2)
        if box.x2 > self.width or box.y2 > self.height:
            raise ValueError(f"Annotation exceeds image dimensions: {self.filename}")
        return box


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    filename: str
    detections: tuple[Detection, ...]
    detection_ms: float

    def at_threshold(self, threshold: float) -> tuple[Detection, ...]:
        # Ultralytics NMS admits scores strictly greater than its confidence threshold.
        return tuple(item for item in self.detections if item.confidence > threshold)


@dataclass(frozen=True, slots=True)
class MatchResult:
    tp: int
    fp: int
    fn: int
    matched_ious: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    images: int
    images_with_detections: int
    detections: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float
    f1: float
    mean_matched_iou: float | None
    image_coverage: float
    mean_detection_ms: float
    detector_fps: float | None


def load_labels(dataset: Path) -> dict[str, ImageLabel]:
    """Read single-box references without retaining registration text."""
    labels: dict[str, ImageLabel] = {}
    with (dataset / "labels" / "plates.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = row["filename"]
            if Path(name).name != name or name in labels:
                raise ValueError(f"Invalid or duplicate annotation filename: {name}")
            label = ImageLabel(
                filename=name,
                width=int(row["width"]),
                height=int(row["height"]),
                coordinates=(
                    int(row["xmin"]),
                    int(row["ymin"]),
                    int(row["xmax"]),
                    int(row["ymax"]),
                ),
                sha256=row["sha256"],
            )
            label.box()
            label.box(one_based_inclusive=False)
            labels[name] = label
    if not labels:
        raise ValueError("No annotations found")
    return labels


def intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    """Compute IoU using zero-based, half-open rectangle areas."""
    width = max(0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0, min(first.y2, second.y2) - max(first.y1, second.y1))
    overlap = width * height
    union = first.width * first.height + second.width * second.height - overlap
    return overlap / union


def match_detections(
    detections: Sequence[Detection], truths: Sequence[BoundingBox], iou_threshold: float = 0.50
) -> MatchResult:
    """Match confidence-ranked predictions to at most one unused ground-truth box."""
    remaining = list(truths)
    matches: list[float] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if not remaining:
            break
        overlaps = [intersection_over_union(detection.bounding_box, truth) for truth in remaining]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        if overlaps[best] >= iou_threshold:
            matches.append(overlaps[best])
            remaining.pop(best)
    return MatchResult(len(matches), len(detections) - len(matches), len(remaining), tuple(matches))


def evaluate_records(
    records: Sequence[PredictionRecord],
    labels: Mapping[str, ImageLabel],
    *,
    threshold: float,
    one_based_inclusive: bool = True,
) -> EvaluationMetrics:
    """Aggregate one-to-one matches and detector-only timing for a given sample."""
    if not records or len({record.filename for record in records}) != len(records):
        raise ValueError("Evaluation requires a non-empty collection of distinct images")
    tp = fp = fn = covered = predicted = 0
    matched_ious: list[float] = []
    for record in records:
        detections = record.at_threshold(threshold)
        result = match_detections(
            detections, [labels[record.filename].box(one_based_inclusive=one_based_inclusive)]
        )
        tp += result.tp
        fp += result.fp
        fn += result.fn
        covered += bool(detections)
        predicted += len(detections)
        matched_ious.extend(result.matched_ious)
    total = len(records)
    elapsed_ms = sum(record.detection_ms for record in records)
    return EvaluationMetrics(
        images=total,
        images_with_detections=covered,
        detections=predicted,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / predicted if predicted else None,
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
        mean_matched_iou=sum(matched_ious) / len(matched_ious) if matched_ious else None,
        image_coverage=covered / total,
        mean_detection_ms=elapsed_ms / total,
        detector_fps=1000 * total / elapsed_ms if elapsed_ms else None,
    )


def load_prediction_records(path: Path) -> list[PredictionRecord]:
    """Load the detection-verification cache into existing domain records."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        PredictionRecord(
            row["source_filename"],
            tuple(
                Detection(BoundingBox(*item["bounding_box"]), item["confidence"])
                for item in row["detections"]
            ),
            float(row["detection_ms"]),
        )
        for row in rows
    ]


def encode_detections(detections: Sequence[Detection]) -> list[dict[str, object]]:
    return [
        {
            "bounding_box": [
                item.bounding_box.x1,
                item.bounding_box.y1,
                item.bounding_box.x2,
                item.bounding_box.y2,
            ],
            "confidence": item.confidence,
        }
        for item in detections
    ]


def encode_records(records: Sequence[PredictionRecord]) -> list[dict[str, object]]:
    return [
        {
            "source_filename": record.filename,
            "detection_ms": record.detection_ms,
            "detections": encode_detections(record.detections),
        }
        for record in records
    ]


def simulate_empty_detection_retry(
    primary: Sequence[PredictionRecord],
    retry: Sequence[PredictionRecord],
    *,
    primary_threshold: float,
    retry_threshold: float,
) -> list[PredictionRecord]:
    """Combine cached predictions, charging the retry time only for empty primary results."""
    retry_by_name = {record.filename: record for record in retry}
    combined = []
    for record in primary:
        accepted = record.at_threshold(primary_threshold)
        if accepted:
            combined.append(PredictionRecord(record.filename, accepted, record.detection_ms))
        else:
            fallback = retry_by_name[record.filename]
            combined.append(
                PredictionRecord(
                    record.filename,
                    fallback.at_threshold(retry_threshold),
                    record.detection_ms + fallback.detection_ms,
                )
            )
    return combined
