"""End-to-end reporting from recorded outcomes using the real OpenPyXL exporter."""

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from anpr.application.consensus import ConsensusPolicy, TrackObservation
from anpr.application.registration_decision import RecognitionDecisionPolicy
from anpr.application.registration_recognition import RegistrationOutcome, TimedRegistrationAttempt
from anpr.application.video_processing import FinalizedTrack
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult
from scripts.export_artifacts import ArtifactReport
from scripts.verify_export import export_verified


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, default=str), encoding="utf-8")


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(value, default=str) for value in values), encoding="utf-8")


def test_mixed_recorded_artifacts_reconcile_and_preserve_unaccepted_outcomes(
    tmp_path: Path,
) -> None:
    image_dir = tmp_path / "images"
    video_run = tmp_path / "video_run"
    video_dir = video_run / "video_sample_1"
    image_dir.mkdir()
    video_dir.mkdir(parents=True)
    now = datetime(2026, 12, 22, 12, 0, tzinfo=UTC).isoformat()
    detector = Detection(BoundingBox(1, 2, 10, 8), 0.8)
    policy = RecognitionDecisionPolicy()
    attempt = policy.assess(OCRResult("MH12 AB 1234", 0.98))
    decision = policy.decide(attempt)
    rejected = policy.decide(policy.assess(OCRResult("?", 0.4)))
    unreadable = policy.decide(None)
    outcomes = [decision, rejected, unreadable]
    plates = []
    for item in outcomes:
        outcome = RegistrationOutcome(item, TimedRegistrationAttempt(item.primary, 0.1, 10), None)
        plates.append(
            {
                "detection": asdict(detector),
                "recognition": asdict(outcome),
                "accepted_event": None,
                "processed_at_utc": now,
            }
        )
    _write_jsonl(
        image_dir / "decisions.jsonl",
        [{"source_filename": "image.jpg", "detection_ms": 6, "plates": plates}],
    )
    config = {
        "detection_model": "model.pt",
        "detection_confidence": 0.25,
        "input_resolution": 640,
        "detector_device": "cpu",
        "ocr_provider": "paddleocr",
    }
    _write_json(
        image_dir / "summary.json",
        {
            **config,
            "images": 1,
            "elapsed_seconds": 0.05,
            "statuses": {"review_required": 1, "rejected": 1, "unreadable": 1},
            "started_at_utc": now,
            "completed_at_utc": now,
        },
    )
    _write_json(video_run / "summary.json", config)
    first, last = FrameMetadata("clip.mp4", 1, 0), FrameMetadata("clip.mp4", 2, 0.1)
    history = (
        TrackObservation(1, first, detector, decision),
        TrackObservation(1, last, detector, decision),
    )
    track = FinalizedTrack(
        "clip", 1, first, last, 2, history, ConsensusPolicy().select(history), None
    )
    _write_jsonl(
        video_dir / "tracks.jsonl",
        [{**asdict(track), "accepted_event": None, "processed_at_utc": now}],
    )
    _write_json(
        video_dir / "summary.json",
        {
            "source": "clip.mp4",
            "tracks": 1,
            "duplicate_tracks_suppressed": 0,
            "observations_consolidated": 1,
            "final_statuses": {"review_required": 1},
            "consolidated_records": 1,
            "accepted_events": 0,
            "detections": 2,
            "detection_calls": 2,
            "ocr_calls": 2,
            "elapsed_seconds": 0.2,
            "decode": {"decoded_frames": 2, "sampled_frames": 2},
            "mean_detection_ms": 5,
            "mean_ocr_ms": 10,
            "processing_fps": 10,
            "sampling_interval": 1,
            "started_at_utc": now,
            "completed_at_utc": now,
        },
    )
    proof = export_verified(tmp_path / "mixed.xlsx", [image_dir], [video_dir])
    assert proof["recognition_rows"] == proof["manual_review_rows"] == 4
    assert proof["metrics"]["Total detections"] == 5
    assert proof["metrics"]["Duplicate observations suppressed"] == 1
    assert proof["metrics"]["Review-required outcomes"] == 2
    assert proof["metrics"]["Rejected outcomes"] == proof["metrics"]["Unreadable outcomes"] == 1
    assert proof["metrics"]["Accepted events"] == 0
    assert proof["metrics"]["Average OCR latency (ms)"] == 10
    report = ArtifactReport([image_dir], [video_dir])
    with pytest.raises(ValueError, match="successful consumption"):
        report.summary()
    assert len(list(report.records())) == 4
    with pytest.raises(ValueError, match="only be consumed once"):
        list(report.records())
    with pytest.raises(ValueError, match="distinct"):
        ArtifactReport([image_dir, image_dir], [])
