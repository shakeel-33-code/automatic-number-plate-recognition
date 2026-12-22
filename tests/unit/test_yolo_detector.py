"""Detector tests with lightweight YOLO result objects and CPU tensors."""

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from anpr.application.exceptions import DetectionError, InvalidInputError, ModelInitializationError
from anpr.application.interfaces import PlateDetector
from anpr.application.models import ImageArray
from anpr.domain.models import BoundingBox, Detection
from anpr.infrastructure.detection import yolo
from anpr.infrastructure.detection.yolo import YOLOPlateDetector


@dataclass
class StubBoxes:
    data: torch.Tensor


@dataclass
class StubResult:
    orig_shape: tuple[int, int]
    boxes: StubBoxes | None
    speed: dict[str, float]


class StubModel:
    def __init__(self) -> None:
        self.task = "detect"
        self.names = {0: "number_plate"}
        self.device: torch.device | None = None
        self.rows = torch.empty((0, 6), dtype=torch.float32)
        self.results: list[StubResult] | None = None
        self.predict_calls = 0
        self.last_source: ImageArray | None = None
        self.options: dict[str, object] = {}
        self.predict_failure: RuntimeError | None = None
        self.transfer_failure: RuntimeError | None = None

    def to(self, device: torch.device) -> None:
        if self.transfer_failure is not None:
            raise self.transfer_failure
        self.device = device

    def predict(self, *, source: ImageArray, **options: object) -> list[StubResult]:
        assert torch.is_inference_mode_enabled()
        self.predict_calls += 1
        self.last_source = source
        self.options = options
        if self.predict_failure is not None:
            raise self.predict_failure
        if self.results is not None:
            return self.results
        height, width = source.shape[:2]
        return [StubResult((height, width), StubBoxes(self.rows), {"inference": 1.25})]


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "anpr_model.pt"
    path.write_bytes(b"placeholder for the fake model loader")
    return path


@pytest.fixture
def stub_model(monkeypatch: pytest.MonkeyPatch) -> StubModel:
    model = StubModel()
    monkeypatch.setattr(yolo, "_load_model", lambda path: model)
    return model


@pytest.fixture
def image() -> ImageArray:
    return np.arange(10 * 12 * 3, dtype=np.uint8).reshape((10, 12, 3))


def make_detector(checkpoint: Path) -> YOLOPlateDetector:
    return YOLOPlateDetector(
        checkpoint, confidence_threshold=0.5, iou_threshold=0.45, image_size=640, device="cpu"
    )


@pytest.mark.parametrize("filename", ["missing.pt", "invalid.onnx"])
def test_missing_or_unsupported_checkpoint(tmp_path: Path, filename: str) -> None:
    path = tmp_path / filename
    if path.suffix != ".pt":
        path.touch()
    with pytest.raises(ModelInitializationError, match="checkpoint not found"):
        make_detector(path)


@pytest.mark.parametrize(
    "failure", [pickle.UnpicklingError("Invalid pickle"), RuntimeError("Bad model")]
)
def test_checkpoint_loading_failure(
    checkpoint: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    monkeypatch.setattr(yolo, "_load_model", Mock(side_effect=failure))
    with pytest.raises(ModelInitializationError) as error:
        make_detector(checkpoint)
    assert error.value.__cause__ is failure


def test_incompatible_task(checkpoint: Path, stub_model: StubModel) -> None:
    stub_model.task = "segment"
    with pytest.raises(ModelInitializationError, match="object detection"):
        make_detector(checkpoint)


@pytest.mark.parametrize(
    "names", [{0: "person"}, {0: "number_plate", 1: "car"}, {1: "number_plate"}]
)
def test_unexpected_class_mapping(
    checkpoint: Path, stub_model: StubModel, names: dict[int, str]
) -> None:
    stub_model.names = names
    with pytest.raises(ModelInitializationError, match="exactly one class"):
        make_detector(checkpoint)


def test_model_device_initialization_failure(checkpoint: Path, stub_model: StubModel) -> None:
    failure = RuntimeError("Device transfer failed")
    stub_model.transfer_failure = failure
    with pytest.raises(ModelInitializationError) as error:
        make_detector(checkpoint)
    assert error.value.__cause__ is failure


@pytest.mark.parametrize(
    ("confidence", "iou", "size"), [(float("nan"), 0.45, 640), (0.5, 1.5, 640), (0.5, 0.45, 641)]
)
def test_invalid_detector_configuration(
    checkpoint: Path, confidence: float, iou: float, size: int
) -> None:
    with pytest.raises(ModelInitializationError):
        YOLOPlateDetector(
            checkpoint,
            confidence_threshold=confidence,
            iou_threshold=iou,
            image_size=size,
            device="cpu",
        )


def test_model_is_loaded_once_and_reused(
    checkpoint: Path, stub_model: StubModel, image: ImageArray, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = Mock(return_value=stub_model)
    monkeypatch.setattr(yolo, "_load_model", loader)
    detector: PlateDetector = make_detector(checkpoint)
    assert detector.detect(image) == []
    assert detector.detect(image) == []
    loader.assert_called_once_with(checkpoint.resolve())
    assert stub_model.predict_calls == 2
    assert stub_model.device == torch.device("cpu")


def test_alternate_scale_uses_the_same_model_and_its_own_threshold(
    checkpoint: Path, stub_model: StubModel, image: ImageArray
) -> None:
    detector = make_detector(checkpoint)
    stub_model.rows = torch.tensor([[1.0, 2.0, 9.0, 7.0, 0.75, 0.0]])
    assert detector.detect_at_scale(image, image_size=192, confidence_threshold=0.8) == []
    assert stub_model.options["imgsz"] == 192
    assert stub_model.options["conf"] == 0.8
    assert detector.detect(image) == [Detection(BoundingBox(1, 2, 9, 7), 0.75)]
    assert stub_model.options.get("imgsz") == 640
    assert stub_model.options.get("conf") == 0.5
    assert stub_model.predict_calls == 2


def test_single_detection_and_inference_options(
    checkpoint: Path, stub_model: StubModel, image: ImageArray
) -> None:
    stub_model.rows = torch.tensor([[1.25, 2.5, 9.25, 7.25, 0.75, 0.0]])
    detector = make_detector(checkpoint)
    original = image.copy()

    assert detector.detect(image) == [Detection(BoundingBox(1, 2, 10, 8), 0.75)]
    assert detector.device == "cpu"
    assert stub_model.last_source is image
    assert np.array_equal(image, original)
    assert stub_model.options["conf"] == 0.5
    assert stub_model.options["iou"] == 0.45
    assert stub_model.options["imgsz"] == 640
    assert stub_model.options["classes"] == [0]
    assert stub_model.options["device"] == torch.device("cpu")
    assert stub_model.options["save"] is False


def test_multiple_detections_are_clipped_to_frame(
    checkpoint: Path, stub_model: StubModel, image: ImageArray
) -> None:
    stub_model.rows = torch.tensor(
        [[-3.5, -2.5, 7.2, 5.4, 0.75, 0.0], [8.2, 7.4, 30.1, 40.2, 1.0, 0.0]]
    )
    detections = make_detector(checkpoint).detect(image)

    assert detections == [
        Detection(BoundingBox(0, 0, 8, 6), 0.75),
        Detection(BoundingBox(8, 7, 12, 10), 1.0),
    ]
    assert all(type(item.confidence) is float for item in detections)
    assert all(type(item.bounding_box.x1) is int for item in detections)


def test_no_detections(checkpoint: Path, stub_model: StubModel, image: ImageArray) -> None:
    assert make_detector(checkpoint).detect(image) == []
    assert stub_model.predict_calls == 1


def test_unavailable_inference_timing_is_reported_as_null(
    checkpoint: Path, stub_model: StubModel, image: ImageArray, caplog: pytest.LogCaptureFixture
) -> None:
    stub_model.results = [
        StubResult((10, 12), StubBoxes(stub_model.rows), {"inference": float("nan")})
    ]
    with caplog.at_level(logging.DEBUG, logger=yolo.__name__):
        assert make_detector(checkpoint).detect(image) == []
    record = next(item for item in caplog.records if item.message == "Plate detection completed")
    assert record.__dict__["context"]["inference_ms"] is None
    assert record.__dict__["context"]["total_detection_ms"] >= 0.0


@pytest.mark.parametrize(
    "invalid_image",
    [
        None,
        np.zeros((0, 12, 3), dtype=np.uint8),
        np.zeros((10, 0, 3), dtype=np.uint8),
        np.zeros((10, 12), dtype=np.uint8),
        np.zeros((10, 12, 4), dtype=np.uint8),
        np.zeros((10, 12, 3), dtype=np.float32),
    ],
)
def test_invalid_image_never_reaches_model(
    checkpoint: Path, stub_model: StubModel, invalid_image: object
) -> None:
    with pytest.raises(InvalidInputError):
        make_detector(checkpoint).detect(cast(ImageArray, invalid_image))
    assert stub_model.predict_calls == 0


def test_invalid_predictions_are_rejected_and_reported(
    checkpoint: Path, stub_model: StubModel, image: ImageArray, caplog: pytest.LogCaptureFixture
) -> None:
    stub_model.rows = torch.tensor(
        [
            [float("nan"), 0, 8, 5, 0.9, 0],
            [0, 0, float("inf"), 5, 0.9, 0],
            [5.2, 0, 5.2, 5, 0.9, 0],
            [6, 0, 5, 5, 0.9, 0],
            [15, 0, 20, 5, 0.9, 0],
            [0, 0, 8, 5, float("nan"), 0],
            [0, 0, 8, 5, float("inf"), 0],
            [0, 0, 8, 5, -0.2, 0],
            [0, 0, 8, 5, 1.2, 0],
            [0, 0, 8, 5, 0.25, 0],
            [0, 0, 8, 5, 0.9, 1],
            [0, 0, 8, 5, 0.5, 0],
        ]
    )
    detector = make_detector(checkpoint)

    assert detector.detect(image) == [Detection(BoundingBox(0, 0, 8, 5), 0.5)]
    assert "Rejected invalid plate predictions" in caplog.text
    record = next(
        item for item in caplog.records if item.message == "Rejected invalid plate predictions"
    )
    assert record.__dict__["context"]["rejected_predictions"] == 11


@pytest.mark.parametrize(
    "results",
    [
        [],
        [StubResult((10, 12), None, {})],
        [StubResult((20, 12), StubBoxes(torch.empty((0, 6))), {})],
        [StubResult((10, 12), StubBoxes(torch.empty((0, 5))), {})],
        [StubResult((10, 12), StubBoxes(torch.empty((0, 6), dtype=torch.int32)), {})],
    ],
)
def test_malformed_provider_output_is_an_operational_error(
    checkpoint: Path, stub_model: StubModel, image: ImageArray, results: list[StubResult]
) -> None:
    stub_model.results = results
    with pytest.raises(DetectionError):
        make_detector(checkpoint).detect(image)


def test_inference_failure_preserves_original_cause(
    checkpoint: Path, stub_model: StubModel, image: ImageArray
) -> None:
    failure = RuntimeError("Inference failed")
    stub_model.predict_failure = failure
    with pytest.raises(DetectionError) as error:
        make_detector(checkpoint).detect(image)
    assert error.value.__cause__ is failure
