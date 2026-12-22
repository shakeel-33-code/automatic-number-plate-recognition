"""Tests for application configuration and validation."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from anpr.core.config import Settings


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("ANPR_"):
            monkeypatch.delenv(name, raising=False)


def test_default_configuration() -> None:
    settings = Settings(_env_file=None)

    assert settings.model_path == Path("models/anpr_model.pt")
    assert settings.inference_device == "auto"
    assert settings.input_image_size == 640
    assert settings.image_detection_retry_size == 192
    assert settings.image_detection_retry_confidence == 0.50
    assert settings.detection_confidence == 0.25
    assert settings.detection_iou_threshold == 0.45
    assert settings.ocr_provider == "paddleocr"
    assert settings.ocr_device == "cpu"
    assert settings.registration_minimum_confidence == 0.95
    assert not settings.registration_automatic_acceptance
    assert settings.registration_refinement_enabled
    assert settings.frame_sampling_interval == 1
    assert settings.tracking_iou_threshold == 0.30
    assert settings.track_observation_history == 24
    assert settings.track_consensus_minimum_support == 2
    assert settings.excel_output_path == Path("output/recognitions.xlsx")


def test_env_example_matches_defaults() -> None:
    example = Path(__file__).resolve().parents[2] / ".env.example"

    assert Settings(_env_file=example).model_dump() == Settings(_env_file=None).model_dump()


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ANPR_MODEL_PATH", str(tmp_path / "custom.pt"))
    monkeypatch.setenv("ANPR_INFERENCE_DEVICE", "cuda:0")
    monkeypatch.setenv("ANPR_DETECTION_CONFIDENCE", "0.75")
    monkeypatch.setenv("ANPR_FRAME_SAMPLING_INTERVAL", "3")
    monkeypatch.setenv("ANPR_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("ANPR_EXCEL_FILENAME", "results.xlsx")

    settings = Settings(_env_file=None)

    assert settings.model_path == tmp_path / "custom.pt"
    assert settings.inference_device == "cuda:0"
    assert settings.detection_confidence == 0.75
    assert settings.frame_sampling_interval == 3
    assert settings.excel_output_path == tmp_path / "results.xlsx"


def test_registration_prefix_overrides_are_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "PB" in Settings(_env_file=None).enabled_registration_prefixes
    monkeypatch.setenv("ANPR_REGISTRATION_STATE_PREFIXES", '["MH", "DL"]')
    assert Settings(_env_file=None).enabled_registration_prefixes == {"MH", "DL"}
    monkeypatch.setenv("ANPR_REGISTRATION_STATE_PREFIXES", "[]")
    assert Settings(_env_file=None).enabled_registration_prefixes == set()
    monkeypatch.setenv("ANPR_REGISTRATION_STATE_PREFIXES", '["mh"]')
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_video_consensus_history_is_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANPR_TRACK_OBSERVATION_HISTORY", "3")
    monkeypatch.setenv("ANPR_TRACK_CONSENSUS_MINIMUM_SUPPORT", "4")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("ANPR_TRACK_CONSENSUS_MINIMUM_SUPPORT", "2")
    monkeypatch.setenv("ANPR_TRACK_CONSENSUS_STRATEGY", "weighted")
    assert Settings(_env_file=None).track_consensus_strategy.value == "weighted"


def test_dotenv_and_environment_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("ANPR_OCR_DEVICE=cuda\nANPR_LOG_LEVEL=WARNING\n", encoding="utf-8")
    monkeypatch.setenv("ANPR_LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=env_file)

    assert settings.ocr_device == "cuda"
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("ANPR_INFERENCE_DEVICE", "gpu"),
        ("ANPR_OCR_DEVICE", "cuda:-1"),
        ("ANPR_DETECTION_CONFIDENCE", "1.1"),
        ("ANPR_DETECTION_IOU_THRESHOLD", "-0.1"),
        ("ANPR_OCR_CONFIDENCE", "nan"),
        ("ANPR_INPUT_IMAGE_SIZE", "641"),
        ("ANPR_IMAGE_DETECTION_RETRY_SIZE", "193"),
        ("ANPR_IMAGE_DETECTION_RETRY_CONFIDENCE", "1.1"),
        ("ANPR_INPUT_IMAGE_SIZE", "0"),
        ("ANPR_FRAME_SAMPLING_INTERVAL", "0"),
        ("ANPR_PLATE_CROP_PADDING", "1.5"),
        ("ANPR_DUPLICATE_SUPPRESSION_WINDOW_SECONDS", "-1"),
        ("ANPR_DUPLICATE_SUPPRESSION_WINDOW_SECONDS", "inf"),
        ("ANPR_MODEL_PATH", "weights.onnx"),
        ("ANPR_EXCEL_FILENAME", "../results.xlsx"),
        ("ANPR_EXCEL_FILENAME", "results.csv"),
        ("ANPR_EXCEL_FILENAME", "CON.xlsx"),
        ("ANPR_EXCEL_FILENAME", "results:stream.xlsx"),
        ("ANPR_LOG_LEVEL", "VERBOSE"),
    ],
)
def test_invalid_environment_values(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_directory_cannot_be_an_existing_file(tmp_path: Path) -> None:
    existing_file = tmp_path / "file.txt"
    existing_file.touch()

    with pytest.raises(ValidationError, match="directory path"):
        Settings(_env_file=None, output_dir=existing_file)


def test_checkpoint_cannot_be_a_directory(tmp_path: Path) -> None:
    directory = tmp_path / "model.pt"
    directory.mkdir()

    with pytest.raises(ValidationError, match="model path must refer to a file"):
        Settings(_env_file=None, model_path=directory)


def test_settings_do_not_create_runtime_paths(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        model_path=tmp_path / "model.pt",
        input_dir=tmp_path / "input",
        output_dir=tmp_path / "output",
    )

    assert not settings.model_path.exists()
    assert not settings.input_dir.exists()
    assert not settings.output_dir.exists()


def test_duplicate_suppression_can_be_disabled() -> None:
    settings = Settings(_env_file=None, duplicate_suppression_window_seconds=0.0)

    assert settings.duplicate_suppression_window_seconds == 0.0
