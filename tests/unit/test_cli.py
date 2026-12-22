"""CLI discovery, settings precedence and model-free commands."""

import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from anpr.cli import _settings, app
from anpr.core.config import Settings
from anpr.doctor import HealthCheck, inspect_system
from anpr.infrastructure.media.discovery import discover_inputs

runner = CliRunner()


def test_entry_points_and_invalid_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["--help"]).exit_code == 0
    assert "ANPR 0.1.0" in runner.invoke(app, ["--version"]).output
    assert "--frame-interval" in runner.invoke(app, ["process", "--help"]).output
    assert runner.invoke(app, ["process", "--image-size", "31"]).exit_code == 2
    assert runner.invoke(app, ["process", "--input", "missing.jpg"]).exit_code == 2


def test_discovery_errors_return_cli_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)

    def fail_discovery(*args: object, **kwargs: object) -> None:
        raise OSError("Unable to access configured path")

    monkeypatch.setattr("anpr.infrastructure.media.discovery.discover_inputs", fail_discovery)
    result = runner.invoke(app, ["process", "--input", "vehicle.jpg"])
    assert result.exit_code == 1
    assert "Unable to resolve input or output paths" in result.output


def test_settings_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANPR_DETECTION_CONFIDENCE", raising=False)
    assert _settings().detection_confidence == 0.25
    (tmp_path / ".env").write_text("ANPR_DETECTION_CONFIDENCE=0.40\n", encoding="utf-8")
    assert _settings().detection_confidence == 0.40
    monkeypatch.setenv("ANPR_DETECTION_CONFIDENCE", "0.60")
    result = runner.invoke(app, ["config", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["detection_confidence"] == 0.60
    assert _settings(detection_confidence=0.30).detection_confidence == 0.30


def test_discovery_deterministic_unique_and_excludes_output(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    output = tmp_path / "output"
    output.mkdir()
    files = [tmp_path / "z.mp4", tmp_path / "a.JPG", tmp_path / "nested" / "a.JPG"]
    for path in [*files, output / "generated.png", tmp_path / "notes.txt"]:
        path.touch()
    found = discover_inputs([tmp_path, files[0]], output, recursive=True)
    assert found.paths == tuple(sorted(files))
    assert not found.failures
    flat = discover_inputs([tmp_path], output, recursive=False)
    assert len(flat.paths) == 2
    invalid = discover_inputs(
        [output, tmp_path / "notes.txt", tmp_path / "absent"], output, recursive=True
    )
    assert not invalid.paths and len(invalid.failures) == 3


def test_recursive_discovery_rejects_linked_files_outside_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "inputs"
    source.mkdir()
    inside = source / "valid.png"
    inside.touch()
    outside = tmp_path / "private.png"
    outside.touch()
    entry = source / "linked.png"
    entry.touch()
    resolve = Path.resolve

    def resolve_link(path: Path, strict: bool = False) -> Path:
        return outside if path == entry else resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve_link)
    result = discover_inputs([source], tmp_path / "output", recursive=True)
    assert result.paths == (inside,)
    assert len(result.failures) == 1
    assert result.failures[0].error_type == "InvalidInputError"


def test_doctor_exit_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "anpr.doctor.inspect_system", lambda _: [HealthCheck("CUDA", "WARN", "CPU")]
    )
    assert runner.invoke(app, ["doctor"]).exit_code == 0
    monkeypatch.setattr(
        "anpr.doctor.inspect_system", lambda _: [HealthCheck("Model", "ERROR", "Missing")]
    )
    assert runner.invoke(app, ["doctor"]).exit_code == 1


def test_doctor_missing_checkpoint_and_cuda_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = Settings(
        _env_file=None,
        model_path=tmp_path / "missing.pt",
        inference_device="auto",
        ocr_provider="paddleocr",
        paddle_ocr_python=tmp_path / "missing.exe",
        output_dir=tmp_path / "reports",
    )
    checks = {check.name: check for check in inspect_system(settings)}
    assert checks["CUDA"].status == "WARN"
    assert checks["Detection checkpoint"].status == "ERROR"
    assert checks["PaddleOCR environment"].status == "ERROR"
    assert checks["Output permissions"].status == "OK"
    assert not list(settings.output_dir.iterdir())
    requested = settings.model_copy(update={"inference_device": "cuda:0"})
    assert (
        next(check for check in inspect_system(requested) if check.name == "CUDA").status == "ERROR"
    )
