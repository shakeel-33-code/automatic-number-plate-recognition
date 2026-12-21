"""Device resolution tests using simulated CUDA availability."""

from types import SimpleNamespace

import pytest
import torch

from anpr.application.exceptions import ModelInitializationError
from anpr.infrastructure.device import resolve_device


def test_explicit_cpu_does_not_probe_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_probe() -> bool:
        pytest.fail("CPU selection should not query CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_probe)
    assert resolve_device("cpu") == torch.device("cpu")


def test_auto_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


@pytest.fixture
def simulated_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name=f"Test GPU {device.index}", total_memory=4 * 1024**3),
    )


@pytest.mark.parametrize(
    ("requested", "index"), [("auto", 0), ("cuda", 0), ("cuda:0", 0), ("cuda:1", 1)]
)
def test_cuda_selection(simulated_cuda: None, requested: str, index: int) -> None:
    assert resolve_device(requested) == torch.device("cuda", index)


@pytest.mark.parametrize("requested", ["cuda", "cuda:0", "cuda:1"])
def test_explicit_cuda_unavailable(monkeypatch: pytest.MonkeyPatch, requested: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ModelInitializationError, match="unavailable"):
        resolve_device(requested)


def test_unavailable_gpu_index(simulated_cuda: None) -> None:
    with pytest.raises(ModelInitializationError, match="index 2 is unavailable"):
        resolve_device("cuda:2")


@pytest.mark.parametrize("requested", ["gpu", "cuda:-1", "cuda:a", "cpu:0", "cuda:"])
def test_invalid_device_syntax(requested: str) -> None:
    with pytest.raises(ModelInitializationError, match="Unsupported"):
        resolve_device(requested)


def test_zero_visible_devices_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert resolve_device("auto") == torch.device("cpu")


def test_cuda_probe_failure_preserves_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    failure = RuntimeError("Driver initialization failed")

    def fail_probe() -> bool:
        raise failure

    monkeypatch.setattr(torch.cuda, "is_available", fail_probe)
    with pytest.raises(ModelInitializationError) as error:
        resolve_device("auto")
    assert error.value.__cause__ is failure


def test_cuda_properties_failure_preserves_cause(
    simulated_cuda: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    failure = RuntimeError("Device disappeared")

    def fail_properties(device: torch.device) -> None:
        raise failure

    monkeypatch.setattr(torch.cuda, "get_device_properties", fail_properties)
    with pytest.raises(ModelInitializationError) as error:
        resolve_device("cuda:0")
    assert error.value.__cause__ is failure
