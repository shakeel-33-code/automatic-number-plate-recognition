"""Resolve configured inference devices against the available PyTorch hardware."""

import logging
import platform
import re

import torch

from anpr.application.exceptions import ModelInitializationError

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> torch.device:
    """Resolve auto, CPU, or a specific CUDA device without allocating model tensors."""
    if requested not in {"auto", "cpu"} and not re.fullmatch(r"cuda(?::[0-9]+)?", requested):
        raise ModelInitializationError(f"Unsupported inference device: {requested}")

    try:
        cuda_available = requested != "cpu" and torch.cuda.is_available()
        device_count = torch.cuda.device_count() if cuda_available else 0
    except (RuntimeError, OSError) as exc:
        raise ModelInitializationError("Unable to inspect CUDA availability") from exc

    if device_count == 0:
        if requested not in {"auto", "cpu"}:
            raise ModelInitializationError(f"Requested CUDA device is unavailable: {requested}")
        device = torch.device("cpu")
        logger.info(
            "Inference device selected",
            extra={
                "context": {
                    "requested_device": requested,
                    "device": str(device),
                    "hardware": platform.processor() or platform.machine(),
                }
            },
        )
        return device

    try:
        index = int(requested.partition(":")[2] or "0")
    except ValueError as exc:
        raise ModelInitializationError(f"Invalid CUDA device index: {requested}") from exc
    if index >= device_count:
        raise ModelInitializationError(
            f"CUDA device index {index} is unavailable; {device_count} device(s) detected"
        )

    try:
        device = torch.device("cuda", index)
        properties = torch.cuda.get_device_properties(device)
    except (RuntimeError, OSError, AssertionError) as exc:
        raise ModelInitializationError(f"Unable to initialize CUDA device {index}") from exc

    logger.info(
        "Inference device selected",
        extra={
            "context": {
                "requested_device": requested,
                "device": str(device),
                "hardware": properties.name,
                "gpu_memory_mib": properties.total_memory // (1024 * 1024),
                "cuda_build": torch.version.cuda,
            }
        },
    )
    return device
