"""Readiness checks that inspect the environment without allocating inference models."""

import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from tempfile import NamedTemporaryFile

from anpr.core.config import Settings


@dataclass(frozen=True, slots=True)
class HealthCheck:
    name: str
    status: str
    detail: str


def inspect_system(settings: Settings) -> list[HealthCheck]:
    """Return actionable readiness diagnostics for the selected configuration."""
    checks = [
        HealthCheck(
            "Python",
            "OK" if sys.version_info[:2] == (3, 11) else "ERROR",
            f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} "
            "(requires Python 3.11)",
        )
    ]
    required = (
        "torch",
        "torchvision",
        "ultralytics",
        "cv2",
        "numpy",
        "psutil",
        "pydantic",
        "pydantic_settings",
        "openpyxl",
        "typer",
        "rich",
    )
    for module in required:
        available = importlib.util.find_spec(module) is not None
        checks.append(
            HealthCheck(
                module,
                "OK" if available else "ERROR",
                "Available" if available else "Run uv sync --locked",
            )
        )
    checks.append(HealthCheck("Configuration", "OK", "Validated application settings"))
    try:
        import torch

        checks.append(HealthCheck("PyTorch", "OK", str(torch.__version__)))
        available = torch.cuda.is_available()
        explicit = settings.inference_device.startswith("cuda") or (
            settings.ocr_provider != "paddleocr" and settings.ocr_device.startswith("cuda")
        )
        checks.append(
            HealthCheck(
                "CUDA",
                "OK" if available else ("ERROR" if explicit else "WARN"),
                f"CUDA build {torch.version.cuda}; available: {available}"
                if available
                else "CUDA unavailable. Choose --device cpu/auto or install a compatible "
                "NVIDIA driver.",
            )
        )
        if available:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                checks.append(
                    HealthCheck(
                        f"GPU {index}", "OK", f"{props.name}, {props.total_memory / 2**30:.2f} GiB"
                    )
                )
            devices = [("Detector GPU", settings.inference_device)]
            if settings.ocr_provider != "paddleocr":
                devices.append(("OCR GPU", settings.ocr_device))
            for name, requested in devices:
                if (
                    requested.startswith("cuda:")
                    and int(requested.split(":", 1)[1]) >= torch.cuda.device_count()
                ):
                    checks.append(HealthCheck(name, "ERROR", "GPU index is unavailable"))
    except (ImportError, OSError, RuntimeError) as exc:
        checks.append(
            HealthCheck(
                "PyTorch runtime",
                "ERROR",
                f"Unable to inspect PyTorch ({type(exc).__name__}); run uv sync --locked",
            )
        )
    checkpoint = settings.model_path
    try:
        ready = checkpoint.is_file() and checkpoint.stat().st_size > 0
    except OSError:
        ready = False
    checks.append(
        HealthCheck(
            "Detection checkpoint",
            "OK" if ready else "ERROR",
            str(checkpoint)
            if ready
            else "Provide the authorized .pt checkpoint via --model or ANPR_MODEL_PATH",
        )
    )
    checks.append(HealthCheck("OCR provider", "OK", settings.ocr_provider))
    if settings.ocr_provider == "paddleocr":
        checks.extend(_paddle_checks(settings))
    else:
        available = importlib.util.find_spec("easyocr") is not None
        checks.append(
            HealthCheck(
                "EasyOCR",
                "OK" if available else "ERROR",
                "Available" if available else "Run uv sync --locked",
            )
        )
        required_files = ["english_g2.pth"]
        if settings.ocr_provider == "easyocr":
            required_files.append("craft_mlt_25k.pth")
        missing = [name for name in required_files if not (settings.ocr_model_dir / name).is_file()]
        checks.append(
            HealthCheck(
                "EasyOCR weights",
                "ERROR" if missing else "OK",
                "Missing " + ", ".join(missing) if missing else str(settings.ocr_model_dir),
            )
        )
    try:
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=settings.output_dir, prefix=".doctor-"):
            pass
        checks.append(HealthCheck("Output permissions", "OK", str(settings.output_dir)))
    except OSError:
        checks.append(
            HealthCheck("Output permissions", "ERROR", "Choose a writable directory with --output")
        )
    return checks


def _paddle_checks(settings: Settings) -> list[HealthCheck]:
    interpreter = settings.paddle_ocr_python
    checks = []
    if interpreter.is_file():
        command = [
            str(interpreter.resolve()),
            "-I",
            "-c",
            "import sys, importlib.util; "
            "raise SystemExit(0 if sys.version_info[:2] == (3,11) and "
            "all(importlib.util.find_spec(x) for x in ('paddleocr','paddle','paddlex','cv2')) "
            "else 1)",
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=10, check=False
            )
            ready = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ready = False
        checks.append(
            HealthCheck(
                "PaddleOCR environment",
                "OK" if ready else "ERROR",
                str(interpreter)
                if ready
                else "Recreate the isolated PaddleOCR environment as documented in README.md",
            )
        )
    else:
        checks.append(
            HealthCheck(
                "PaddleOCR environment",
                "ERROR",
                "Provision .runtime/paddle-ocr or set ANPR_PADDLE_OCR_PYTHON",
            )
        )
    required = ("inference.json", "inference.pdiparams", "inference.yml")
    missing = [name for name in required if not (settings.paddle_ocr_model_dir / name).is_file()]
    checks.append(
        HealthCheck(
            "PaddleOCR weights",
            "ERROR" if missing else "OK",
            "Missing " + ", ".join(missing) if missing else str(settings.paddle_ocr_model_dir),
        )
    )
    if settings.ocr_device not in {"cpu", "auto"}:
        checks.append(HealthCheck("PaddleOCR device", "ERROR", "Set ANPR_OCR_DEVICE=cpu"))
    return checks
