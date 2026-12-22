"""Persistent CPU PaddleOCR worker using the separately provisioned interpreter."""

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import Any, TextIO

from anpr.application.exceptions import ModelInitializationError, RecognitionError
from anpr.application.models import ImageArray, validate_plate_image
from anpr.domain.models import OCRResult


class IsolatedPaddleRecognizer:
    """Initialize one worker per run and exchange only localized plate crops."""

    device = "cpu"

    def __init__(self, interpreter: Path, model_directory: Path, device: str, log: TextIO) -> None:
        if device not in {"cpu", "auto"}:
            raise ModelInitializationError("PaddleOCR supports CPU execution")
        if not interpreter.is_file():
            raise ModelInitializationError("PaddleOCR interpreter missing. Run anpr doctor for setup guidance.")
        if not model_directory.is_dir():
            raise ModelInitializationError("Local PaddleOCR model directory is missing")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
        environment["PYTHONUTF8"] = "1"
        environment.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        environment.setdefault("PADDLE_PDX_CACHE_HOME", str(Path(".runtime/paddlex-cache").resolve()))
        try:
            self._process = subprocess.Popen(
                [str(interpreter.resolve()), "-u", "-m", "anpr.infrastructure.recognition.paddle_worker",
                 str(model_directory.resolve()), device],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", bufsize=1, env=environment,
            )
        except OSError as exc:
            raise ModelInitializationError("Could not start the PaddleOCR interpreter") from exc
        try:
            response = self._read()
            if response.get("status") != "ready":
                raise ModelInitializationError("PaddleOCR initialization failed. See the private worker log.")
        except BaseException:
            self.close()
            raise

    def _read(self) -> dict[str, Any]:
        stream = self._process.stdout
        assert stream is not None
        try:
            line = stream.readline()
            message = json.loads(line)
        except (OSError, ValueError) as exc:
            raise RecognitionError("PaddleOCR worker stopped or returned an invalid response") from exc
        if not isinstance(message, dict):
            raise RecognitionError("PaddleOCR worker returned an invalid message")
        return message

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        validate_plate_image(plate_image)
        stream = self._process.stdin
        assert stream is not None
        try:
            request = {"shape": list(plate_image.shape), "pixels": base64.b64encode(plate_image.tobytes()).decode("ascii")}
            stream.write(json.dumps(request) + "\n")
            stream.flush()
            response = self._read()
        except (OSError, ValueError) as exc:
            raise RecognitionError("Could not communicate with the PaddleOCR worker") from exc
        if response.get("status") != "ok":
            raise RecognitionError("PaddleOCR recognition failed. See the private worker log.")
        result = response.get("result")
        if result is None:
            return None
        if not isinstance(result, dict) or not isinstance(result.get("raw_text"), str):
            raise RecognitionError("PaddleOCR worker returned invalid OCR data")
        return OCRResult(result["raw_text"], result.get("confidence"))

    def close(self) -> None:
        """Close the request stream and terminate a worker that fails to exit promptly."""
        process = self._process
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass  # A worker that already exited has no remaining request stream.
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            if process.stdout is not None:
                process.stdout.close()
