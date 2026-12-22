"""Persistent CPU PaddleOCR worker using the separately provisioned interpreter."""

import base64
import json
import logging
import os
import subprocess
from contextlib import suppress
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock, Thread
from time import monotonic
from typing import IO, Any, TextIO

from anpr.application.exceptions import (
    ModelInitializationError,
    RecognitionError,
    RecognitionUnavailableError,
)
from anpr.application.models import ImageArray, validate_plate_image
from anpr.domain.exceptions import InvalidDomainDataError
from anpr.domain.models import OCRResult

logger = logging.getLogger(__name__)
_RESPONSE_LIMIT = 64 * 1024
_SHUTDOWN_SECONDS = 3
_WORKER_MODULE = "anpr.infrastructure.recognition.paddle_worker"
# Import only the host's ANPR package. The worker resolves dependencies in its own environment.
_WORKER_BOOTSTRAP = """
import importlib.util
import runpy
import sys

spec = importlib.util.spec_from_file_location("anpr", sys.argv.pop(1))
assert spec is not None and spec.loader is not None
package = importlib.util.module_from_spec(spec)
sys.modules["anpr"] = package
spec.loader.exec_module(package)
runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
"""


class IsolatedPaddleRecognizer:
    """Initialize one worker per run and exchange only localized plate crops."""

    device = "cpu"

    def __init__(
        self,
        interpreter: Path,
        model_directory: Path,
        device: str,
        log: TextIO,
        *,
        startup_timeout: float = 60,
        request_timeout: float = 30,
    ) -> None:
        if device not in {"cpu", "auto"}:
            raise ModelInitializationError("PaddleOCR supports CPU execution")
        if not interpreter.is_file():
            raise ModelInitializationError(
                "PaddleOCR interpreter missing. Run anpr doctor for setup guidance."
            )
        if not model_directory.is_dir():
            raise ModelInitializationError("Local PaddleOCR model directory is missing")
        if not all(isfinite(value) and value > 0 for value in (startup_timeout, request_timeout)):
            raise ModelInitializationError("PaddleOCR deadlines must be finite positive seconds")
        self._request_timeout = request_timeout
        self._request_id = 0
        self._closed = False
        self._call = Lock()
        self._requests: Queue[tuple[int, ImageArray] | None] = Queue(maxsize=1)
        self._responses: Queue[dict[str, Any] | RecognitionUnavailableError] = Queue(maxsize=1)
        environment = os.environ.copy()
        environment.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        environment.setdefault(
            "PADDLE_PDX_CACHE_HOME", str(Path(".runtime/paddlex-cache").resolve())
        )
        try:
            package_init = Path(__file__).resolve().parents[2] / "__init__.py"
            self._process = subprocess.Popen(
                [
                    str(interpreter.resolve()),
                    "-I",
                    "-u",
                    "-X",
                    "utf8",
                    "-c",
                    _WORKER_BOOTSTRAP,
                    str(package_init),
                    _WORKER_MODULE,
                    str(model_directory.resolve()),
                    device,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=environment,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
        except OSError as exc:
            raise ModelInitializationError("Could not start the PaddleOCR interpreter") from exc
        self._io = Thread(target=self._exchange, name="anpr-paddle-io", daemon=True)
        try:
            self._io.start()
            try:
                response = self._receive("startup", startup_timeout)
            except RecognitionUnavailableError as exc:
                raise ModelInitializationError(f"{exc}. See the private worker log.") from exc
            if response.get("status") != "ready":
                raise ModelInitializationError(
                    "PaddleOCR initialization failed. See the private worker log."
                )
        except BaseException:
            self._shutdown(force=True)
            raise

    @staticmethod
    def _read(stream: IO[str]) -> dict[str, Any]:
        line = stream.readline(_RESPONSE_LIMIT + 1)
        if not line or len(line) > _RESPONSE_LIMIT or not line.endswith("\n"):
            raise RecognitionUnavailableError(
                "PaddleOCR worker closed its output or exceeded the reply limit"
            )
        message = json.loads(line)
        if not isinstance(message, dict):
            raise RecognitionUnavailableError("PaddleOCR worker returned a non-object reply")
        return message

    def _exchange(self) -> None:
        stdin, stdout = self._process.stdin, self._process.stdout
        assert stdin is not None and stdout is not None
        try:
            with stdin, stdout:
                self._responses.put_nowait(self._read(stdout))
                while (request := self._requests.get()) is not None:
                    request_id, image = request
                    payload = {
                        "request_id": request_id,
                        "shape": list(image.shape),
                        "pixels": base64.b64encode(image.tobytes()).decode("ascii"),
                    }
                    stdin.write(json.dumps(payload) + "\n")
                    stdin.flush()
                    self._responses.put_nowait(self._read(stdout))
        except (OSError, ValueError, RecognitionUnavailableError, Full):
            error = RecognitionUnavailableError("PaddleOCR worker stopped or sent an invalid reply")
            with suppress(Full):
                self._responses.put_nowait(error)

    def _receive(self, phase: str, timeout: float) -> dict[str, Any]:
        deadline = monotonic() + timeout
        while (remaining := deadline - monotonic()) > 0:
            try:
                response = self._responses.get(timeout=min(remaining, 0.1))
            except Empty:
                continue
            if isinstance(response, RecognitionUnavailableError):
                raise response
            return response
        raise RecognitionUnavailableError(f"PaddleOCR {phase} timed out after {timeout:g} seconds")

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        validate_plate_image(plate_image)
        with self._call:
            if self._closed:
                raise RecognitionUnavailableError("PaddleOCR worker is no longer available")
            self._request_id += 1
            self._requests.put_nowait((self._request_id, plate_image))
            try:
                return self._result(self._receive("request", self._request_timeout))
            except (KeyboardInterrupt, RecognitionUnavailableError):
                self._shutdown(force=True)
                raise

    def _result(self, response: dict[str, Any]) -> OCRResult | None:
        if (
            type(response.get("request_id")) is not int
            or response["request_id"] != self._request_id
        ):
            raise RecognitionUnavailableError("PaddleOCR reply does not match the active request")
        if response.get("status") == "error":
            raise RecognitionError("PaddleOCR recognition failed. See the private worker log.")
        if response.get("status") != "ok" or "result" not in response:
            raise RecognitionUnavailableError("PaddleOCR worker returned an incomplete reply")
        result = response["result"]
        if result is None:
            return None
        if not isinstance(result, dict) or not isinstance(result.get("raw_text"), str):
            raise RecognitionUnavailableError("PaddleOCR worker returned invalid OCR data")
        confidence = result.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise RecognitionUnavailableError("PaddleOCR worker returned invalid OCR confidence")
        try:
            return OCRResult(result["raw_text"], float(confidence))
        except (InvalidDomainDataError, TypeError, ValueError) as exc:
            raise RecognitionUnavailableError("PaddleOCR worker returned invalid OCR data") from exc

    def close(self) -> None:
        """Close an idle worker by EOF, with bounded forced cleanup as a fallback."""
        with self._call:
            self._shutdown(force=False)

    def _shutdown(self, *, force: bool) -> None:
        if self._closed:
            return
        self._closed = True
        # An interrupted caller may leave a request queued before the I/O thread starts it.
        with suppress(Empty):
            self._requests.get_nowait()
        self._requests.put_nowait(None)
        try:
            if not force:
                self._process.wait(timeout=_SHUTDOWN_SECONDS)
            else:
                self._terminate_worker()
        except subprocess.TimeoutExpired:
            self._terminate_worker()
        finally:
            if self._io.ident is not None:
                self._io.join(timeout=_SHUTDOWN_SECONDS)
            else:
                for stream in (self._process.stdin, self._process.stdout):
                    if stream is not None:
                        stream.close()

    def _terminate_worker(self) -> None:
        process = self._process
        if process.poll() is not None:
            return
        if os.name == "nt":
            # Windows venv launchers spawn CPython separately. Wait for those processes
            # to actually exit so no descendant can keep either pipe open.
            import psutil  # type: ignore[import-untyped]

            try:
                children = psutil.Process(process.pid).children(recursive=True)
                for child in reversed(children):
                    with suppress(psutil.NoSuchProcess):
                        child.kill()
                _, alive = psutil.wait_procs(children, timeout=_SHUTDOWN_SECONDS)
                if alive:
                    logger.error("PaddleOCR descendants exceeded the process exit deadline")
            except psutil.Error as exc:
                if not isinstance(exc, psutil.NoSuchProcess):
                    logger.error(
                        "Unable to clean up a PaddleOCR descendant",
                        extra={"context": {"error_type": type(exc).__name__}},
                    )
        if process.poll() is None:
            process.kill()
        process.wait(timeout=_SHUTDOWN_SECONDS)
