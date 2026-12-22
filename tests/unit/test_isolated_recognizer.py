"""Verify persistent OCR transport, result conversion and initialization failures."""

import _thread
import subprocess
import sys
from contextlib import suppress
from io import StringIO
from pathlib import Path
from threading import Timer
from time import monotonic
from typing import Any

import numpy as np
import psutil  # type: ignore[import-untyped]
import pytest

from anpr.application.exceptions import (
    ModelInitializationError,
    RecognitionError,
    RecognitionUnavailableError,
)
from anpr.infrastructure.recognition import isolated
from anpr.infrastructure.recognition.isolated import IsolatedPaddleRecognizer


class FakeWorker:
    def __init__(self, responses: str) -> None:
        self.stdin = StringIO()
        self.stdout = StringIO(responses)
        self.waited = False

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return 0

    def poll(self) -> int:
        return self.wait()


def test_packaged_launch_keeps_host_dependencies_out_of_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-editable ANPR installation shares its directory with other packages."""
    host_site = tmp_path / "host-site"
    package = host_site / "anpr"
    worker_dir = package / "infrastructure" / "recognition"
    worker_dir.mkdir(parents=True)
    for directory in (package, worker_dir.parent, worker_dir):
        (directory / "__init__.py").touch()
    (host_site / "cv2.py").write_text(
        'raise RuntimeError("host OpenCV loaded")\n', encoding="utf-8"
    )
    (worker_dir / "paddle_worker.py").write_text(
        "import cv2, json, sys\n"
        'print(json.dumps({"status": "ready"}), flush=True)\n'
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        '    result = {"raw_text": "AB0123", "confidence": 0.9}\n'
        '    print(json.dumps({"status": "ok", "request_id": request["request_id"], '
        '"result": result}), flush=True)\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(isolated, "__file__", str(worker_dir / "isolated.py"))
    monkeypatch.setenv("PYTHONPATH", str(host_site))
    with (tmp_path / "worker.log").open("w", encoding="utf-8") as log:
        reader = IsolatedPaddleRecognizer(Path(sys.executable), tmp_path, "cpu", log)
        try:
            result = reader.recognize(np.ones((12, 12, 3), dtype=np.uint8))
            assert result is not None and result.raw_text == "AB0123"
        finally:
            reader.close()


def test_recognition_reuses_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    interpreter = tmp_path / "python.exe"
    interpreter.touch()
    worker = FakeWorker(
        '{"status":"ready"}\n'
        '{"status":"ok","request_id":1,"result":{"raw_text":"AB0123","confidence":0.9}}\n'
        '{"status":"ok","request_id":2,"result":null}\n'
        '{"status":"error","request_id":3}\n'
    )
    calls: list[object] = []

    def launch(*args: object, **kwargs: object) -> FakeWorker:
        calls.append(args)
        return worker

    monkeypatch.setattr("anpr.infrastructure.recognition.isolated.subprocess.Popen", launch)
    reader = IsolatedPaddleRecognizer(interpreter, tmp_path, "cpu", StringIO())
    try:
        image = np.ones((12, 24, 3), dtype=np.uint8)
        result = reader.recognize(image)
        assert result is not None and result.raw_text == "AB0123"
        assert reader.recognize(image) is None
        with pytest.raises(RecognitionError):
            reader.recognize(image)
        assert len(calls) == 1
        assert len(worker.stdin.getvalue().splitlines()) == 3
    finally:
        reader.close()
    assert worker.waited and worker.stdout.closed and worker.stdin.closed


def test_worker_startup_failure_closes_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ModelInitializationError):
        IsolatedPaddleRecognizer(tmp_path / "missing.exe", tmp_path, "cpu", StringIO())
    interpreter = tmp_path / "python.exe"
    interpreter.touch()
    worker = FakeWorker("invalid protocol\n")
    monkeypatch.setattr(
        "anpr.infrastructure.recognition.isolated.subprocess.Popen", lambda *a, **k: worker
    )
    with pytest.raises(ModelInitializationError):
        IsolatedPaddleRecognizer(interpreter, tmp_path, "cpu", StringIO())
    assert worker.waited and worker.stdout.closed


@pytest.mark.parametrize(
    "reply",
    [
        '{"status":"ok","request_id":2,"result":null}\n',
        '{"status":"ok","request_id":1}\n',
        '{"status":"ok","request_id":1,"result":{"raw_text":"ABC","confidence":true}}\n',
        "x" * (64 * 1024 + 1) + "\n",
    ],
)
def test_malformed_reply_disables_worker(
    reply: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    interpreter = tmp_path / "python.exe"
    interpreter.touch()
    worker = FakeWorker('{"status":"ready"}\n' + reply)
    monkeypatch.setattr(
        "anpr.infrastructure.recognition.isolated.subprocess.Popen", lambda *a, **k: worker
    )
    reader = IsolatedPaddleRecognizer(interpreter, tmp_path, "cpu", StringIO())
    try:
        image = np.ones((12, 24, 3), dtype=np.uint8)
        with pytest.raises(RecognitionUnavailableError):
            reader.recognize(image)
        with pytest.raises(RecognitionUnavailableError, match="no longer available"):
            reader.recognize(image)
    finally:
        reader.close()
    assert worker.waited and worker.stdout.closed and worker.stdin.closed


@pytest.mark.parametrize(
    ("behavior", "error", "message"),
    [
        ("startup", ModelInitializationError, "startup timed out"),
        ("blocked_write", RecognitionUnavailableError, "request timed out"),
        ("blocked_read", RecognitionUnavailableError, "request timed out"),
        ("crash", RecognitionUnavailableError, "stopped"),
        ("interrupt", KeyboardInterrupt, None),
    ],
)
def test_worker_process_tree_is_reaped(
    behavior: str,
    error: type[BaseException],
    message: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use actual subprocess pipes and the current Windows virtual-environment launcher."""
    child_pid = tmp_path / "worker.pid"
    parts = [
        "from pathlib import Path",
        "import os, sys, time",
        f"Path({str(child_pid)!r}).write_text(str(os.getpid()))",
    ]
    if behavior != "startup":
        parts.append("""print('{"status":"ready"}', flush=True)""")
    if behavior in {"blocked_read", "crash", "interrupt"}:
        parts.append("sys.stdin.readline()")
    parts.append("sys.exit(17)" if behavior == "crash" else "time.sleep(60)")
    command = [sys.executable, "-u", "-c", "\n".join(parts)]
    popen = subprocess.Popen
    launched: list[subprocess.Popen[str]] = []

    def redirect(args: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        if "anpr.infrastructure.recognition.paddle_worker" not in args:
            return popen(args, **kwargs)
        process = popen(command, **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr("anpr.infrastructure.recognition.isolated.subprocess.Popen", redirect)
    started = monotonic()
    timer = None
    reader = None
    with (tmp_path / "worker.log").open("w", encoding="utf-8") as log:
        try:
            with pytest.raises(error, match=message):
                reader = IsolatedPaddleRecognizer(
                    Path(sys.executable),
                    tmp_path,
                    "cpu",
                    log,
                    startup_timeout=2,
                    request_timeout=0.5 if behavior != "interrupt" else 5,
                )
                if behavior == "interrupt":
                    timer = Timer(0.15, _thread.interrupt_main)
                    timer.start()
                size = 384 if behavior == "blocked_write" else 12
                reader.recognize(np.ones((size, size, 3), dtype=np.uint8))
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if reader is not None:
                reader.close()
    assert monotonic() - started < 10
    assert launched[0].poll() is not None
    with suppress(psutil.NoSuchProcess):
        psutil.Process(int(child_pid.read_text(encoding="utf-8"))).wait(timeout=2)
    if reader is not None:
        assert not reader._io.is_alive()
