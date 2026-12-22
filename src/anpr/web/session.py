"""Session-owned storage, run serialization, and shared backend invocation."""

import logging
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import time

import psutil  # type: ignore[import-untyped]

from anpr.application.batch import SourceProgress
from anpr.core.config import Settings
from anpr.run import RunResult, execute_run
from anpr.web.uploads import StagedInputs, Upload, UploadError, WebLimits, stage_uploads

_RUN_LOCK = Lock()
logger = logging.getLogger(__name__)


def _remove_abandoned_sessions(root: Path) -> None:
    """Reclaim expired, process-owned workspaces left by an abruptly stopped server."""
    for child in root.iterdir():
        match = re.fullmatch(r"session-(\d+)-[a-z0-9_]{8}", child.name)
        if match is None or child.is_symlink() or not child.is_dir():
            continue
        try:
            if time() - child.stat().st_mtime < 120 or psutil.pid_exists(int(match[1])):
                continue
            if child.resolve().parent == root:
                shutil.rmtree(child)
        except OSError:
            logger.warning("Unable to remove an expired web session directory")


class SessionWorkspace:
    """Own only this browser session's temporary inputs and published artifacts."""

    def __init__(self, root: Path = Path(".runtime/web-sessions")) -> None:
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
        _remove_abandoned_sessions(root)
        self._session = TemporaryDirectory(prefix=f"session-{os.getpid()}-", dir=root)
        self._run: TemporaryDirectory[str] | None = None

    def new_run(self) -> Path:
        if self._run is not None:
            self._run.cleanup()
        self._run = TemporaryDirectory(prefix="work-", dir=self._session.name)
        return Path(self._run.name)

    def close(self) -> None:
        if self._run is not None:
            self._run.cleanup()
            self._run = None
        self._session.cleanup()


@dataclass(frozen=True, slots=True)
class WebRun:
    staged: StagedInputs
    result: RunResult | None


def process_uploads(
    workspace: SessionWorkspace,
    uploads: list[Upload],
    limits: WebLimits,
    progress: Callable[[SourceProgress], None],
    *,
    frame_interval: int,
    annotate: bool,
    save_crops: bool,
) -> WebRun:
    """Use the CLI's run lifecycle under a process-wide lock shared by web sessions."""
    if not _RUN_LOCK.acquire(blocking=False):
        raise UploadError("Another processing run is active. Please try again when it completes.")
    try:
        directory = workspace.new_run()
        staged = stage_uploads(uploads, directory / "inputs", limits)
        if not staged.discovered.paths:
            return WebRun(staged, None)
        settings = Settings(
            output_dir=directory / "output",
            frame_sampling_interval=frame_interval,
            registration_automatic_acceptance=False,
        )
        result = execute_run(
            settings, staged.discovered, progress, annotate=annotate, save_crops=save_crops
        )
        return WebRun(staged, result)
    finally:
        _RUN_LOCK.release()
