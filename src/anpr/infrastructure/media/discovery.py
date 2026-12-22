"""Deterministic local media selection with recursive output exclusion."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anpr.application.batch import FailedInput
from anpr.infrastructure.media.opencv import IMAGE_SUFFIXES, VIDEO_SUFFIXES


@dataclass(frozen=True, slots=True)
class DiscoveredInputs:
    paths: tuple[Path, ...]
    failures: tuple[FailedInput, ...]


def discover_inputs(
    inputs: Sequence[Path], output_root: Path, *, recursive: bool
) -> DiscoveredInputs:
    """Discover supportable inputs once, retaining explicit invalid source diagnostics."""
    supported = IMAGE_SUFFIXES | VIDEO_SUFFIXES
    output = output_root.resolve()
    paths: dict[Path, None] = {}
    errors: list[FailedInput] = []

    def on_error(error: OSError) -> None:
        errors.append(
            FailedInput(str(error.filename), type(error).__name__, "Unable to read directory")
        )

    for supplied in inputs:
        try:
            source = supplied.resolve()
            if source.is_file():
                if source.suffix.lower() not in supported:
                    raise ValueError("Unsupported media extension")
                paths[source] = None
                continue
            if not source.is_dir():
                raise ValueError("Input does not exist or is not a regular file or directory")
            if source.is_relative_to(output):
                raise ValueError("Input directory is inside the configured output directory")
            found = False
            errors_before = len(errors)
            for parent, directories, filenames in os.walk(
                source, onerror=on_error, followlinks=False
            ):
                directory = Path(parent)
                subdirectories = []
                if recursive:
                    for name in sorted(directories):
                        entry = directory / name
                        child = _resolve_child(entry, source, output, errors)
                        if child == entry:
                            subdirectories.append(name)
                directories[:] = subdirectories
                for filename in sorted(filenames):
                    if Path(filename).suffix.lower() not in supported:
                        continue
                    candidate = _resolve_child(directory / filename, source, output, errors)
                    if (
                        candidate is not None
                        and candidate.suffix.lower() in supported
                        and candidate.is_file()
                    ):
                        paths[candidate] = None
                        found = True
            if not found and len(errors) == errors_before:
                raise ValueError("No supported media files were discovered")
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(FailedInput(str(supplied), type(exc).__name__, str(exc)))
    return DiscoveredInputs(
        tuple(sorted(paths, key=lambda path: (str(path).casefold(), str(path)))), tuple(errors)
    )


def _resolve_child(
    entry: Path, source: Path, output: Path, errors: list[FailedInput]
) -> Path | None:
    try:
        candidate = entry.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        errors.append(FailedInput(str(entry), type(exc).__name__, "Unable to resolve input path"))
        return None
    if candidate.is_relative_to(output):
        return None
    if not candidate.is_relative_to(source):
        errors.append(
            FailedInput(str(entry), "InvalidInputError", "Linked path leaves the input directory")
        )
        return None
    return candidate
