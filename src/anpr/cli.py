"""Thin Typer command handlers for the unified local ANPR application."""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from anpr.core.config import Settings

if TYPE_CHECKING:
    from anpr.application.batch import SourceProgress

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Detect, review and report number plates in local images and recorded video.",
)


def _version_text() -> str:
    try:
        return version("anpr")
    except PackageNotFoundError:
        return "0.1.0"


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"ANPR {_version_text()}")
        raise typer.Exit()


@app.callback()
def root(
    version_flag: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Show the installed application version.",
        ),
    ] = False,
) -> None:
    """Local Automatic Number Plate Recognition."""


def _settings(**overrides: Any) -> Settings:
    """Explicit keyword inputs take precedence over environment and dotenv settings."""
    return Settings(**{key: value for key, value in overrides.items() if value is not None})


def _validated(**overrides: Any) -> Settings:
    try:
        return _settings(**overrides)
    except ValidationError as exc:
        console = Console(stderr=True)
        console.print("[red]Invalid configuration[/red]")
        for error in exc.errors(include_input=False, include_url=False):
            console.print(f"  {'.'.join(map(str, error['loc']))}: {error['msg']}", markup=False)
        raise typer.Exit(2) from exc


class _TerminalProgress:
    """Display counts and operational state without printing recognized registrations."""

    def __init__(self, console: Console, progress: Progress, total: int, quiet: bool) -> None:
        self._console = console
        self._progress = progress
        self._quiet = quiet
        self._files = progress.add_task("Inputs", total=total)
        self._frames = progress.add_task("Video", total=None, visible=False)
        self._interactive = console.is_terminal and not quiet

    def update(self, event: SourceProgress) -> None:
        if self._quiet:
            return
        if event.stage == "frame":
            if self._interactive:
                label = (
                    f"{event.source}: {event.detections} detections, {event.ocr_calls} OCR calls"
                )
                if event.elapsed_seconds:
                    label += f" | {event.sampled / event.elapsed_seconds:.1f} sampled FPS"
                self._progress.update(
                    self._frames,
                    description=label,
                    completed=event.decoded,
                    total=event.reported,
                    visible=True,
                )
        elif event.stage == "started":
            self._progress.update(self._frames, completed=0, total=None, visible=False)
            self._progress.update(self._files, description=f"Processing {event.source}")
            if not self._interactive:
                self._console.print(f"[{event.index}/{event.total}] {event.source}", markup=False)
        elif event.stage in {"completed", "failed"}:
            self._progress.update(
                self._files, advance=1, description=f"{event.source}: {event.stage}"
            )
            self._progress.update(self._frames, visible=False)
            if not self._interactive or event.stage == "failed":
                self._console.print(
                    f"{event.source}: {event.stage} ({event.detections} detections)", markup=False
                )
        else:
            self._console.print(f"{event.stage.capitalize()}: {event.source}", markup=False)


@app.command()
def process(
    input_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--input", "-i", help="Local image, video, or directory. Repeat for multiple sources."
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Root directory for unique processing runs."),
    ] = None,
    model: Annotated[
        Path | None, typer.Option("--model", help="Authorized local .pt detector checkpoint.")
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="Detector device: auto, cpu, cuda, or cuda:N.")
    ] = None,
    ocr_provider: Annotated[
        str | None, typer.Option("--ocr-provider", help="paddleocr, easyocr, or easyocr_crop.")
    ] = None,
    detection_confidence: Annotated[
        float | None,
        typer.Option("--detection-confidence", help="Detector confidence threshold, 0 to 1."),
    ] = None,
    ocr_confidence: Annotated[
        float | None,
        typer.Option("--ocr-confidence", help="Registration corroboration confidence, 0 to 1."),
    ] = None,
    frame_interval: Annotated[
        int | None, typer.Option("--frame-interval", help="Process every Nth source video frame.")
    ] = None,
    image_size: Annotated[
        int | None, typer.Option("--image-size", help="Inference size, a positive multiple of 32.")
    ] = None,
    annotate: Annotated[
        bool, typer.Option("--annotate", help="Save private annotated images and videos.")
    ] = False,
    save_crops: Annotated[
        bool,
        typer.Option(
            "--save-crops", help="Save original padded plate crops for sampled observations."
        ),
    ] = False,
    recursive: Annotated[
        bool, typer.Option("--recursive", help="Search input directories recursively.")
    ] = False,
    overwrite: Annotated[
        bool | None,
        typer.Option(
            "--overwrite/--no-overwrite",
            help="Allow intentional workbook replacement within a run.",
        ),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet", help="Suppress progress and terminal tables; print the run location."
        ),
    ] = False,
    log_level: Annotated[
        str | None, typer.Option("--log-level", help="DEBUG, INFO, WARNING, ERROR, or CRITICAL.")
    ] = None,
) -> None:
    """Process images and recorded video into a consolidated private Excel report."""
    settings = _validated(
        output_dir=output,
        model_path=model,
        inference_device=device,
        ocr_provider=ocr_provider,
        detection_confidence=detection_confidence,
        registration_minimum_confidence=ocr_confidence,
        frame_sampling_interval=frame_interval,
        input_image_size=image_size,
        excel_overwrite=overwrite,
        log_level=log_level.upper() if log_level else None,
    )
    from anpr.infrastructure.media.discovery import discover_inputs

    console = Console(stderr=True)
    try:
        discovered = discover_inputs(
            input_paths or [settings.input_dir], settings.output_dir, recursive=recursive
        )
    except KeyboardInterrupt as exc:
        raise typer.Exit(130) from exc
    except (OSError, RuntimeError) as exc:
        console.print(f"Unable to resolve input or output paths: {exc}", markup=False)
        raise typer.Exit(1) from exc
    if not discovered.paths:
        for failure in discovered.failures:
            console.print(f"{failure.source}: {failure.message}", markup=False)
        raise typer.Exit(2)
    from anpr.run import execute_run

    if not quiet:
        console.print(f"[bold]ANPR {_version_text()}[/bold] | {len(discovered.paths)} input files")
    try:
        with Progress(
            TextColumn("{task.description}", markup=False),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
            disable=quiet or not console.is_terminal,
        ) as progress:
            terminal = _TerminalProgress(console, progress, len(discovered.paths), quiet)
            result = execute_run(
                settings, discovered, terminal.update, annotate=annotate, save_crops=save_crops
            )
    except KeyboardInterrupt as exc:
        raise typer.Exit(130) from exc
    except OSError as exc:
        console.print(f"Unable to create or write the run directory: {exc}", markup=False)
        raise typer.Exit(1) from exc
    for warning in result.summary["video_completion_warnings"]:
        console.print(f"Warning: {warning['message']}", markup=False)
    if not quiet:
        table = Table(title=f"Run {result.status.replace('_', ' ')}")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Successful inputs", str(result.summary["successful_inputs"]))
        table.add_row("Failed inputs", str(len(result.summary["failed_inputs"])))
        if result.summary["skipped_inputs"]:
            table.add_row("Skipped inputs", str(len(result.summary["skipped_inputs"])))
        statistics = result.summary.get("statistics") or {}
        for label, key in (
            ("Detections", "detections"),
            ("OCR calls", "ocr_calls"),
            ("Tracks", "unique_tracks"),
            ("Accepted", "expected_accepted"),
            ("Review required", "expected_review"),
            ("Rejected", "expected_rejected"),
            ("Unreadable", "expected_unreadable"),
        ):
            table.add_row(label, str(statistics.get(key, "—")))
        fps = statistics.get("processing_fps")
        table.add_row("Processing FPS", f"{fps:.2f}" if fps is not None else "—")
        table.add_row("Elapsed", f"{result.summary['elapsed_seconds']:.2f} s")
        console.print(table)
        for failure in result.summary["failed_inputs"]:
            console.print(f"Failed: {failure['source']} ({failure['error_type']})", markup=False)
        if result.summary["error"]:
            console.print(result.summary["error"]["message"], markup=False)
        for label, location in result.summary["artifacts"].items():
            if location:
                console.print(f"{label}: {location}", markup=False)
    typer.echo(str(result.directory))
    raise typer.Exit(result.exit_code)


@app.command()
def config(
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit JSON for automated inspection.")
    ] = False,
) -> None:
    """Display effective validated configuration without loading inference models."""
    settings = _validated()
    values = settings.model_dump(mode="json")
    if json_output:
        typer.echo(json.dumps(values, indent=2))
    else:
        Console().print_json(data=values)


@app.command()
def doctor(
    model: Annotated[Path | None, typer.Option("--model")] = None,
    device: Annotated[str | None, typer.Option("--device")] = None,
    ocr_provider: Annotated[str | None, typer.Option("--ocr-provider")] = None,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Inspect environment, model files, devices and output permissions without model inference."""
    settings = _validated(
        model_path=model, inference_device=device, ocr_provider=ocr_provider, output_dir=output
    )
    from anpr.doctor import inspect_system

    checks = inspect_system(settings)
    table = Table(title=f"ANPR {_version_text()} readiness")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    colors = {"OK": "green", "WARN": "yellow", "ERROR": "red"}
    from rich.text import Text

    for check in checks:
        table.add_row(
            Text(check.name), Text(check.status, style=colors[check.status]), Text(check.detail)
        )
    Console().print(table)
    if any(check.status == "ERROR" for check in checks):
        raise typer.Exit(1)


def main() -> None:
    app()
