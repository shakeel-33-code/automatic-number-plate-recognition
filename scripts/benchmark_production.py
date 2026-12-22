"""Run repeatable local CLI benchmarks and record timing and resource measurements."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from statistics import mean, quantiles
from time import perf_counter, sleep
from typing import Any, ParamSpec, TypeVar

import psutil  # type: ignore[import-untyped]

P = ParamSpec("P")
R = TypeVar("R")
MIB = 1024**2


def profile(output: Path, arguments: list[str]) -> int:
    """Run one real CLI invocation with temporary, benchmark-only instrumentation."""
    entered = perf_counter()
    import torch
    from openpyxl.writer.excel import ExcelWriter  # type: ignore[import-untyped]

    from anpr.application.consensus import ConsensusPolicy
    from anpr.application.image_processing import AnalyzedImage, ImageProcessor
    from anpr.application.models import Frame
    from anpr.application.registration_recognition import RegistrationRecognitionService
    from anpr.application.tracking import IoUPlateTracker
    from anpr.bootstrap import build_detector
    from anpr.cli import app
    from anpr.infrastructure.detection.yolo import YOLOPlateDetector
    from anpr.infrastructure.media.opencv import OpenCVFrames
    from anpr.infrastructure.preprocessing.opencv import OpenCVPlatePreprocessor
    from anpr.infrastructure.recognition.isolated import IsolatedPaddleRecognizer

    values: dict[str, list[float]] = defaultdict(list)
    image_detections: dict[str, list[dict[str, Any]]] = {}

    def record(label: str, callable_: Callable[P, R]) -> Callable[P, R]:
        @wraps(callable_)
        def measured(*args: P.args, **kwargs: P.kwargs) -> R:
            started = perf_counter()
            try:
                return callable_(*args, **kwargs)
            finally:
                values[label].append((perf_counter() - started) * 1000)

        return measured

    convert = YOLOPlateDetector._convert_predictions
    recognize = RegistrationRecognitionService.recognize
    worker_result = IsolatedPaddleRecognizer._result
    process_image = ImageProcessor.process

    def capture_image(self: ImageProcessor, frame: Frame) -> AnalyzedImage:
        analyzed = process_image(self, frame)
        image_detections[frame.metadata.source_filename] = [
            asdict(plate.detection) for plate in analyzed.plates
        ]
        return analyzed

    def measure_conversion(
        self: YOLOPlateDetector, result: Any, width: int, height: int, confidence_threshold: float
    ) -> Any:
        # Ultralytics records synchronized CUDA wall times for each predictor stage.
        for key in ("preprocess", "inference", "postprocess"):
            speed = result.speed.get(key)
            if isinstance(speed, (int, float)) and speed >= 0:
                values[f"yolo_{key}"].append(float(speed))
        return convert(self, result, width, height, confidence_threshold)

    def measure_recognition(self: RegistrationRecognitionService, *args: Any) -> Any:
        outcome = recognize(self, *args)
        values["crop_extraction"].append(outcome.initial.extraction_ms)
        values["ocr_call"].append(outcome.initial.ocr_ms)
        if outcome.refinement is not None:
            retry = outcome.refinement
            values["crop_extraction"].append(retry.extraction_ms)
            values["ocr_call"].append(retry.ocr_ms)
            values["retry_ocr_and_extraction"].append(retry.ocr_ms + retry.extraction_ms)
        return outcome

    def measure_worker(self: IsolatedPaddleRecognizer, response: dict[str, Any]) -> Any:
        result = worker_result(self, response)
        elapsed = response.get("recognition_ms")
        if isinstance(elapsed, (float, int)):
            values["paddle_adapter_in_worker"].append(float(elapsed))
        return result

    # These substitutions run only inside a dedicated benchmark process.
    setattr(YOLOPlateDetector, "_convert_predictions", measure_conversion)  # noqa: B010
    setattr(RegistrationRecognitionService, "recognize", measure_recognition)  # noqa: B010
    setattr(IsolatedPaddleRecognizer, "_result", measure_worker)  # noqa: B010
    setattr(ImageProcessor, "process", capture_image)  # noqa: B010
    for owner, method, label in (
        (YOLOPlateDetector, "detect_at_scale", "detector_call"),
        (RegistrationRecognitionService, "recognize", "recognition_total"),
        (OpenCVFrames, "__next__", "decode_to_next_sample"),
        (OpenCVPlatePreprocessor, "preprocess", "ocr_image_preprocessing"),
        (IoUPlateTracker, "update", "tracking"),
        (ConsensusPolicy, "evaluate", "consensus"),
        (ExcelWriter, "write_data", "excel_serialization"),
    ):
        setattr(owner, method, record(label, getattr(owner, method)))
    del build_detector  # Import setup is included in startup timing.
    startup_ms = (perf_counter() - entered) * 1000
    try:
        exit_code = app(args=arguments, standalone_mode=False)
    finally:
        cuda = {}
        if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
            device = torch.cuda.current_device()
            torch.cuda.synchronize(device)
            cuda = {
                "allocated_end_mib": torch.cuda.memory_allocated(device) / MIB,
                "reserved_end_mib": torch.cuda.memory_reserved(device) / MIB,
                "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
            }
        output.write_text(
            json.dumps(
                {
                    "startup_import_ms": startup_ms,
                    "cuda": cuda,
                    "samples_ms": values,
                    "image_detections": image_detections,
                }
            ),
            encoding="utf-8",
        )
    return exit_code if isinstance(exit_code, int) else 0


def _distribution(values: Sequence[float]) -> dict[str, int | float] | None:
    if not values:
        return None
    cuts = quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]] * 99
    return {
        "count": len(values),
        "mean": mean(values),
        "median": cuts[49],
        "p95": cuts[94],
        "p99": cuts[98],
        "min": min(values),
        "max": max(values),
        "total": sum(values),
    }


def _gpu_snapshot() -> str | None:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    result = subprocess.run(
        [executable, "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _sample(process: Any, processes: dict[int, Any], started: float) -> dict[str, Any]:
    try:
        children = process.children(recursive=True)
    except psutil.Error:
        children = []
    current = []
    for item in [process, *children]:
        try:
            known = processes.setdefault(item.pid, item)
            current.append(
                {
                    "pid": known.pid,
                    "main": known.pid == process.pid,
                    "worker": "anpr.infrastructure.recognition.paddle_worker" in known.cmdline(),
                    "rss_mib": known.memory_info().rss / MIB,
                    "cpu_percent_one_core": known.cpu_percent(),
                }
            )
        except psutil.Error:
            continue
    return {"seconds": perf_counter() - started, "processes": current}


def measure(output: Path, label: str, arguments: list[str]) -> None:
    """Run an instrumented command and sample parent and OCR worker without attaching to them."""
    output = (output / label).resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile_path = output / "profile.json"
    command = [sys.executable, "-m", "scripts.benchmark_production", "--child", str(profile_path)]
    command.extend(["process", "--quiet", "--output", str(output), *arguments])
    before_gpu = _gpu_snapshot()
    started = perf_counter()
    samples = []
    tracked: dict[int, Any] = {}
    with (
        (output / "terminal.txt").open("w", encoding="utf-8") as terminal,
        subprocess.Popen(command, stdout=terminal, stderr=subprocess.STDOUT) as child,
    ):
        process = psutil.Process(child.pid)
        try:
            while child.poll() is None:
                samples.append(_sample(process, tracked, started))
                sleep(0.25)
        except KeyboardInterrupt:
            # The child CLI receives the same console interrupt and owns its OCR cleanup.
            child.wait(timeout=20)
            raise
    elapsed = perf_counter() - started
    alive = [pid for pid, item in tracked.items() if item.is_running()]
    summaries = list(output.glob("run_*/summary.json"))
    summary = json.loads(summaries[0].read_text(encoding="utf-8")) if summaries else None
    instrumentation = (
        json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.is_file() else {}
    )
    timings = instrumentation.get("samples_ms", {})
    distributions = {name: _distribution(data) for name, data in timings.items()}
    for name in ("detector_call", "yolo_inference", "ocr_call"):
        data = timings.get(name, [])
        if data:
            distributions[f"{name}_warm"] = _distribution(data[1:])
    (output / "measurement.json").write_text(
        json.dumps(
            {
                "command_arguments": arguments,
                "exit_code": child.returncode,
                "wall_seconds": elapsed,
                "first_detector_call_ms": next(iter(timings.get("detector_call", [])), None),
                "first_ocr_call_ms": next(iter(timings.get("ocr_call", [])), None),
                "startup_import_ms": instrumentation.get("startup_import_ms"),
                "cuda": instrumentation.get("cuda"),
                "gpu_before": before_gpu,
                "gpu_after": _gpu_snapshot(),
                "alive_observed_pids_after_exit": alive,
                "timings_ms": distributions,
                "resource_samples": samples,
                "run_summary": str(summaries[0]) if summaries else None,
                "statistics": summary.get("statistics") if summary else None,
                "initialization": summary.get("initialization") if summary else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{label}: exit {child.returncode}, {elapsed:.2f} s", flush=True)
    if child.returncode != 0:
        raise SystemExit(child.returncode)


def main() -> int:
    if sys.argv[1:2] == ["--child"]:
        return profile(Path(sys.argv[2]), sys.argv[3:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("Dataset/images"))
    parser.add_argument("--sizes", type=int, nargs="*", default=[])
    parser.add_argument("--video", type=Path, default=Path("Dataset/videos/repeat_test.mp4"))
    parser.add_argument("--intervals", type=int, nargs="*", default=[])
    args = parser.parse_args()
    images = sorted(
        file
        for file in args.images.iterdir()
        if file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    )
    for size in args.sizes:
        if not 1 <= size <= len(images):
            parser.error(f"Image sample size must be between 1 and {len(images)}")
        arguments = (
            ["--input", str(args.images)]
            if size == len(images)
            else [
                word
                for index in range(size)
                for word in ("--input", str(images[index * len(images) // size]))
            ]
        )
        measure(args.output, f"images_{size}", arguments)
    for interval in args.intervals:
        measure(
            args.output,
            f"video_{args.video.stem}_{interval}",
            [
                "--input",
                str(args.video),
                "--frame-interval",
                str(interval),
                "--annotate",
            ],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
