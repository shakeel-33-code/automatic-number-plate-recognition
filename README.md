# Automatic Number Plate Recognition

ANPR turns vehicle photos and recorded video into an Excel report for human review. It runs locally on Windows, identifies possible registration numbers, and groups repeat sightings in a recording when the evidence supports a match.

[Try the demo](docs/DEMO.md) · [Set up the application](#setup) · [Explore the architecture](ARCHITECTURE.md)

## From media to report

```mermaid
flowchart LR
    input(["Local media<br/>Photos or video"])
    detect["Find plates<br/>In photos or frames"]
    read["Read plates<br/>Crop and read text"]
    group["Prepare records<br/>Check format<br/>Group video sightings"]
    output(["Publish results<br/>Excel and JSON"])

    input --> detect --> read --> group --> output

    classDef media fill:#e6effc,stroke:#4775ad,color:#173554,stroke-width:1.5px
    classDef processing fill:#eef2ff,stroke:#626fad,color:#25315b,stroke-width:1.5px
    classDef deliverable fill:#e3f5ee,stroke:#39846d,color:#174b3d,stroke-width:1.5px
    class input media
    class detect,read,group processing
    class output deliverable
```

Each photo detection becomes a report row. For video, the application tracks plates across sampled frames, compares repeated reads, and consolidates matching fragments into one visit. It keeps conflicting reads visible for review.

## What reviewers receive

```mermaid
flowchart LR
    run(["Completed run"])
    workbook["Excel workbook"]
    json["JSON summary<br/>Sources, status and failures"]
    records["Recognitions<br/>Candidates and confidence"]
    review["Manual Review<br/>Review outcomes and reasons"]
    summary["Processing Summary<br/>Counts, timing and warnings"]

    run --> workbook
    run --> json
    workbook --> records
    workbook --> review
    workbook --> summary

    classDef runNode fill:#e6effc,stroke:#4775ad,color:#173554,stroke-width:1.5px
    classDef file fill:#e3f5ee,stroke:#39846d,color:#174b3d,stroke-width:1.5px
    classDef sheet fill:#eef2ff,stroke:#626fad,color:#25315b,stroke-width:1.5px
    classDef attention fill:#fff1d8,stroke:#ad7823,color:#573b11,stroke-width:1.5px
    class run runNode
    class workbook,json file
    class records,summary sheet
    class review attention
```

Reviewers can trace each result back to its source and, for video, the recorded time. Automatic acceptance is disabled by default, so the workbook supports a human decision.

## Setup

Use Windows x86-64, Python 3.11, and uv 0.14 or later. Detection supports CPU and CUDA. The verified CUDA setup used PyTorch 2.9.1+cu126 and an NVIDIA RTX 3050 Laptop GPU with 4 GiB VRAM. PaddleOCR runs on CPU.

From the repository root in PowerShell, install the two locked environments.

```powershell
uv sync --locked
New-Item -ItemType Directory -Force .runtime | Out-Null
uv venv --python 3.11 .runtime/paddle-ocr
uv pip sync --require-hashes --only-binary :all: --strict --python .runtime/paddle-ocr/Scripts/python.exe requirements/paddleocr-win-py311.txt
uv pip check --python .runtime/paddle-ocr/Scripts/python.exe
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

The main `uv.lock` pins the application and tools. The [isolated provider lock](requirements/paddleocr-win-py311.txt) pins and hashes 66 packages, including PaddleOCR 3.3.2, PaddlePaddle 3.2.2, and the worker's OpenCV 4.10.0.84 wheel. The [direct requirements](requirements/paddleocr-win-py311.in) are the resolver input for deliberate upgrades.

| Path | Required assets |
| --- | --- |
| `models/anpr_model.pt` | Authorized YOLOv8l detector with the `number_plate` class |
| `models/paddleocr/en_PP-OCRv5_mobile_rec_infer/` | English PaddleOCR weights, including `inference.json`, `inference.pdiparams`, and `inference.yml` |
| `models/easyocr/` | Optional `english_g2.pth` and `craft_mlt_25k.pth` for EasyOCR |
| `input/` | Authorized local media |

Provision the local OCR files before inference. The evaluated detector SHA-256 was `6258ff18ce310ece1fa405ceb83a2581079f659760983f537aa5af0864b9c2a3`. [Official PaddleOCR English recognition weights](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/en_PP-OCRv5_mobile_rec_infer.tar)

```powershell
Get-FileHash models/anpr_model.pt -Algorithm SHA256
uv run --locked anpr doctor
uv run --locked anpr config --json
```

## Run the application

```powershell
uv run --locked anpr --help
uv run --locked anpr process --input Dataset/images/AN1.jpg
uv run --locked anpr process --input Dataset/videos/repeat_test.mp4 --frame-interval 5 --annotate
uv run --locked anpr process --input input/ --recursive --save-crops
uv run --locked anpr process --input Dataset/images/AN1.jpg --ocr-provider easyocr
uv run --locked python -m anpr process --input Dataset/images/AN1.jpg --device cpu --quiet
```

Replace dataset paths with authorized media if the optional [dataset](Dataset/README.md) is absent. Repeat `--input` to combine files and directories. Recursive discovery excludes the output tree and links outside the supplied directory. Use `anpr process --help` for all options. See the [demo guide](docs/DEMO.md) for verified scenarios and expected results.

## Configuration

Explicit CLI arguments take priority over environment variables, `.env`, and validated defaults. Relative paths resolve from the working directory. The [configuration template](.env.example) lists supported settings.

| Setting | Approved default |
| --- | --- |
| Detector size, confidence, NMS IoU | 640 px, 0.25, 0.45 |
| Detector device, OCR provider and device | `auto`, `paddleocr`, CPU |
| Automatic acceptance, corroboration threshold | Disabled, 0.95 |
| Initial crop padding and alternate crop padding | 5% per side, retry 8% horizontal and 3% vertical |
| Frame interval, track history, duplicate window | 1, 24 observations, 5 source seconds |
| Worker startup and request deadlines | 60 seconds and 30 seconds |
| Report | `output/run_<timestamp>_<id>/recognitions.xlsx` |

The application loads one detector and one recognizer per run. A worker protocol failure quarantines the provider and closes the owned processes. Completed source rows are retained when the workbook can still be finalized.

## Outputs and troubleshooting

Match **Source ID** in Excel to `summary.json` to distinguish files with the same name. The JSON also records decoded and reported frame counts, failed and skipped inputs, and artifact locations. Worksheet serial ranges appear after successful workbook publication.

`--annotate` and `--save-crops` create private media. Logs live in the run's `logs/` directory. A successful run with zero detections still writes a workbook with headers and a summary.

| Symptom | Check |
| --- | --- |
| Missing checkpoint or OCR weights | Run `anpr doctor` and verify the configured local paths. |
| CUDA unavailable | Use `--device auto` or `--device cpu`. |
| Worker error or timeout | Inspect `logs/paddleocr.log`, verify the locked interpreter, and retry remaining inputs after resolving the failure. |
| Partial batch | Read `failed_inputs` and `skipped_inputs` in `summary.json`. |
| Video completion warning | Compare actual decoded frames with the advisory container count in the CLI, JSON, or Processing Summary. A discrepancy by itself still permits successful publication. |
| Workbook publication fails | Check output permissions, disk space, and any open file handle at the destination. |

Native exit codes are `0` success, `1` run failure, `2` invalid input or configuration, `3` partial batch, and `130` interruption. Quiet mode prints the run directory to stdout and advisory video warnings to stderr. Read `summary.json` for the native outcome when a launcher translates nonzero codes.

## Engineering and verification

| Location | Responsibility |
| --- | --- |
| `src/anpr/cli.py`, `run.py`, `bootstrap.py`, `doctor.py` | Entry points, run lifecycle, dependency composition, and readiness |
| `src/anpr/domain/`, `application/` | Domain rules, provider protocols, orchestration, and reporting contracts |
| `src/anpr/infrastructure/`, `core/` | OpenCV, model and Excel adapters, configuration, paths, and logging |
| `requirements/`, `uv.lock` | Isolated PaddleOCR and main environment locks |
| `scripts/`, `tests/`, `docs/` | Evaluation and benchmarks, tests, demonstration, and technical walkthrough |

The stack uses Ultralytics/PyTorch, PaddleOCR or EasyOCR, NumPy/OpenCV, OpenPyXL, Pydantic, Typer/Rich, and uv. See [Architecture](ARCHITECTURE.md) and the [technical walkthrough](docs/TECHNICAL_WALKTHROUGH.md).

```powershell
uv lock --check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest --cov=anpr --cov-report=term
```

For the model smoke tests, set `ANPR_RUN_MODEL_SMOKE=1`, `ANPR_RUN_OCR_SMOKE=1`, and `ANPR_TEST_IMAGE` to the absolute path to `Dataset/images/AN1.jpg`. Provision EasyOCR weights for its smoke test. The demo exercises the isolated PaddleOCR worker.

The corrective review passed 392 tests with 89% branch-inclusive coverage, including the enabled YOLO and EasyOCR smoke tests.

### Measured scope

| Evaluation | Observed result |
| --- | --- |
| Live development images, 599 labelled photos | 560 true positives, 19 false positives, 39 misses, 95.08% detection F1 at IoU ≥ 0.50. 276 exact observed registrations (46.08%). |
| Continuous workload, repeated images and local recordings | 20 min 48 s, 4,200 completed sources, two recoverable corrupt inputs, and 4,058 report rows. |
| Actual Highway and Mumbai footage | 756 decoded frames at interval 1. Two unreadable Highway detections and zero Mumbai detections. Independent registration labels are unavailable. |

The evidence supports supervised offline review. Independent labelled field accuracy, native decoder/GPU stall recovery, and long-term retention limits remain open. Keep checkpoints, credentials, identifiable media, and reports local. [Engineering and data handling guidelines](AGENTS.md)
