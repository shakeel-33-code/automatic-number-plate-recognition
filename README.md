# Automatic Number Plate Recognition (ANPR)

A local, production-oriented ANPR application for processing vehicle images and recorded CCTV video. The system detects number plates with a custom YOLOv8l checkpoint, recognizes text using PaddleOCR or EasyOCR, evaluates Indian registration formats, consolidates video observations, and exports structured Excel reports.

The project uses Python 3.11, a modular monolith, and explicit application contracts. The implemented workflows are accessible through the verification entry points in `scripts/`. Automatic acceptance is disabled by default, and uncertain observations retain their OCR evidence and review status.

## Features

- Original-resolution plate crops with bounded, configurable OCR retries.
- CPU or CUDA detection with a local checkpoint and selectable recognition provider.
- Deterministic registration normalization, format validation, and review-only character suggestions.
- Streaming video decoding, configurable frame sampling, source-local IoU tracking, temporal consensus, and duplicate suppression.
- Excel reporting with consolidated recognition outcomes, manual review details, and measured processing statistics.
- Structured logging, immutable domain records, dependency injection, and automated quality checks.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the component boundaries, execution flows, contracts, decision rules, and operational limitations.

## Technology stack

| Area | Technology |
| --- | --- |
| Runtime | Python 3.11, uv |
| Detection | PyTorch 2.9.1, Ultralytics YOLOv8l |
| Recognition | PaddleOCR 3.3.2 / EasyOCR 1.7.2 |
| Image and video | OpenCV, NumPy |
| Configuration | Pydantic Settings |
| Reporting | OpenPyXL |
| Quality | Pytest, Pytest-cov, Ruff, MyPy |

## Getting started

The locked environment targets Windows x86-64 and Python 3.11. CUDA detection is optional. With `auto`, the detector selects CUDA when available and CPU otherwise. The default PaddleOCR adapter runs on CPU.

### 1. Prepare the main environment

Install Python 3.11 and the uv version required by [pyproject.toml](pyproject.toml), then run from the repository root in PowerShell.

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Create `.env` only if it does not already exist. Keep machine-specific paths and overrides in that local file. The main `uv.lock` defines the reproducible Windows environment for detection, EasyOCR, reporting, and development tools.

### 2. Provision the local model and input files

| File or directory | Required contents |
| --- | --- |
| `models/anpr_model.pt` | Authorized custom-trained YOLO checkpoint with the `number_plate` class |
| `models/paddleocr/en_PP-OCRv5_mobile_rec_infer/` | Official English PaddleOCR recognition model (`inference.json`, `inference.pdiparams`, and `inference.yml`) |
| `models/easyocr/` | Optional English EasyOCR weights (`craft_mlt_25k.pth`, `english_g2.pth`) |
| `input/` | Your authorized local images and recordings |

Override paths in `.env` when using another local directory. The model weights, datasets, and private outputs are excluded from normal source distribution. Provision them separately before running model-dependent workflows.

The evaluated detector checkpoint has the SHA-256 digest below. Validate the checkpoint obtained through your authorized distribution channel before loading it.

```text
6258ff18ce310ece1fa405ceb83a2581079f659760983f537aa5af0864b9c2a3
```

### 3. Prepare PaddleOCR (default provider)

PaddleOCR uses a separate Python 3.11 environment to avoid conflicting OpenCV distributions. The following top-level versions were tested together on Windows.

```powershell
New-Item -ItemType Directory -Force .runtime | Out-Null
uv venv --python 3.11 .runtime/paddle-ocr
uv pip install --python .runtime/paddle-ocr/Scripts/python.exe paddleocr==3.3.2 paddlepaddle==3.2.2 paddlex==3.3.13 numpy==2.2.6 opencv-contrib-python==4.10.0.84 pydantic-settings==2.16.4
uv pip check --python .runtime/paddle-ocr/Scripts/python.exe
```

Extract the model files into the directory specified above. [Official PaddleOCR English recognition model](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/en_PP-OCRv5_mobile_rec_infer.tar)

The optional PaddleOCR environment is provisioned separately from `uv.lock`. Its direct package versions are pinned above. Record the resolved package list for deployments that require exact transitive dependency reproduction.

Set the following variables in the same PowerShell session for the PaddleOCR workflows. The launcher appends the main environment's packages for Torch, Ultralytics, and OpenPyXL after the PaddleOCR interpreter's packages, giving the isolated OpenCV distribution precedence.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PADDLE_PDX_CACHE_HOME = Join-Path (Resolve-Path .runtime).Path 'paddlex-cache'
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
$env:MPLCONFIGDIR = Join-Path (Resolve-Path .runtime).Path 'matplotlib'
$env:YOLO_CONFIG_DIR = Join-Path (Resolve-Path .runtime).Path 'ultralytics'
$env:ANPR_OCR_PROVIDER = 'paddleocr'
```

## Usage

Run the following commands from the repository root. Replace the example input filenames with your own local files.

### Image recognition and Excel export

```powershell
$env:ANPR_EXCEL_FILENAME = 'image_recognitions.xlsx'
.\.runtime\paddle-ocr\Scripts\python.exe -c "import runpy, sys; from pathlib import Path; sys.path.append(str(Path('.venv/Lib/site-packages').resolve(strict=True))); runpy.run_module('scripts.verify_registration', run_name='__main__', alter_sys=True)" "input/vehicle.jpg" --excel
```

Pass additional image paths to process a batch. Each image's detected plates produce registration decisions. The optional `--excel` flag writes the consolidated report to the configured output directory.

### Recorded video and Excel export

```powershell
$env:ANPR_EXCEL_FILENAME = 'video_recognitions.xlsx'
.\.runtime\paddle-ocr\Scripts\python.exe -c "import runpy, sys; from pathlib import Path; sys.path.append(str(Path('.venv/Lib/site-packages').resolve(strict=True))); runpy.run_module('scripts.verify_video', run_name='__main__', alter_sys=True)" "input/traffic.mp4" --sampling 3 --annotated --excel
```

`--sampling` selects every Nth source frame and accepts multiple values for controlled comparisons, such as `--sampling 1 3 5`. With multiple intervals and `--excel`, the script writes a separate workbook per interval. `--annotated` creates a private annotated MP4 for visual review, preserving decoded frame count and nominal frame rate.

### EasyOCR alternative

With locally provisioned EasyOCR weights, use the main environment directly.

```powershell
$env:ANPR_OCR_PROVIDER = 'easyocr'
$env:ANPR_EXCEL_FILENAME = 'easyocr_recognitions.xlsx'
.\.venv\Scripts\python.exe -m scripts.verify_registration "input/vehicle.jpg" --excel
```

The same provider selection works with `scripts.verify_video`. A provider initialization or inference failure is surfaced explicitly. EasyOCR also supports the `easyocr_crop` recognition-only mode for comparison.

### Export previously processed results

Use the image verification run directory and individual video source directories printed or created by the earlier commands. This operation uses the main environment and requires only the existing decision artifacts.

```powershell
$imageRun = 'output/registration_evaluation/verification_<run-id>'
$videoSource = 'output/video_verification/run_<run-id>/traffic_sample_3'
.\.venv\Scripts\python.exe -m scripts.verify_export --image-run $imageRun --video-source $videoSource
```

Replace both directory placeholders with actual run directories. Supply multiple `--image-run` and `--video-source` arguments for mixed or batched reporting. By default, the export-only verifier creates a unique directory under `output/export_verification/` and reopens the workbook to reconcile its records. Use `--output` for an explicit workbook path. The `--legacy-model`, `--legacy-confidence`, and `--legacy-resolution` options can supply independently verified configuration metadata for historical artifacts.

## Configuration

All runtime options are validated by [`Settings`](src/anpr/core/config.py). Copy [`.env.example`](.env.example) to `.env` and change only the settings needed for your environment. Process environment variables take precedence over `.env`. Relative paths are resolved from the working directory when used.

| Setting | Default | Description |
| --- | --- | --- |
| `ANPR_MODEL_PATH` | `models/anpr_model.pt` | Trusted detector checkpoint |
| `ANPR_INFERENCE_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, or `cuda:N` |
| `ANPR_DETECTION_CONFIDENCE` | `0.25` | Detection confidence threshold |
| `ANPR_DETECTION_IOU_THRESHOLD` | `0.45` | Detector NMS IoU threshold |
| `ANPR_INPUT_IMAGE_SIZE` | `640` | Detector inference resolution |
| `ANPR_OCR_PROVIDER` | `paddleocr` | Recognition adapter |
| `ANPR_OCR_DEVICE` | `cpu` | OCR execution device |
| `ANPR_PLATE_CROP_PADDING` | `0.05` | Initial padding fraction per side |
| `ANPR_REGISTRATION_MINIMUM_CONFIDENCE` | `0.95` | Corroboration confidence threshold |
| `ANPR_REGISTRATION_AUTOMATIC_ACCEPTANCE` | `false` | Opt-in acceptance policy |
| `ANPR_FRAME_SAMPLING_INTERVAL` | `1` | Process every Nth video frame |
| `ANPR_TRACKING_IOU_THRESHOLD` | `0.30` | Minimum IoU for track association |
| `ANPR_TRACKING_MAX_GAP_SECONDS` | `0.75` | Track expiration gap in source time |
| `ANPR_TRACK_OBSERVATION_HISTORY` | `24` | Bounded recent observation history |
| `ANPR_TRACK_CONSENSUS_STRATEGY` | `majority` | `majority`, `weighted`, or `best_frame` |
| `ANPR_DUPLICATE_SUPPRESSION_WINDOW_SECONDS` | `5.0` | Fragmented-track suppression window |
| `ANPR_OUTPUT_DIR` | `output` | Output root directory |
| `ANPR_EXCEL_FILENAME` | `recognitions.xlsx` | Workbook filename |
| `ANPR_EXCEL_OVERWRITE` | `false` | Intentional workbook replacement |

The complete setting list includes OCR model locations, registration prefix policy, retry padding, fallback frame gap, tracking capacity, and log level. The primary image/video workflows use registration-specific settings. The separate recognition diagnostic utilizes the OCR preprocessing settings.

## Outputs and interpretation

| Output | Location / contents |
| --- | --- |
| Image decisions | `output/registration_evaluation/verification_<run-id>/decisions.jsonl` and `summary.json` |
| Video decisions | `output/video_verification/run_<run-id>/<source>_sample_<N>/frames.jsonl`, `tracks.jsonl`, `consolidated.jsonl`, and `summary.json` |
| Annotated recording | Optional `annotated.mp4` within a video source directory |
| Excel report | `ANPR_OUTPUT_DIR/ANPR_EXCEL_FILENAME`, or a unique export-verification directory |

Excel reports contain three worksheets.

- **Recognitions** — one row per image detection or unsuppressed finalized video track, including the explicit decision.
- **Manual Review** — all unaccepted outcomes, raw OCR evidence, normalized candidates, suggested corrections, and available review reasons.
- **Processing Summary** — recorded file, frame, detection, OCR, consolidation, decision and timing metrics.

Registration fields are stored as literal text, confidence fields as percentages, video timestamps as elapsed seconds, and processing timestamps as UTC. Unavailable or inapplicable values are blank. Existing workbooks are protected by default. Use a unique filename for a new report or explicitly configure overwrite.

Registration validation covers supported Indian state and Bharat Series structures. Its output is a format plausibility assessment. Confirming assignment or ownership requires authoritative records. Character substitutions remain review suggestions, and accepted events require corroborated evidence and explicit opt-in. See the [decision policy](ARCHITECTURE.md#6-recognition-and-decision-policy).

## Repository layout

```text
src/anpr/
    domain/             Entities, geometry, registration policies
    application/        Interfaces, recognition, tracking, consensus, reporting
    infrastructure/     OpenCV, YOLO, OCR, device and Excel adapters
    core/               Configuration, paths and structured logging
scripts/                Verification, evaluation and artifact export commands
tests/                  Unit and integration tests
Dataset/                Optional local dataset preparation and evaluation utilities
AGENTS.md               Engineering and contribution guidelines
ARCHITECTURE.md         End-to-end system architecture
pyproject.toml          Dependencies and quality-tool configuration
uv.lock                 Locked Windows dependencies
.env.example            Configuration reference
```

## Development and verification

Run the routine checks using the main environment. These commands exercise the model-independent tests, including locally generated media and workbook fixtures.

```powershell
uv run --locked pytest -m "not integration" --cov=anpr --cov-report=term-missing
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv lock --check
```

For an optional real-model check using provisioned weights and an image with a visible plate, run the following.

```powershell
$env:ANPR_RUN_MODEL_SMOKE = '1'
$env:ANPR_RUN_OCR_SMOKE = '1'
$env:ANPR_TEST_IMAGE = (Resolve-Path 'input/vehicle.jpg').Path
uv run --locked pytest -m integration
```

The integration suite exercises the actual detector and EasyOCR with local inputs. The PaddleOCR path is verified through the image and video commands using its isolated interpreter. The `Dataset/` utilities support optional dataset preparation and offline evaluation. See [Dataset/README.md](Dataset/README.md) for the supplied preparation workflow and data provenance.

### Recorded evaluation results

| Measurement | Observed result |
| --- | --- |
| Detection on 599 labelled images, confidence 0.25, IoU match ≥ 0.50 | 560 true positives, 19 false positives, 39 false negatives, F1 0.9508 |
| Final image recognition on those 599 references | 274 exact observed registrations (45.74%), character error rate 18.32% |
| Recorded repeat fixture, full-frame sampling | 50 exact reads over 200 source frames, one consolidated review outcome |
| Full test suite with model smoke checks | 356 passed, 94% total coverage |
| Synthetic Excel export benchmark | 10,000 recognition rows in 14.68 s |

These are local measurements on the evaluated input collection. Training-set independence and recognition accuracy on labelled CCTV recordings remain unverified. On the tested hardware and settings, distant plates produced limited detections, and automatic acceptance remains disabled. Detailed metric definitions and limitations are in [ARCHITECTURE.md](ARCHITECTURE.md#10-verification-and-known-limitations).

## Data handling and repository review

Process only authorized media and load checkpoints from trusted sources. Registration text, raw OCR data and annotations are private outputs, and ordinary application logs use operational counts and timings. Workbook text is serialized literally, temporary workbook files are finalized safely, and output replacement is explicitly configurable.

Keep `.env`, model weights, virtual environments, local datasets and generated artifacts outside source control. The repository's ignore files cover these local asset locations. Review the files selected for publication for private media, registration data and secrets, including any files previously tracked. Include source code, tests, documentation, `.env.example`, `pyproject.toml`, and `uv.lock` in the handoff.

Engineering standards and development authorization are documented in [AGENTS.md](AGENTS.md).
