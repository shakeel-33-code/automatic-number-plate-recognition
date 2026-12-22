# ANPR architecture

The application is a local modular monolith for supervised review of images and recorded video. Excel is the report store. The CLI composes one detector and one OCR provider per run, then processes each selected source in order.

## Dependencies and ownership

```mermaid
flowchart TB
    CLI["CLI and run lifecycle"] --> BOOT["bootstrap.py composition root"]
    CLI --> DIAG["doctor.py readiness checks"]
    CLI --> APP["Application workflows and protocols"]
    CLI --> INF["Media discovery and source adapter"]
    BOOT --> APP
    BOOT --> INF
    BOOT --> CORE["Settings, paths, structured logging"]
    INF --> APP
    INF --> DOMAIN["Domain entities, geometry and registration rules"]
    INF --> CORE
    DIAG --> CORE
    CORE --> APP
    CORE --> DOMAIN
    APP --> DOMAIN
```

The arrows show imports and composition dependencies. The domain uses standard-library types. The application handles NumPy image contracts and stays independent of OpenCV, Ultralytics, OCR libraries, OpenPyXL, and Typer. Configuration refers to application policy values. The composition root selects concrete adapters and injects them into application workflows.

| Boundary | Responsibility |
| --- | --- |
| CLI and run lifecycle | Validate configuration, discover supported paths, report progress, produce native exit status, and publish JSON. [CLI](src/anpr/cli.py) · [Run lifecycle](src/anpr/run.py) |
| Domain | Immutable detections and frame metadata, half-open pixel geometry, registration normalization and format rules. [Models](src/anpr/domain/models.py) · [Registration rules](src/anpr/domain/registration.py) |
| Application | Crop/retry policy, video tracking and consensus, batch outcomes, and report projection. [Application types and protocols](src/anpr/application/interfaces/) |
| Infrastructure | Decode source media, load models, manage provider lifecycles and IPC, produce private visualization, and serialize Excel. [Adapters](src/anpr/infrastructure/) |

### SOLID in the implementation

| Principle | Illustration |
| --- | --- |
| Single Responsibility | `RegistrationRecognitionService` orchestrates OCR attempts and `RecognitionDecisionPolicy` interprets evidence. [Service](src/anpr/application/registration_recognition.py) · [Policy](src/anpr/application/registration_decision.py) |
| Open/Closed | The composition root can select EasyOCR or isolated PaddleOCR through `PlateRecognizer`. The crop and decision policy stays provider-independent. [Composition](src/anpr/bootstrap.py) · [Vision contracts](src/anpr/application/interfaces/vision.py) |
| Liskov Substitution | Providers accept nonempty uint8 BGR or grayscale crops, preserve source pixels, and return `OCRResult` or `None`. Operational errors use typed exceptions. [Vision contracts](src/anpr/application/interfaces/vision.py) |
| Interface Segregation | `FrameSource`, `PlateDetector`, `PlateRecognizer`, `ImagePreprocessor`, and `ReportExporter` expose focused contracts. [Media](src/anpr/application/interfaces/media.py) · [Vision](src/anpr/application/interfaces/vision.py) · [Export](src/anpr/application/interfaces/export.py) |
| Dependency Inversion | `VideoProcessor` receives a detector, recognition service, and tracker factory. `BatchProcessor` receives a source context and exporter callable or protocol. [Video service](src/anpr/application/video_processing.py) · [Batch service](src/anpr/application/batch.py) |

## Image and video flow

```mermaid
flowchart TD
    INPUT["Validated local input"] --> MEDIA["OpenCVFrameSource"]
    MEDIA --> KIND{"Source type"}
    KIND -->|Image| IMAGE["ImageProcessor: one BGR image"]
    KIND -->|Video| VIDEO["VideoProcessor: sampled BGR frames"]
    IMAGE --> IDET["YOLO detection"]
    VIDEO --> VDET["YOLO detection"]
    VDET --> TRACK["Source-local IoU association"]
    IDET --> OCR["Original-resolution crop and OCR"]
    TRACK --> OCR
    OCR --> RULES["Normalize and evaluate registration format"]
    RULES --> RETRY{"Distinct crop retry indicated?"}
    RETRY -->|Yes| ALT["Alternative crop and one more OCR call"]
    RETRY -->|No| DECISION["Recognition decision"]
    ALT --> DECISION
    DECISION --> SCOPE{"Source type"}
    SCOPE -->|Image| IROWS["Bounded rows for the current image"]
    SCOPE -->|Video| CONS["Track history, consensus, deduplication"]
    CONS --> SPOOL["Finalized rows in a source spool"]
    IROWS --> EXPORT["Batch streams committed records to Excel"]
    SPOOL --> EXPORT
    EXPORT --> XLSX["Atomic workbook publication"]
    XLSX --> JSON["Run lifecycle writes summary.json"]
```

### Inference and decisions

- `YOLOPlateDetector` runs one-class inference with confidence 0.25, NMS IoU 0.45, and sizing at 640 pixels by default. It projects detections into original-frame zero-based half-open pixel boxes. `auto` resolves CUDA when available, otherwise CPU. [YOLO adapter](src/anpr/infrastructure/detection/yolo.py)
- The default OCR path slices a native-resolution crop with 5% padding per side. Weak or unsupported evidence can trigger one distinct crop with 8% horizontal and 3% vertical padding. Image enhancement such as CLAHE belongs to the separate diagnostic workflow. [Crop service](src/anpr/application/registration_recognition.py) · [Diagnostic enhancement](src/anpr/application/recognition.py)
- `IsolatedPaddleRecognizer` starts the locked CPU interpreter in isolated mode and imports ANPR by package file. PaddleOCR, NumPy, and OpenCV resolve inside the worker environment even when the main application is installed as a wheel. One run-owned I/O thread exchanges crop bytes and bounded replies with request IDs. Startup and request deadlines default to 60 and 30 seconds. [Worker adapter](src/anpr/infrastructure/recognition/isolated.py)
- Registration rules normalize text and assess India-specific structural formats. Suggested corrections require human review. Supported structure and high confidence describe evidence. Verified issuance or vehicle identity requires external validation. Automatic acceptance defaults to false. [Decision policy](src/anpr/application/registration_decision.py)

### Video and reporting

`OpenCVFrameSource` decodes frames in source order and selects frames `1, 1+N, ...`. Frame numbers remain one-based. Timestamps are seconds from the start of the source, with an FPS fallback where available. A decoder shortfall against an advisory frame count appears as `decode_end`. [Media source](src/anpr/infrastructure/media/opencv.py)

`IoUPlateTracker` associates detections to live source-local tracks with deterministic greedy matching. It expires tracks using media time, or frame distance when time is unavailable. Consensus ranks supported candidates across distinct frames and retains a bounded history. At finalization, the duplicate suppressor can consolidate non-overlapping fragments of the same candidate within a source-local five-second window. [Tracking](src/anpr/application/tracking.py) · [Consensus](src/anpr/application/consensus.py) · [Deduplication](src/anpr/application/deduplication.py)

Images hold their current report rows in memory. Videos spool finalized rows to disk. `BatchProcessor` consumes each completed source once through `ReportExporter`. `ExcelResultExporter` uses write-only worksheets, reconciles row totals, stores external strings as literal text, and atomically publishes the workbook. Optional visual artifacts stage per source. [Source adapter](src/anpr/infrastructure/local_source.py) · [Workbook adapter](src/anpr/infrastructure/exporting/excel.py)

## Recovery and operator semantics

| Case | Behavior |
| --- | --- |
| Corrupt or inaccessible media | Report the source error and continue with valid files when possible. |
| PaddleOCR death, timed-out IPC, or malformed reply | Quarantine the worker, terminate and wait for its Windows process tree when necessary, and stop further OCR work. Publish completed source rows when possible. |
| Ctrl+C | Cancel through the CLI. Interrupting source processing can preserve previously completed rows. |
| Workbook finalization error | Preserve any prior destination. Leave the new run's artifact and worksheet serial ranges empty. |
| Traceability | `selected_inputs` counts resolved eligible paths. `attempted_inputs` counts sources whose processing began. `successful_inputs` counts fully processed sources. `failed_inputs` and `skipped_inputs` explain incomplete work. |

## Operating evidence and limits

The Windows x86-64 setup used Python 3.11, an RTX 3050 Laptop GPU with 4 GiB VRAM, and CPU PaddleOCR. The 599-photo development evaluation yielded 95.08% detection F1 at IoU ≥ 0.50 and 276 exact observed reads (46.08%). The 20 min 48 s soak processed 4,193 repeated images and seven recordings, recovered from two corrupt files, and reconciled 4,058 Excel rows. Device memory returned to zero in the post-run sample and no observed subprocesses remained.

Input variety and detector training provenance limit generalization. The local traffic clips lack independent registration labels. IoU-only association can fragment when plates are small, occluded, or sparsely sampled. Current annotation writes constant-rate video without audio. Worker deadlines cover PaddleOCR startup and crop requests. Native media/GPU hangs and abrupt machine loss need separate containment. The application targets supervised offline review.

[Setup and CLI](README.md) · [Demonstration](docs/DEMO.md) · [Technical walkthrough](docs/TECHNICAL_WALKTHROUGH.md)
