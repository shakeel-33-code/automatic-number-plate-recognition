# ANPR architecture

The application is a local modular monolith for supervised review of images and recorded video. Excel is the report store. The CLI and Streamlit workspace share a run lifecycle that composes one detector and one OCR provider per run, then processes each selected source in order.

## Dependencies and ownership

```mermaid
flowchart TB
    WEB["Streamlit web workspace"] --> RUN["Shared run lifecycle"]
    CLI["CLI"] --> RUN
    RUN --> BOOT["bootstrap.py composition root"]
    CLI --> DIAG["doctor.py readiness checks"]
    RUN --> APP["Application workflows and protocols"]
    RUN --> INF["Media discovery and source adapter"]
    WEB --> INF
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
| Web presentation | Stage bounded uploads, own session storage, invoke the shared run lifecycle, render published workbook rows and provide downloads. [Web workspace](src/anpr/web/) |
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

## Local web workspace

```mermaid
flowchart LR
    U["Upload images, videos or ZIP"] --> S["Validate and stage private media"]
    S --> R["execute_run · shared with CLI"]
    R --> B["Existing ANPR pipeline"]
    B --> X["Excel and JSON"]
    B --> A["Optional annotations and crops"]
    X --> V["Filter results and download report"]
    A --> V
```

`uploads.py` validates filenames, archive metadata, image content and the first video frame before a run. Each staged file uses a unique ordinal directory. `session.py` owns temporary directories and serializes processing across browser sessions in one server process. The shared `execute_run` function manages the detector, persistent OCR worker, reporting and progress. `results.py` reads the two recognition worksheets in serial order and retains only the requested page. The browser downloads the published workbook directly. Video previews transcode the first 30 seconds into bounded VP8 WebM files.

Streamlit binds to localhost and enables XSRF protection. Session reset or replacement cleans owned uploads and artifacts. Disconnected sessions expire through Streamlit session storage. A later session can reclaim expired workspaces from terminated server processes. Streamlit buffers uploaded files before the application stages them, so the web interface uses explicit size and count limits. Keep the service on a trusted machine and avoid running independent CLI or server processes simultaneously on the same GPU.

## Image and video flow

```mermaid
flowchart TD
    INPUT["Validated local input"] --> MEDIA["OpenCVFrameSource"]
    MEDIA --> KIND{"Source type"}
    KIND -->|Image| IMAGE["ImageProcessor: one BGR image"]
    KIND -->|Video| VIDEO["VideoProcessor: sampled BGR frames"]
    IMAGE --> IDET["YOLO detection and optional smaller-scale retry"]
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
    SCOPE -->|Video| CONS["Lifetime track evidence and bounded history"]
    CONS --> VISIT["Evidence-aware visit consolidation"]
    VISIT --> SPOOL["Finalized visit rows in a source spool"]
    IROWS --> EXPORT["Batch streams committed records to Excel"]
    SPOOL --> EXPORT
    EXPORT --> XLSX["Atomic workbook publication"]
    EXPORT --> RECORDS["Temporary JSON recognition spool"]
    XLSX --> JSON["Run lifecycle writes summary.json"]
    RECORDS --> JSON
```

### Inference and decisions

- `YOLOPlateDetector` runs one-class inference with confidence 0.25, NMS IoU 0.45, and sizing at 640 pixels by default. It projects detections into original-frame zero-based half-open pixel boxes. `auto` resolves CUDA when available, otherwise CPU. [YOLO adapter](src/anpr/infrastructure/detection/yolo.py)
- `ImageProcessor` can invoke one injected smaller-scale detection retry when the primary still-image pass returns no boxes. The default retry uses the loaded YOLO model at 192 pixels and confidence 0.50 or the configured primary confidence if higher. Both passes return original-frame coordinates. Video uses the primary detector and existing tracking policy. [Image processing](src/anpr/application/image_processing.py)
- The default OCR path slices a native-resolution crop with 5% padding per side. Weak or unsupported evidence can trigger one distinct crop with 8% horizontal and 3% vertical padding. Image enhancement such as CLAHE belongs to the separate diagnostic workflow. [Crop service](src/anpr/application/registration_recognition.py) · [Diagnostic enhancement](src/anpr/application/recognition.py)
- `IsolatedPaddleRecognizer` starts the locked CPU interpreter in isolated mode and imports ANPR by package file. PaddleOCR, NumPy, and OpenCV resolve inside the worker environment even when the main application is installed as a wheel. One run-owned I/O thread exchanges crop bytes and bounded replies with request IDs. Startup and request deadlines default to 60 and 30 seconds. [Worker adapter](src/anpr/infrastructure/recognition/isolated.py)
- Registration rules normalize text and assess India-specific structural formats. Suggested corrections require human review. Supported structure and high confidence describe evidence. Verified issuance or vehicle identity requires external validation. Automatic acceptance defaults to false. [Decision policy](src/anpr/application/registration_decision.py)

### Video and reporting

`OpenCVFrameSource` decodes frames in source order and selects frames `1, 1+N, ...`. Frame numbers remain one-based. Timestamps are seconds from the start of the source, with an FPS fallback where available. A completed decode with fewer or more frames than the container's advisory count produces a warning. Confirmed decoder errors still fail the source. [Media source](src/anpr/infrastructure/media/opencv.py)

`IoUPlateTracker` associates detections through deterministic greedy matching and expires tracks by media time, with a frame-distance fallback. A track has a recent diagnostic deque and separate lifetime vote summaries for up to 32 supported candidates. The summaries retain support, weights, and representative observations without retaining pixels. If the cap is reached, weaker candidates can be evicted and a persistent conflict flag keeps the outcome in review. [Tracking](src/anpr/application/tracking.py) · [Consensus](src/anpr/application/consensus.py)

The duplicate suppressor buffers up to 2,048 finalized visits. It can merge disjoint, uncontested matching fragments of the same source within the five-second window. The visit keeps the earliest track ID, the full observed time span, combined frame support, and the strongest representative. Overlap, ambiguous matches, incompatible outcomes, or missing timestamps keep rows separate. A pending visit is released when active and future tracks can no longer join it, when the buffer reaches capacity, or at end of source. [Deduplication](src/anpr/application/deduplication.py)

Images hold their current report rows in memory. Videos spool finalized rows to disk. `BatchProcessor` consumes each completed source once through `ReportExporter`. `ExcelResultExporter` uses write-only worksheets, reconciles row totals, stores external strings as literal text, and atomically publishes the workbook. A streaming exporter decorator captures the same consolidated records and serial numbers in a temporary JSON spool. The run lifecycle publishes them as the `recognitions` array in `summary.json` after workbook publication. Optional visual artifacts stage per source. [Source adapter](src/anpr/infrastructure/local_source.py) · [Workbook adapter](src/anpr/infrastructure/exporting/excel.py) · [JSON records](src/anpr/infrastructure/exporting/json_records.py)

## Recovery and operator semantics

| Case | Behavior |
| --- | --- |
| Corrupt or inaccessible media | Report the source error and continue with valid files when possible. |
| Advisory video count differs from decoded frames | Keep the completed source, write a CLI warning to stderr, and record both counts in JSON and Excel. |
| PaddleOCR death, timed-out IPC, or malformed reply | Quarantine the worker, terminate and wait for its Windows process tree when necessary, and stop further OCR work. Publish completed source rows when possible. |
| Ctrl+C | Cancel through the CLI. Interrupting source processing can preserve previously completed rows. |
| Workbook finalization error | Preserve any prior destination. Leave the new run's artifact and worksheet serial ranges empty. |
| Traceability | **Source ID** identifies a normalized, resolved path in both workbook data sheets and JSON. Moving a file changes its ID. `selected_inputs`, `attempted_inputs`, `successful_inputs`, `failed_inputs`, and `skipped_inputs` describe run completion. |

## Operating evidence and limits

The Windows x86-64 setup used Python 3.11, an RTX 3050 Laptop GPU with 4 GiB VRAM, and CPU PaddleOCR. The 599-photo development evaluation yielded 95.08% detection F1 at IoU ≥ 0.50 and 276 exact observed reads (46.08%). The 20 min 48 s soak processed 4,193 repeated images and seven recordings, recovered from two corrupt files, and reconciled 4,058 Excel rows. Device memory returned to zero in the post-run sample and no observed subprocesses remained.

Input variety and detector training provenance limit generalization. The local traffic clips lack independent registration labels. IoU-only association can fragment when plates are small, occluded, or sparsely sampled. Current annotation writes constant-rate video without audio. Worker deadlines cover PaddleOCR startup and crop requests. Native media/GPU hangs and abrupt machine loss need separate containment. The application targets supervised offline review.

[Setup and CLI](README.md) · [Demonstration](docs/DEMO.md) · [Technical walkthrough](docs/TECHNICAL_WALKTHROUGH.md)
