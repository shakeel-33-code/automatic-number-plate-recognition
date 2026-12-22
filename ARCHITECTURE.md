# Automatic Number Plate Recognition — System Architecture

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [End-to-end system view](#2-end-to-end-system-view)
3. [Software architecture and dependencies](#3-software-architecture-and-dependencies)
4. [Component contracts and data model](#4-component-contracts-and-data-model)
5. [Media ingestion and detection](#5-media-ingestion-and-detection)
6. [Recognition and decision policy](#6-recognition-and-decision-policy)
7. [Recorded video pipeline](#7-recorded-video-pipeline)
8. [Reporting pipeline and stored artifacts](#8-reporting-pipeline-and-stored-artifacts)
9. [Configuration, reliability and operational controls](#9-configuration-reliability-and-operational-controls)
10. [Verification and known limitations](#10-verification-and-known-limitations)
11. [Repository handoff and extension points](#11-repository-handoff-and-extension-points)

## 1. Purpose and scope

The application processes vehicle photographs and recorded CCTV video locally on Windows. Its purpose is to detect number plates, recognize their text, evaluate registration-format plausibility, consolidate repeated video observations, and produce auditable recognition reports for review.

The architecture is a modular monolith organized around Clean Architecture principles. Detection and OCR are replaceable providers. Domain rules and application workflows operate on explicit contracts. Execution currently uses the verification entry points in `scripts/` as composition roots. The unified production CLI is the next integration boundary.

Primary engineering objectives are correctness, bounded video-processing memory, traceable recognition decisions, reproducible dependencies, explicit failure handling, and protection of sensitive media and registration data.

## 2. End-to-end system view

```mermaid
flowchart TD
    Input[Authorized local image or video] --> Media[OpenCV media decoding]
    Media --> Kind{Source type}
    Kind -->|Image| ImageFrame[Original BGR image]
    Kind -->|Video| Sampling[Sampled original BGR frames]
    ImageFrame --> Detector[YOLO plate detection]
    Sampling --> Detector
    Detector --> Association{Video source?}
    Association -->|Yes| Tracking[IoU plate tracking]
    Association -->|Image| Crop[Validated original-resolution plate crop]
    Tracking --> Crop
    Crop --> Recognizer[PaddleOCR or EasyOCR]
    Recognizer --> Assess[Normalize and validate registration]
    Assess --> Retry{Distinct retry required?}
    Retry -->|Yes| Refine[Alternative crop and one OCR retry]
    Retry -->|No| Decision[Recognition decision]
    Refine --> Decision
    Decision --> OutputType{Source type}
    OutputType -->|Image| ImageRecord[Image decision]
    OutputType -->|Video| History[Bounded per-track observations]
    History --> Consensus[Temporal consensus]
    Consensus --> Suppression[Finalize track and suppress fragments]
    ImageRecord --> PrivateResults[Private JSONL decisions and run statistics]
    Suppression --> PrivateResults
    PrivateResults --> ReportProjection[ReportRecord and ProcessingSummary]
    ReportProjection --> Excel[ExcelResultExporter]
    Excel --> Workbook[Recognitions / Manual Review / Processing Summary]
    ImageRecord -. Accepted only .-> Event[PlateEvent]
    Suppression -. Accepted and unsuppressed .-> Event
```

Each detection is expressed in the original frame's coordinate space. Recognition evaluates observed text and preserves uncertainty. Video observations are associated by geometry before OCR, then consolidated by track. `PlateEvent` represents an accepted registration. Reporting supports every finalized disposition, including review-required, rejected, and unreadable results.

## 3. Software architecture and dependencies

```mermaid
flowchart TB
    Entry[Entry points: scripts/] --> Core[Core: Settings, paths, logging]
    Entry --> App[Application: workflows and contracts]
    Entry --> Infra[Infrastructure: concrete adapters]
    Entry --> Domain
    Core --> App
    Core --> Domain[Domain: entities and deterministic rules]
    Infra --> App
    Infra --> Core
    Infra --> Domain
    App --> Domain
```

Arrows represent dependency direction. The domain uses Python standard-library types. The application uses domain entities, focused provider protocols, and NumPy at its image boundary. Concrete model libraries, OpenCV media operations, and OpenPyXL are isolated in infrastructure. Core configuration references application and domain policy values. Entry points configure logging, load settings, construct adapters, and inject dependencies.

| Layer | Main responsibility | Representative files |
| --- | --- | --- |
| Domain | Valid states, immutable detections, OCR results, frame metadata, events, box geometry, and registration rules | [`models.py`](src/anpr/domain/models.py), [`geometry.py`](src/anpr/domain/geometry.py), [`registration.py`](src/anpr/domain/registration.py) |
| Application | Recognition orchestration, association, consensus, duplicate policy, reporting projections, and provider contracts | [`registration_recognition.py`](src/anpr/application/registration_recognition.py), [`registration_decision.py`](src/anpr/application/registration_decision.py), [`video_processing.py`](src/anpr/application/video_processing.py), [`reporting.py`](src/anpr/application/reporting.py) |
| Infrastructure | Local media and model providers, preprocessing, device resolution, and workbook serialization | [`opencv.py`](src/anpr/infrastructure/media/opencv.py), [`yolo.py`](src/anpr/infrastructure/detection/yolo.py), [`recognition/`](src/anpr/infrastructure/recognition/), [`excel.py`](src/anpr/infrastructure/exporting/excel.py) |
| Core | Validated configuration, filename policy, structured logging | [`config.py`](src/anpr/core/config.py), [`paths.py`](src/anpr/core/paths.py), [`logging.py`](src/anpr/core/logging.py) |
| Composition and evaluation | Assemble workflows, manage runs, write private diagnostics, and evaluate measured outputs | [`scripts/`](scripts/), [`tests/`](tests/) |

### SOLID implementation

| Principle | Architectural application |
| --- | --- |
| Single Responsibility | Media decoding, detection, recognition, normalization, decision policy, tracking, consensus, suppression, and output serialization have distinct responsibilities. |
| Open/Closed | Recognition and detection adapters can be extended through their contracts. Tracking and reporting have explicit replacement boundaries. |
| Liskov Substitution | EasyOCR and PaddleOCR produce the same `OCRResult` contract. Valid empty responses, failures, and resource ownership have documented semantics. |
| Interface Segregation | `FrameSource`, `PlateDetector`, `PlateRecognizer`, `ImagePreprocessor`, `PlateTracker`, `ResultExporter`, and `ReportExporter` express focused consumer needs. |
| Dependency Inversion | Registration and video services depend on injected interfaces and policies. The composition roots select provider implementations and settings. |

Strategy selection is implemented through `ConsensusPolicy`. Model and file adapters translate provider-specific values into application contracts. Composition is used for orchestration, and deterministic domain rules use ordinary functions.

## 4. Component contracts and data model

| Contract / model | Input and output semantics |
| --- | --- |
| `FrameSource.open(path)` | Context-managed iterator of `Frame` values. A readable image yields one frame. A video yields selected frames in source order. The source owns and releases decoder resources. |
| `Frame`, `ImageArray` | The application boundary uses nonempty `uint8` BGR frame arrays. Plate recognition also accepts grayscale crops. `FrameMetadata` carries source identity and applicable timing. |
| `PlateDetector.detect(image)` | Returns a sequence of `Detection` records. An empty sequence means a successful inference with zero plates. Invalid inputs or operational failures raise typed exceptions. |
| `BoundingBox`, `Detection` | Zero-based, half-open original-frame pixel bounds `[x1, x2) × [y1, y2)`, with positive width and height and finite detection confidence in `[0, 1]`. |
| `PlateRecognizer.recognize(crop)` | Returns `OCRResult(raw_text, confidence)` or `None` for an unreadable crop. Recognition failures raise exceptions. |
| `RegistrationAttempt`, `RegistrationDecision` | Preserve raw OCR results, normalized candidates, format validation, both available attempts, the selected observation, decision status, reason codes, and review suggestions. |
| `PlateTracker.update(metadata, detections)` | Produces deterministic, one-to-one source-local track assignments and expired track IDs. `finish()` returns remaining active IDs. |
| `TrackObservation`, `TrackConsensus` | Associate one observed registration decision with a detection and independent frame metadata. Consensus retains support, competing candidates, reasons, and the representative observed result. |
| `AnalyzedFrame`, `FinalizedTrack` | `VideoProcessor` streams frame diagnostics and consolidated tracks. Tracks contain bounded evidence and optional duplicate provenance. |
| `PlateEvent` | Accepted registration with its detection, OCR confidence, source metadata, and timezone-aware UTC processing timestamp. |
| `ReportRecord`, `ProcessingSummary` | Immutable reporting projections and measured run facts. Unavailable or inapplicable values remain `None`. |
| `ResultExporter`, `ReportExporter` | Accepted-event export and decision-aware streaming export. A report consumes its records once, then obtains the final statistics from the summary callback. |

Image and crop pixels remain caller-owned. Domain event records contain no image arrays. Model adapters reuse the initialized provider and preserve the provided input pixels. Detection and OCR confidence values are provider scores, with no assumed statistical calibration across providers.

`FrameMetadata` uses the basename for source display, one-based video frame numbers, and elapsed seconds for video timestamps. Images use `None` for video-specific fields. The video processor additionally receives a source ID for source-scoped consolidation. Processing timestamps are UTC wall-clock observations, while processing latency is measured using a monotonic performance counter.

## 5. Media ingestion and detection

[`OpenCVFrameSource`](src/anpr/infrastructure/media/opencv.py) supports local JPG, JPEG, PNG, BMP, WEBP, TIF and TIFF images, and MP4, AVI, MOV, MKV, M4V and WEBM recordings, subject to available OpenCV codecs. The image verification entry points use the shared bounded `read_image()` decoder directly.

The default decoder limits are 64 MiB for an image file, 32 GiB for a video file, and 40 million decoded pixels per frame. Input validation verifies supported suffix, file existence and size, decoded array type, shape, and dimensions. The image decoder preserves the original image resolution. Video capture is closed on normal completion, failure, or context exit.

### Detector

[`YOLOPlateDetector`](src/anpr/infrastructure/detection/yolo.py) loads the authorized local `.pt` checkpoint once and verifies the detection task and exact class mapping `{0: "number_plate"}`. The supplied checkpoint is a custom YOLOv8l detector. Inference uses batch size one, PyTorch inference mode, configured image size and thresholds, and Ultralytics NMS. The default inference size is 640, detection confidence is 0.25, and NMS IoU is 0.45.

The adapter validates results against the original image shape. It converts coordinates to native integers by flooring the upper-left edges, ceiling the lower-right edges, and clipping to the frame boundary. Nonfinite values, wrong classes, and invalid or degenerate boxes are rejected. Only standardized `Detection` records cross the application boundary.

[`resolve_device()`](src/anpr/infrastructure/device.py) evaluates configured `auto`, `cpu`, `cuda`, and `cuda:N` requests. `auto` chooses the first available CUDA device and falls back to CPU when CUDA is unavailable. Explicit unavailable CUDA requests fail with `ModelInitializationError`.

## 6. Recognition and decision policy

The image and video workflows share [`RegistrationRecognitionService`](src/anpr/application/registration_recognition.py). The service is constructed from a `PlateRecognizer`, `RecognitionDecisionPolicy`, crop padding, and optional `CropPadding` refinement parameters.

```mermaid
sequenceDiagram
    participant P as RegistrationRecognitionService
    participant O as PlateRecognizer
    participant D as RecognitionDecisionPolicy
    P->>P: Extract clipped original crop
    P->>O: recognize(crop)
    O-->>P: OCRResult or None
    P->>D: assess OCR and check refinement gate
    D-->>P: Normalized attempt and validation
    opt Missing or unsupported primary read, or opt-in corroboration
        P->>P: Extract distinct alternative crop
        P->>O: recognize(refined crop)
        O-->>P: OCRResult or None
        P->>D: assess retry
    end
    P->>D: decide(primary, retry)
    D-->>P: RegistrationDecision
    P-->>P: Return outcome and per-attempt timings
```

The initial crop expands the detector box by 5% per side and clips against the original frame. The default retry uses 8% horizontal and 3% vertical padding. A retry is bounded to one distinct crop and occurs when the primary read is missing, invalid or unsupported. Explicit opt-in acceptance also requests corroboration. A supported primary read is preserved when other observations disagree. A supported retry can provide a selected candidate if the primary attempt is invalid or unsupported.

### OCR providers and configuration

[`build_recognizer()`](src/anpr/infrastructure/recognition/factory.py) constructs the selected adapter once per run.

| Provider | Behavior |
| --- | --- |
| `paddleocr` | Default English `en_PP-OCRv5_mobile_rec` recognition-only predictor for localized plate crops, using CPU and local model files. |
| `easyocr` | English text-region detection and recognition, with geometry-based segment ordering, weighted segment confidence, and the uppercase Latin/digit allowlist. |
| `easyocr_crop` | EasyOCR recognition directly on localized crops for comparison. |

`PaddleOCRPlateRecognizer` operates in its isolated environment to avoid OpenCV package conflicts. The verification launcher runs in one interpreter with the main environment's site-packages appended for Torch, Ultralytics, and reporting. Model initialization occurs once per processing run. Dependency or provider failures are reported to the caller.

An additional diagnostic workflow uses [`PlateRecognitionService`](src/anpr/application/recognition.py) and [`OpenCVPlatePreprocessor`](src/anpr/infrastructure/preprocessing/opencv.py) through `ImagePreprocessor`. That workflow compares original crops against one configurable enhancement retry based on `ANPR_OCR_CONFIDENCE`. The primary registration and video workflows use the distinct crop refinement strategy described above.

### Registration rules and dispositions

Domain normalization folds ASCII and fullwidth Latin characters and digits, removes selected display separators, and handles isolated edge `IND` tokens when the remaining string has a supported registration shape. Raw OCR text remains available in each attempt. Unexpected characters remain available for assessment.

The configurable registration policy validates common Indian state-prefix structures with one or two office digits, zero to three series letters, and a nonzero serial of one to four digits. Bharat Series checks require two year digits, the `BH` marker, a serial between 0001 and 9999, and one or two series letters excluding I and O. Unknown prefixes, disabled schemes, and other plausible forms receive an unsupported assessment. The domain may suggest a bounded single-character substitution only for supported positional ambiguities in an invalid or unsupported read. Suggestions remain review evidence. Structural plausibility requires separate authoritative record verification to establish actual issuance or ownership. The implemented format rules use the following transport sources as their reference basis. [State registration notification](https://morth.gov.in/sites/default/files/notifications_document/SO_443E_to_444E.pdf#page=2), [Delhi Transport registration series](https://transport.delhi.gov.in/transport/vehicle-registration), [Bharat Series Gazette](https://morth.gov.in/sites/default/files/notifications_document/GSR%20594%28E%29%2026%20.08.2021%20BH%20series%20registration%20mark%20Rules_0.pdf#page=4).

| Decision | Meaning |
| --- | --- |
| `accepted` | Explicit opt-in policy is satisfied by supported, agreeing, uncorrected evidence at or above the required OCR confidence. A video additionally requires corroborating accepted frame decisions. |
| `review_required` | A candidate needs human assessment, whether due to default review-only mode, ambiguity, unsupported form, weak evidence, or insufficient corroboration. |
| `rejected` | Readable text failed applicable validation and no review-worthy correction or supported alternative was identified. |
| `unreadable` | There is no readable normalized observation. |

The configured registration confidence threshold is 0.95. Raising confidence alone does not promote a candidate. Image acceptance requires agreement between two distinct supported crop attempts, both meeting the threshold. Track acceptance additionally requires the consensus conditions described in Section 7. Default automatic acceptance is disabled. Review, rejected and unreadable outcomes remain available for reporting.

## 7. Recorded video pipeline

[`VideoProcessor`](src/anpr/application/video_processing.py) receives an initialized detector, shared registration service, tracker factory, consensus policy, history capacity, and duplicate-suppression window. It consumes an iterable of `Frame` values while the composition root manages the `FrameSource` context.

```mermaid
flowchart LR
    A[Decoded video] --> B[Sample frames]
    B --> C[Detect plates]
    C --> D[Associate track IDs]
    D --> E[Recognize and validate each detected plate]
    E --> F[Update bounded observation history]
    F --> G[Select current consensus]
    G --> H[Emit AnalyzedFrame]
    G --> I[Expire or flush track]
    I --> J[Select finalized consensus]
    J --> K[DuplicateSuppressor]
    K --> L[Emit FinalizedTrack]
```

### Frame sampling and time

The decoder advances through the source recording and samples frames `1, 1 + N, 1 + 2N, ...`. Source frame indices retain their original numbering. The preferred elapsed timestamp is the advancing decoder position relative to the first frame. If the decoder position fails to advance, a finite, plausible source FPS provides `(frame_number - 1) / FPS` when the result advances. With neither reliable source, the timestamp is unavailable.

The decoder records actual frame counts separately from container metadata. An early end relative to a positive reported count is identified explicitly. Tracking uses elapsed video time when both timestamps exist, otherwise the configured source-frame gap. Workload performance uses processing wall time, separately from nominal video FPS.

### Spatial association

[`IoUPlateTracker`](src/anpr/application/tracking.py) uses deterministic greedy one-to-one association between detections and the last box of active tracks. Eligible pairs are ranked by descending IoU and then track identifier and detector order. The default minimum association IoU is 0.30 and the maximum gap is 0.75 seconds, with a 30 source-frame fallback. Unmatched detections create monotonically increasing source-local track IDs. The configured active-track capacity is 128. Exceeding it raises an explicit processing error.

The tracker consumes every sampled frame, including frames with zero detections. Matched detections refresh track state. Stale tracks expire, while remaining tracks are flushed after successful iterator exhaustion. Every source is processed with fresh tracking and suppression state.

### Temporal consensus

[`ConsensusPolicy`](src/anpr/application/consensus.py) considers at most one selected supported read per source frame, using the last 24 track observations by default. Each candidate is a complete observed normalized string. Raw OCR attempts and candidate alternatives remain part of the observation evidence.

| Strategy | Ranking rule |
| --- | --- |
| `majority` (default) | Number of distinct supporting frames |
| `weighted` | Sum of OCR confidence multiplied by detection confidence across supporting observations |
| `best_frame` | Maximum single-frame OCR confidence multiplied by detection confidence |

Scores are ranking heuristics. Consensus retains the winning representative observation, supporting-frame counts and competing candidates. Ties receive a deterministic lexical display ordering, with a review-required decision. Conflict, insufficient support and low-confidence evidence also require review. Opt-in promotion requires at least the configured minimum number of distinct high-confidence supporting frames (default two), accepted frame-level decisions, and agreement. Representative detection and OCR confidences are preserved in the report or accepted event.

### Duplicate suppression

[`DuplicateSuppressor`](src/anpr/application/deduplication.py) handles finalized track fragments when the consensus has one unambiguous supported candidate. It keys the bounded recent cache by source ID, normalized registration, and decision status. A non-overlapping visit with the same key within five seconds of the preceding visit's last observation can reference the canonical earlier track through `duplicate_of`. The previous canonical ID is retained across short fragments. A gap beyond the configured window permits a new record.

Missing video timestamps preserve separate track records. Different sources, overlapping visits and conflicting candidates retain independent diagnostic evidence. The cache capacity is 2,048 entries, with oldest recently updated entries evicted at capacity. The exporter respects the existing `duplicate_of` flag. `FinalizedTrack.to_event()` produces an accepted event only for an unsuppressed accepted result.

## 8. Reporting pipeline and stored artifacts

The image and video verification entry points write incremental JSON Lines artifacts and measured processing summaries to unique local run directories. `--excel` invokes the reporting pipeline after successful source processing. The export-only entry point reuses recorded artifacts, enabling verification and revised reporting format without repeated inference.

| Artifact | Purpose |
| --- | --- |
| `decisions.jsonl` | Image source filename, detections, original and retry OCR decisions, processing time, and accepted event when available |
| `frames.jsonl` | Sampled video frame timing, current track observations and consensus diagnostics |
| `tracks.jsonl` | All finalized track records, including bounded history and suppression provenance |
| `consolidated.jsonl` | Unsuppressed finalized track results |
| `summary.json` | Recorded source counts, provider settings, model timings, outcomes, and latency measures appropriate to the workflow |
| `annotated.mp4` | Optional private video overlay showing sampled frame, track and decision evidence |

[`ArtifactReport`](scripts/export_artifacts.py) streams image decisions or video tracks from the recorded artifacts. It reconstructs typed application data, validates source summaries, projects each unsuppressed result into `ReportRecord`, and combines measured processing statistics. It never selects a new registration or changes the recorded disposition. `ReportRecord.from_event()` additionally supports accepted-only callers.

```python
report = ArtifactReport(image_runs, video_sources)
exporter = ExcelResultExporter(destination, overwrite=settings.excel_overwrite)
exporter.export_report(report.records(), report.summary)
```

The Excel adapter implements both reporting interfaces. The single-pass, write-only workbook contains `Recognitions`, `Manual Review`, and `Processing Summary`. The Recognitions sheet contains one row per image detection or unsuppressed finalized track. Manual Review contains every unaccepted outcome with its recognition serial, representative raw text, primary and retry text, normalized candidate, available suggestions and competing consensus candidates. Full frame-level evidence remains in the private source artifacts. Confidence fields retain numeric values and percentage formatting. Registration text is literal, and available processing datetimes are timezone-normalized to UTC for Excel.

Summary statistics use actual recorded measurements and counts. The aggregate suppressed count equals additional observations consolidated within tracks plus fragmented tracks suppressed. Where the counts are available, `detections − suppressed observations = consolidated outcomes`. The adapter verifies expected disposition totals against written rows before publishing the workbook. Older artifacts with missing UTC dates or timings produce blank cells for those fields. Detection and OCR latency averages are per actual call, and the combined video FPS calculation uses sampled frames divided by recorded processing duration when applicable.

The exporter writes a uniquely named temporary XLSX in the destination directory. The default policy publishes it without replacing existing reports, using an atomic no-clobber operation supported by the platform. Explicit overwrite uses atomic replacement where supported. The adapter closes workbook and archive resources, cleans worksheet spools and temporary output on failure, preserves upstream iterator exceptions, and raises `ExportError` for output failures. Excel's worksheet row limit and text-cell size limit are checked explicitly. Formula-like input is serialized as literal strings and XML-incompatible characters are escaped visibly.

## 9. Configuration, reliability and operational controls

[`Settings`](src/anpr/core/config.py) defines the validated configuration contract and `.env.example` is the complete setting reference. Each entry point obtains settings before constructing adapters. The primary defaults include the 640 input resolution, 0.25 detection threshold, 0.45 detector NMS IoU, automatic detector device selection, CPU PaddleOCR, 5% initial crop padding, review-only registration mode, majority consensus, source interval 1, a five-second duplicate window, and protected Excel filenames.

| Concern | Implemented behavior |
| --- | --- |
| Invalid input | Validate file access, supported formats, sizes, image shapes, coordinate bounds, and confidence domains at the boundary. |
| Model initialization | Validate local checkpoint or OCR model directory, device availability and provider construction. Invalid or unavailable configuration raises `ModelInitializationError`. |
| Detection / recognition | Empty results remain ordinary successful observations. Operational failures use `DetectionError` or `RecognitionError`. |
| Media lifecycle | Context-controlled decoder release, explicit frame-count discrepancy reporting and typed `MediaProcessingError` for decode failures. |
| Track capacity | Bound active tracks, retained observations per track, and recent duplicate state. Excess tracking capacity fails explicitly. |
| Output publication | Unique verification directories, source diagnostics, report reconciliation, temporary workbook cleanup and protected replacement policy. |
| Observability | Structured JSON logging in the `anpr` namespace, with UTC timestamps, device, initialization duration, dimensions, counts, latency and error context. |
| Privacy | Use authorized local media and trusted checkpoints. Keep registration strings and raw OCR evidence in private artifacts. Ordinary application status logs use operational information. |

The verification commands report errors and return a nonzero exit status. They finalize tracks and produce Excel output after successful source completion. A failed processing run may retain partial diagnostic files in its unique run directory, which supports investigation. Resume or restart orchestration is currently an operator action.

Video memory is bounded by streaming decoder buffers, the current processed frame and crops, the detector/recognizer models, and configured tracking/evidence limits. The application retains no indefinite sequence of full-resolution frames. Per-source diagnostics are streamed to JSON Lines. Excel export consumes consolidated records once and uses write-only worksheet spools. The standalone verification helper reopens finished workbooks to inspect their saved values and formatting.

## 10. Verification and known limitations

Unit tests exercise domain invariants, provider contracts with mocks, crop geometry, registration decisions, media resource cleanup, tracking, consensus, duplicate handling, configuration and secure Excel output. The integration reporting test combines existing-style image and video artifacts. Model-dependent detector and EasyOCR smoke tests are opt-in. Actual PaddleOCR inference has been exercised through the isolated-provider image and video workflows. Ruff, strict MyPy, Pytest and the uv lock check are the repository's local quality checks.

The latest recorded complete test run through the reporting implementation passed 356 tests with 94% total coverage. The following measured results provide context for the approved settings.

| Evaluation | Result | Measurement conditions |
| --- | --- | --- |
| Image detection | 560 TP, 19 FP, 39 FN, precision 96.72%, recall 93.49%, F1 0.9508 | 599 labelled images, 640 resolution, 0.25 confidence, IoU ≥ 0.50 for one-to-one reference matching |
| Image OCR and registration | 274/599 exact observed registrations (45.74%), CER 18.32% | PaddleOCR with the selected crop refinement and registration decision policy, all original image references included |
| Existing repeat video | 50 exact frames over 200 source frames, one finalized review track | 25 FPS controlled video, sample interval 1, approved detector and CPU OCR |
| Recorded traffic | 2 highway detections, 0 Mumbai detections at full sampling | Local unlabelled traffic clips at approved settings, field accuracy unmeasured |
| Excel throughput | 10,000 synthetic recognition rows and 10,000 corresponding review rows in 14.68 seconds | OpenPyXL write-only adapter, inference excluded, local Windows system |

Detection evaluation measures matched boxes and whole-set precision/recall. The image exact-read comparison measures observed text across all 599 references, including misses and unreadable results. The supplied checkpoint and local application outcomes have separate measurement conditions. Independent dataset generalization and production accuracy remain unverified.

The evaluated development hardware was an NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM, CPU-based PaddleOCR, and Windows Python 3.11.9. Throughput varies with source resolution, number of plates per frame, sampling, and OCR retry frequency. Current video benchmarks support offline processing evaluation, with real-time performance requiring workloads representative of the target deployment.

Known implementation limitations and operational boundaries are listed below.

- Small or distant plates can be missed by the supplied detector. The unlabelled traffic samples produced limited detections, and exact registration accuracy requires independent labelled CCTV footage.
- Recognition confidence is uncalibrated across providers. Correlated video observations may repeat OCR errors, and the default review-only mode reflects the current measured accuracy.
- IoU-only association can fragment tracks or switch identity during rapid motion, long occlusion, or sparse sampling. Temporal consensus uses bounded recent evidence, and duplicate suppression relies on exact supported candidate text and source-time gaps.
- Annotated video preserves decoded duration for constant-frame-rate inputs. Precise variable-rate pacing and audio preservation require additional media muxing support.
- The current PaddleOCR environment is isolated from the main uv lock and has pinned top-level dependencies. A fully locked provider deployment requires retaining a compatible resolved environment manifest.
- The verification entry points accept explicit local files. Batched video verification uses source stems and sampling intervals for local output names, so each source stem within a batch must be distinct.
- The current reporting policy provides private workbook and JSON Lines outputs. An integrated review interface, persistent storage, and continuous camera ingestion are separate future deployment concerns.

## 11. Repository handoff and extension points

The source distribution consists of the Python package, verification and evaluation scripts, tests, configuration reference, locked main dependencies, and engineering documentation. Local checkpoints, provider weights, datasets, annotations and generated reports are provisioned separately. The [README](README.md) provides Windows setup, sample execution commands, configuration, and quality verification. [AGENTS.md](AGENTS.md) defines the project's engineering and contribution rules.

Future provider or output implementations should preserve existing contracts. A replacement detector implements `PlateDetector`, a replacement OCR engine implements `PlateRecognizer`, alternative tracking implements `PlateTracker`, and another output implements `ResultExporter` or `ReportExporter` according to its consumer requirements. The future production composition root can assemble these existing workflows around validated configuration, streaming inputs, and explicit recognition decisions.
