# ANPR Engineering Guidelines

## Scope and workflow

- Build a production-oriented, CLI-based ANPR modular monolith using Python 3.11.
- Deliver image/video input, frame extraction, number plate detection, cropping, preprocessing, OCR, text normalization and validation, deduplication, and Excel export.
- Prioritize correctness, maintainability, extensibility, performance, and operational reliability. Keep the architecture proportional to the functional requirements. Introduce additional infrastructure only when explicitly approved.
- Make incremental, cohesive changes within the authorized phase. Establish the objective, architectural decisions, affected components, and acceptance criteria before implementation. Afterward, report verification results, SOLID compliance, limitations, and the next proposed step.
- Treat technical review as an integral part of development. Every implementation must meet the architectural, coding, and quality standards in this document.

## Architecture

- Use pragmatic Clean Architecture. Keep domain data and rules independent of infrastructure. The application layer orchestrates the pipeline through explicit contracts. Adapters implement those contracts, and the CLI serves as the composition root.
- Define small Python `Protocol` interfaces where interchangeability is meaningful, including frame sources, detection, OCR, and export. Introduce additional protocols when a concrete substitution or architectural boundary justifies them. Implement simple deterministic behavior, such as normalization and validation, using pure Python functions. Use typed data contracts and explicit coordinate, confidence, and timestamp conventions.
- Apply dependency injection through constructors or function arguments. Construct concrete adapters and load configuration at the composition root. Application and domain code must be independent of Ultralytics, EasyOCR, OpenPyXL, and CLI dependencies.
- Favor composition, cohesive modules, pure functions for deterministic rules, and Strategy and Adapter patterns where they enable practical substitution. Keep abstractions proportional to the problem.

## SOLID principles

Apply all five SOLID principles throughout the codebase. Evaluate every implementation and affected component against these principles at the appropriate class, module, and architectural boundaries.

- **Single Responsibility:** Give each component one cohesive responsibility and a clear reason to change.
- **Open/Closed:** Extend established behavior through well-defined contracts and composition. Isolate provider-specific logic from shared workflows.
- **Liskov Substitution:** Ensure interchangeable implementations preserve their contracts, including input expectations, output guarantees, error behavior, and resource lifecycles.
- **Interface Segregation:** Define focused protocols containing only the operations their callers require. Keep unrelated capabilities in separate contracts.
- **Dependency Inversion:** Keep core workflows dependent on abstractions that express application requirements. Inject concrete infrastructure from the composition root and maintain inward-pointing dependencies.

Apply these principles pragmatically. Use simple functions for cohesive, deterministic behavior and introduce abstractions where they establish a meaningful architectural boundary or enable a required extension.

## Model and processing

- Use the supplied Ultralytics YOLOv8l checkpoint, with `models/anpr_model.pt` as the default configurable path. Verify its architecture, class mapping, input size, and recorded metrics. Obtain explicit approval before replacing or retraining it.
- Use EasyOCR for character recognition. Initialize detection and OCR models once per processing run and reuse them. Support CPU and CUDA with validated, configurable device selection and thresholds.
- Stream video frames with bounded memory use, preserve source frame numbers and timestamps, and release OpenCV resources reliably. Keep image and video input under a common contract.
- Clip detection coordinates to image bounds, validate crops, and reject invalid or low-confidence observations according to configured policies.
- Keep OCR normalization and plate validation deterministic and configurable for supported registration formats. Avoid speculative character substitutions that can change a valid registration.
- Apply an explicit, configurable duplicate policy using normalized plate text and source context. Bound deduplication state during long-running video processing.
- Export `.xlsx` results using OpenPyXL with serial number, vehicle registration number, detection confidence, OCR confidence, source filename, frame number, video timestamp, and processing date/time. Document units, missing values, and timestamp conventions.

## Coding and reliability

- Use Python 3.11, PyTorch, Ultralytics, OpenCV, NumPy, EasyOCR, Pydantic and Pydantic Settings, OpenPyXL, Typer, and Rich. Manage dependencies and tooling through `pyproject.toml` and uv, with a reproducible lockfile.
- Write readable, PEP 8-compliant code with meaningful names, strong type annotations, cohesive functions and classes, and docstrings for public interfaces and non-obvious behavior.
- Follow KISS, DRY, and YAGNI. Reuse existing logic where appropriate. Keep control flow straightforward, preserve cohesion, and avoid unnecessary layers, inheritance, global mutable state, and hardcoded runtime settings.
- Design behavior around explicit contracts, valid state transitions, and clearly defined invariants. Handle boundary conditions, invalid inputs, empty results, and partial failures consistently.
- Keep public interfaces stable and predictable. Preserve existing valid behavior when making changes and make side effects explicit at the appropriate boundaries.
- Eliminate duplicated logic, unreachable code, unused abstractions, unnecessary branching, and temporary workarounds before considering an implementation complete. Resolve identified defects at their source.
- Centralize runtime configuration in validated settings. Validate paths, devices, thresholds, and processing options at the application boundary.
- Use structured logging with appropriate levels and source context. Handle specific exceptions at meaningful recovery boundaries, preserve traceback information, and make unrecoverable errors visible with an appropriate CLI exit status.
- Manage resource lifecycles explicitly. Keep processing and output memory bounded and protect output files from incomplete writes when possible.

## Security and data protection

- Never commit or expose model weights, private recordings, registration data, credentials, or generated output files.
- Load model checkpoints only from trusted and authorized sources.
- Validate input file formats, file sizes, and decoded dimensions.
- Prevent spreadsheet formula injection when exporting untrusted text to Excel.
- Avoid logging complete vehicle registration numbers by default.
- Use safe temporary files and atomic output replacement where appropriate.
- Never overwrite existing output files unintentionally.

## Testing and quality

- Use Pytest for automated unit and integration tests. Test domain policies, boundary conditions, pipeline orchestration, resource cleanup, and the Excel output contract.
- Use lightweight fakes for provider-independent tests and representative fixtures for integration tests. Keep real-model and hardware-dependent tests explicit and distinguish them from routine offline checks.
- Use Ruff for linting and formatting and MyPy for static type checks. Run relevant quality checks during each implementation phase. Investigate and resolve failures caused by the changes and report the actual outcomes.
- Review every implementation for SOLID compliance, functional correctness, dependency direction, contract consistency, readability, error handling, resource management, and adequate test coverage. Address identified defects and architectural violations before marking the implementation complete.
- Require passing relevant automated tests and quality checks as completion criteria. Report any checks that cannot be completed, including their specific blockers and the remaining verification work.
- Record verified results and reproducible measurement conditions. Clearly distinguish checkpoint-reported metrics, measured application results, and unverified assumptions.
- Maintain concise documentation covering setup, configuration, usage, architecture, and operational limitations as the corresponding features are implemented.

## Git and authorization

- The user manages all Git operations personally. Agents must never initialize Git, stage, commit, push, pull, create branches, merge, or otherwise modify Git repository state. Do not run Git commands unless the user explicitly revises this restriction.
- Create or modify only project files authorized for the current phase. Obtain the user's approval before advancing to an implementation phase outside that authorization.
