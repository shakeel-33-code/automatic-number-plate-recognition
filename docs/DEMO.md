# Reproducible ANPR demonstration

Run from the repository root after preparing the two environments and local model files. The expected counts below use the supplied fixtures and approved configuration. [Installation](../README.md#setup) · [Optional local dataset](../Dataset/README.md)

## 1. Check readiness

```powershell
uv run --locked anpr doctor
uv run --locked anpr --version
uv run --locked anpr config --json
$env:ANPR_REGISTRATION_AUTOMATIC_ACCEPTANCE = 'false'
$demoOutput = Join-Path output ('demo-' + [guid]::NewGuid().ToString('N'))
```

The configuration should show a 640-pixel detector, detection confidence 0.25, NMS IoU 0.45, and CPU PaddleOCR unless the local environment overrides them. An unavailable GPU is a warning with `auto`.

## Web demonstration

Run the local browser workspace from the repository root.

```powershell
uv run --locked streamlit run src/anpr/web/app.py
```

1. Open [http://127.0.0.1:8501](http://127.0.0.1:8501) and upload `Dataset/images/AN1.jpg`.
2. Expand **Advanced settings**, enable plate crops and select **Process Vehicles**. Inspect the candidate, review reason and two image previews.
3. Download the Excel report and open the three existing worksheets. Download the JSON summary for source and timing details.
4. Reset the session. Upload `Dataset/videos/repeat_test.mp4`, choose a frame interval of 5, process it and load the annotated browser preview.
5. To demonstrate a batch, upload multiple images or a ZIP of authorized images together with a corrupt image fixture. Check the input issue and the workbook for the completed sources.

Reset between scenarios to release the prior session's artifacts. Download the reports you intend to retain before resetting.

The verified browser runs produced the following results with the supplied media and approved configuration.

| Input | Completed sources | Detections | Review records |
| --- | ---: | ---: | ---: |
| One vehicle photo | 1 | 1 | 1 |
| ZIP of two photos, one standalone photo and one corrupt image | 3 | 3 | 3 |
| Controlled recording, interval 5 | 1 | 10 | 1 |
| Blank image | 1 | 0 | 0 |
| One photo, controlled recording and a corrupt image | 2 | 11 | 2 |

The controlled recording decoded 200 frames, sampled 40 and produced a browser-playable eight-second WebM preview. The mixed ZIP batch reported one failed source while publishing its successful records. The downloaded reports reconcile with the JSON recognition array by serial number and source ID. Recognition candidates remain subject to operator review.

To repeat the non-editable installation check in a separate PowerShell session, use a new project environment and launch its Python directly.

```powershell
$env:UV_PROJECT_ENVIRONMENT = Join-Path (Resolve-Path .runtime).Path ('anpr-package-' + [guid]::NewGuid().ToString('N'))
uv sync --locked --no-editable
$packagePython = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe'
& $packagePython -m anpr doctor
& $packagePython -m anpr process --input Dataset/images/AN1.jpg --quiet
```

## 2. Process a photo and a controlled recording

```powershell
uv run --locked anpr process --input Dataset/images/AN1.jpg --output $demoOutput --annotate --save-crops
uv run --locked anpr process --input Dataset/videos/repeat_test.mp4 --output $demoOutput --frame-interval 5 --annotate
```

| Scenario | Expected result with the supplied assets |
| --- | --- |
| Photo | One detection and one review row, an annotated image, and a plate crop. |
| Controlled recording | 200 decoded frames, 40 sampled frames, 10 detections, and one consolidated review row. The annotated copy has 200 frames. |

Open the workbook and compare **Recognitions**, **Manual Review**, and **Processing Summary**. Use the serial number to connect a review row to its consolidated observation. Use **Source ID** to connect it to the resolved input in `summary.json`, even when two files have the same basename.

## 3. Exercise a mixed directory and error recovery

```powershell
$demoInput = Join-Path .runtime ('demo-input-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $demoInput -Force | Out-Null
Copy-Item Dataset/images/AN1.jpg (Join-Path $demoInput '01-photo.jpg')
Copy-Item Dataset/videos/repeat_test.mp4 (Join-Path $demoInput '02-recording.mp4')
Set-Content -Encoding ascii (Join-Path $demoInput '00-corrupt.jpg') 'Invalid image fixture'
$nativePython = Join-Path .venv 'Scripts/python.exe'
$run = & $nativePython -m anpr process --input $demoInput --recursive --output $demoOutput --frame-interval 5 --quiet
$LASTEXITCODE
Get-Content (Join-Path $run 'summary.json') -Raw | ConvertFrom-Json |
    Select-Object status, selected_inputs, attempted_inputs, successful_inputs, failed_inputs
```

Expect native status 3, three attempted inputs, two successful sources, one corrupt input failure, and two review rows. The successful files follow the corrupt input in discovery order.

## 4. Check empty detections and invalid input

```powershell
$blank = Join-Path $demoInput 'blank.png'
uv run --locked python -c "import cv2, numpy as np, sys; assert cv2.imwrite(sys.argv[1], np.zeros((192, 320, 3), np.uint8))" $blank
& $nativePython -m anpr process --input $blank --output $demoOutput
& $nativePython -m anpr process --input (Join-Path $demoInput 'missing.jpg') --output $demoOutput
$LASTEXITCODE
```

The blank image succeeds with zero rows in Recognitions and Manual Review. The missing image returns native status 2 and a discovery error.

## 5. Demonstrate actual traffic behavior

```powershell
uv run --locked anpr process --input Dataset/videos/highway.mp4 --input Dataset/videos/mumbai.mp4 --output $demoOutput --annotate
```

With the approved interval of 1, the observed results were 300 Highway frames with two unreadable detections and 456 Mumbai frames with zero detections. Mumbai's 459-frame container count produces an advisory warning in stderr, JSON, and the workbook while the run succeeds. The recordings lack independent registration labels and establish playback and processing behavior.

## Presentation sequence

Walk through readiness, one input, one track, the mixed-directory recovery, and the workbook. Use the controlled recording to explain consensus and use the live footage to show the limits of distant plates. Keep identifying media, OCR values, and output files private. [Technical walkthrough](TECHNICAL_WALKTHROUGH.md)
