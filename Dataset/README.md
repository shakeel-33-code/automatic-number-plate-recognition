# Local ANPR inputs

From the project root, on the configured Windows Python 3.11 environment:

    uv run python Dataset/prepare.py

For the photos only, append `--images-only`. This first run uses the network
(about 74 MiB with both upstream archives). Rerunning fetches the same revisions
and preserves existing files. A different existing file produces a warning.
No checkpoint or inference is required for preparation.

- `input/PB11.jpg` is a starter image for the default input directory.
- `Dataset/images/` contains 599 unique JPEGs. Try PB11.jpg, ML31.jpg and OD22.jpg first.
- `Dataset/labels/plates.csv` contains upstream rectangles, text and image hashes.
- `Dataset/videos/mumbai.mp4` and `highway.mp4` are unlabelled traffic clips
  (456 and 300 frames). Use them for video decoding and small-object tests.
- `Dataset/videos/repeat_test.mp4` is a constructed 25 fps sequence of still
  images. The first plate returns after six seconds. See labels/repeat_test.csv.

To point a settings-based command at all photos in the current PowerShell session:

    $env:ANPR_INPUT_DIR = (Resolve-Path .\Dataset\images).Path

For a local integration test requiring an explicit file use
`Dataset/images/PB11.jpg`. Check its fixture for the exact parameter.

## Optional detector check

From a Python script in the project root, pass an initialized PlateDetector
from the local Phase 3 implementation. This helper does not load a checkpoint.

    from Dataset.evaluate import evaluate
    print(evaluate(detector, limit=10, one_based_inclusive=True))

Omit limit for all images. The first ten are selected for large labelled
boxes and are only a smoke test. Choose True for one-based inclusive VOC
boxes and False for zero-based half-open boxes. The upstream CSV was derived
from XML. Confirm the coordinate convention before publishing metrics.

Each image has one reference rectangle. At most one match counts at IoU
0.50. Extra predictions count as false positives even if an additional
vehicle was unlabelled. Metrics describe this sample at the supplied detector's
threshold, not mAP or OCR accuracy. Wall time covers detect calls including
the first call, without explicit GPU synchronization. There is no guarantee
of train/test independence. Verify labels before drawing accuracy conclusions.

## Sources and handling

- [ChSatyaSavith annotated photos](https://github.com/ChSatyaSavith/NumberPlate_Annotated_Dataset/tree/283b5112dc2f5159003a8045ff1deef2278474fd)
  derived from [Indian Vehicle Dataset](https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset).
  Skip missing, duplicate or geometrically inconsistent entries.
- [VINUVPOTTY traffic videos](https://github.com/VINUVPOTTY/vehicle_detection/tree/5a4b3e99c84522a16a470c0df95cd1f558e2c197).
  Mumbai clip credited to TheVehicleGuy. Highway excerpt starts at 30 seconds.

Keep identifiable media, annotations and outputs local. Check source terms
before redistribution or commercial use.
