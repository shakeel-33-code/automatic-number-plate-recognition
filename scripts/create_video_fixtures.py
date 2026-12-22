"""Construct labelled synthetic video fixtures from existing local vehicle photographs."""

import argparse
import json
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from anpr.application.models import ImageArray
from anpr.domain.models import BoundingBox
from anpr.infrastructure.media.opencv import read_image
from scripts.evaluation_metrics import load_labels
from scripts.recognition_metrics import load_reference_texts

WIDTH, HEIGHT, FPS = 640, 384, 10


def tile(image: ImageArray, box: BoundingBox) -> tuple[ImageArray, BoundingBox]:
    """Translate a vehicle photo to align the plate at a reproducible position."""
    dx = 160 - (box.x1 + box.x2) // 2
    dy = 260 - (box.y1 + box.y2) // 2
    matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    canvas = cast(ImageArray, cv2.warpAffine(image, matrix, (WIDTH // 2, HEIGHT)))
    return canvas, BoundingBox(box.x1 + dx, box.y1 + dy, box.x2 + dx, box.y2 + dy)


def create_fixtures(dataset: Path, output: Path) -> None:
    """Write two videos with known source images, plate locations and frame intervals."""
    output.mkdir(parents=True, exist_ok=False)
    labels, texts = load_labels(dataset), load_reference_texts(dataset)
    names = ("AP7.jpg", "RJ7.jpg")
    tiles = {}
    for name in names:
        image = read_image(dataset / "images" / name, max_bytes=64 * 1024**2, max_pixels=40_000_000)
        tiles[name] = tile(image, labels[name].box())
    first, second = names
    timelines: dict[str, list[tuple[int, str | None, str | None]]] = {
        "synthetic_visits": [
            (10, first, None),
            (2, None, None),
            (8, first, None),
            (10, None, None),
            (4, first, None),
            (6, first, second),
            (55, None, None),
            (10, first, None),
            (10, None, second),
            (5, None, None),
        ],
        "synthetic_conflict": [(15, first, None), (10, second, None), (5, None, None)],
    }
    manifest = {}
    for filename, segments in timelines.items():
        path = output / f"{filename}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        if not writer.isOpened():
            writer.release()
            raise OSError("Cannot create synthetic verification video")
        frame_number = 1
        intervals = []
        try:
            for count, left, right in segments:
                frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                plates = []
                for position, image_name in enumerate((left, right)):
                    if image_name is None:
                        continue
                    pixels, box = tiles[image_name]
                    offset = position * WIDTH // 2
                    frame[:, offset : offset + WIDTH // 2] = pixels
                    plates.append(
                        {
                            "source_image": image_name,
                            "reference": texts[image_name],
                            "box": [box.x1 + offset, box.y1, box.x2 + offset, box.y2],
                        }
                    )
                intervals.append(
                    {
                        "first_frame": frame_number,
                        "last_frame": frame_number + count - 1,
                        "plates": plates,
                    }
                )
                for _ in range(count):
                    writer.write(frame)
                frame_number += count
        finally:
            writer.release()
        manifest[path.name] = {
            "synthetic": True,
            "fps": FPS,
            "frames": frame_number - 1,
            "intervals": intervals,
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("Dataset"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    create_fixtures(args.dataset, args.output)


if __name__ == "__main__":
    main()
