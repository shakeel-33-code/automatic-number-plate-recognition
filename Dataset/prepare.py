"""Build the local ANPR fixtures from pinned upstream GitHub archives."""

import argparse
import csv
import hashlib
import io
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PHOTOS = ("ChSatyaSavith/NumberPlate_Annotated_Dataset", "283b5112dc2f5159003a8045ff1deef2278474fd")
TRAFFIC = ("VINUVPOTTY/vehicle_detection", "5a4b3e99c84522a16a470c0df95cd1f558e2c197")
SLIDES = ("PB11.jpg", "ML31.jpg", "OD22.jpg", "PB11.jpg")


def download(source: tuple[str, str], destination: Path) -> None:
    repo, revision = source
    print(f"Downloading {repo}...", flush=True)
    url = f"https://codeload.github.com/{repo}/zip/{revision}"
    with urllib.request.urlopen(url, timeout=90) as response, destination.open("xb") as out:
        while chunk := response.read(1024 * 1024):
            if out.tell() + len(chunk) > 150 * 1024 * 1024:
                raise ValueError("Unexpected archive size")
            out.write(chunk)


def photos(archive: ZipFile, stage: Path) -> None:
    base = "NumberPlate_Annotated_Dataset-" + PHOTOS[1] + "/"
    table = archive.read(base + "boundaries.csv").decode("utf-8-sig")
    seen = set()
    rows = []
    for item in csv.DictReader(io.StringIO(table)):
        name = Path(item["Img_name"]).stem + ".jpg"
        if not re.fullmatch(r"[a-zA-Z0-9_-]+\.jpg", name):
            continue
        key = base + "Images/" + name
        if key not in archive.NameToInfo:
            continue
        data = archive.read(key)
        digest = hashlib.sha256(data).hexdigest()
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None or digest in seen:
            continue
        h, w = im.shape[:2]
        x, y, r, b = (int(item[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
        if (w, h) != (int(item["width"]), int(item["height"])) or not (
            0 <= x < r <= w and 0 <= y < b <= h
        ):
            continue
        plate = item["license_number"]
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9 -]*", plate):
            continue
        (stage / "images" / name).write_bytes(data)
        seen.add(digest)
        rows.append((name, w, h, x, y, r, b, plate, digest))
    if len(rows) != 599:
        raise ValueError(f"Expected 599 validated photos, found {len(rows)}")
    with (stage / "labels/plates.csv").open("w", newline="", encoding="utf8") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["filename", "width", "height", "xmin", "ymin", "xmax", "ymax", "plate_text", "sha256"]
        )
        writer.writerows(sorted(rows, key=lambda row: row[3] - row[5]))


def clips(archive: ZipFile, stage: Path) -> None:
    for prefix, name in [("Daytime Traffic", "mumbai"), ("Road traffic", "highway")]:
        (member,) = [
            f for f in archive.namelist() if Path(f).name.startswith(prefix) and f.endswith(".mp4")
        ]
        raw = stage / (name + ".mp4")
        with archive.open(member) as src, raw.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if name == "mumbai":
            shutil.copyfile(raw, stage / "videos/mumbai.mp4")
            continue
        cap = cv2.VideoCapture(str(raw))
        try:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, 750):
                raise ValueError("Cannot seek in road video")
            writer = cv2.VideoWriter(
                str(stage / "videos/highway.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), 25, (640, 360)
            )
            try:
                for _ in range(300):
                    ok, img = cap.read()
                    if not ok:
                        raise ValueError("Road video ended early")
                    writer.write(img)
            finally:
                writer.release()
        finally:
            cap.release()


def repeat_clip(stage: Path) -> None:
    writer = cv2.VideoWriter(
        str(stage / "videos/repeat_test.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), 25, (640, 480)
    )
    try:
        with (stage / "labels/repeat_test.csv").open("w", newline="", encoding="utf8") as output:
            csvout = csv.writer(output)
            csvout.writerow(["first_frame", "last_frame", "source_image"])
            for i, name in enumerate(SLIDES):
                img = cv2.imdecode(np.fromfile(stage / "images" / name, dtype=np.uint8), 1)
                if img is None:
                    raise ValueError(f"Cannot decode {name}")
                h, w = img.shape[:2]
                scale = min(640 / w, 480 / h)
                a, b = round(w * scale), round(h * scale)
                x, y = (640 - a) // 2, (480 - b) // 2
                frame = np.zeros((480, 640, 3), np.uint8)
                frame[y : y + b, x : x + a] = cv2.resize(img, (a, b))
                for _ in range(50):
                    writer.write(frame)
                csvout.writerow([50 * i + 1, 50 * i + 50, name])
    finally:
        writer.release()


def verify_video(path: Path, expected: int) -> None:
    cap = cv2.VideoCapture(str(path))
    try:
        count = 0
        while cap.read()[0]:
            count += 1
        if count != expected:
            raise ValueError(f"{path.name}: expected {expected} frames, decoded {count}")
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="local-") as work:
        stage = Path(work)
        for directory in ("images", "videos", "labels"):
            (stage / directory).mkdir()
        download(PHOTOS, stage / "images.zip")
        with ZipFile(stage / "images.zip") as archive:
            photos(archive, stage)
        if not args.images_only:
            download(TRAFFIC, stage / "videos.zip")
            with ZipFile(stage / "videos.zip") as archive:
                clips(archive, stage)
            repeat_clip(stage)
            for name, n in [("mumbai", 456), ("highway", 300), ("repeat_test", 200)]:
                verify_video(stage / "videos" / (name + ".mp4"), n)
        pairs = [(f, ROOT / f.relative_to(stage)) for f in stage.glob("*/*") if f.is_file()]
        pairs.append((stage / "images/PB11.jpg", ROOT.parent / "input/PB11.jpg"))
        created = 0
        for src, dst in pairs:
            dst.parent.mkdir(exist_ok=True)
            try:
                with dst.open("xb") as out, src.open("rb") as source:
                    shutil.copyfileobj(source, out)
                created += 1
            except FileExistsError:
                if dst.read_bytes() != src.read_bytes():
                    print(f"Preserved different existing file: {dst.name}")
        print(f"Created {created} files. Existing files were preserved.")


if __name__ == "__main__":
    main()
