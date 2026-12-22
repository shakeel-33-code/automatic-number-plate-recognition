"""Security and boundary checks for private web uploads."""

import io
import stat
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from anpr.web.uploads import MIB, UploadError, WebLimits, safe_filename, stage_uploads


class MemoryUpload(io.BytesIO):
    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(data)
        self.name = name
        self.size = len(data)


def photo_bytes() -> bytes:
    with io.BytesIO() as stream:
        Image.new("RGB", (32, 24), color="white").save(stream, format="PNG")
        return stream.getvalue()


def archive_bytes(entries: list[tuple[str | zipfile.ZipInfo, bytes]]) -> bytes:
    with io.BytesIO() as stream:
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in entries:
                if isinstance(name, str) and "\\" in name:
                    # ZipInfo normalizes Windows separators when constructed locally.
                    info = zipfile.ZipInfo(name)
                    info.filename = name
                    name = info
                archive.writestr(name, data)
        return stream.getvalue()


@pytest.mark.parametrize("name", ["../car.png", "C:car.png", "CON.png", "a/b.png", "a\x00.png"])
def test_unsafe_filename(name: str) -> None:
    with pytest.raises(UploadError):
        safe_filename(name)


def test_mixed_uploads_and_same_names(tmp_path: Path) -> None:
    data = photo_bytes()
    result = stage_uploads(
        [
            MemoryUpload("car.png", data),
            MemoryUpload("car.png", data),
            MemoryUpload("bad.png", b"broken"),
            MemoryUpload("spoof.jpg", data),
            MemoryUpload("bad.mp4", data),
        ],
        tmp_path / "staged",
        WebLimits(),
    )
    assert len(result.discovered.paths) == 2
    assert len(set(result.discovered.paths)) == 2
    assert [path.name for path in result.discovered.paths] == ["car.png", "car.png"]
    assert len(result.discovered.failures) == 3
    assert all(path.read_bytes() == data for path in result.discovered.paths)


def test_extract_nested_image_directories_without_collisions(tmp_path: Path) -> None:
    data = photo_bytes()
    archive = archive_bytes([("a/car.png", data), ("b/car.png", data)])
    result = stage_uploads([MemoryUpload("cars.zip", archive)], tmp_path / "staged", WebLimits())
    assert len(result.discovered.paths) == 2
    assert not result.discovered.failures
    assert list(result.labels.values()) == ["cars.zip/a/car.png", "cars.zip/b/car.png"]
    assert not list((tmp_path / "staged").rglob("*.zip"))


@pytest.mark.parametrize(
    "name", ["../escape.png", "/absolute.png", "C:/drive.png", "a\\b.png", "archive.zip"]
)
def test_unsafe_archive_is_rejected_before_extraction(tmp_path: Path, name: str) -> None:
    data = photo_bytes()
    archive = archive_bytes([("valid.png", data), (name, data)])
    result = stage_uploads([MemoryUpload("cars.zip", archive)], tmp_path / "staged", WebLimits())
    assert not result.discovered.paths
    assert len(result.discovered.failures) == 1
    assert not list(tmp_path.rglob("*.png"))


def test_symlink_and_compression_bomb(tmp_path: Path) -> None:
    link = zipfile.ZipInfo("link.png")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    result = stage_uploads(
        [
            MemoryUpload("link.zip", archive_bytes([(link, b"target")])),
            MemoryUpload("bomb.zip", archive_bytes([("large.png", b"0" * MIB)])),
        ],
        tmp_path / "staged",
        WebLimits(archive_ratio=10),
    )
    assert not result.discovered.paths and len(result.discovered.failures) == 2
    assert "symbolic link" in result.discovered.failures[0].message
    assert "compression ratio" in result.discovered.failures[1].message


def test_archive_and_batch_limits(tmp_path: Path) -> None:
    data = photo_bytes()
    result = stage_uploads(
        [MemoryUpload("many.zip", archive_bytes([("a.png", data), ("b.png", data)]))],
        tmp_path / "staged",
        WebLimits(max_files=1),
    )
    assert not result.discovered.paths and len(result.discovered.failures) == 1
    with pytest.raises(UploadError, match="batch"):
        stage_uploads(
            [MemoryUpload("large.png", b"0" * (MIB + 1))],
            tmp_path / "other",
            WebLimits(batch_mib=1),
        )


def test_invalid_declared_size_and_pixel_limit(tmp_path: Path) -> None:
    upload = MemoryUpload("car.png", photo_bytes())
    upload.size -= 1
    with io.BytesIO() as stream:
        Image.new("RGB", (40, 40)).save(stream, format="PNG")
        oversized = stream.getvalue()
    result = stage_uploads(
        [upload, MemoryUpload("large.png", oversized)],
        tmp_path / "staged",
        WebLimits(image_pixels=1000),
    )
    assert not result.discovered.paths and len(result.discovered.failures) == 2
    assert not list(tmp_path.rglob("*.png"))
