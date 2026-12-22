"""Bounded, isolated upload staging for the local web interface."""

import stat
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Protocol

from PIL import Image
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from anpr.application.batch import FailedInput
from anpr.domain.exceptions import ANPRError
from anpr.infrastructure.media.discovery import DiscoveredInputs
from anpr.infrastructure.media.opencv import IMAGE_SUFFIXES, VIDEO_SUFFIXES, OpenCVFrameSource

MIB = 1024**2
UPLOAD_SUFFIXES = IMAGE_SUFFIXES | VIDEO_SUFFIXES | {".zip"}
_IMAGE_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".webp": "WEBP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


class WebLimits(BaseSettings):
    """Independent presentation limits. Values can be overridden via ANPR_WEB_ environment."""

    model_config = SettingsConfigDict(env_prefix="ANPR_WEB_", frozen=True)

    upload_mib: int = Field(default=100, ge=1, le=512)
    batch_mib: int = Field(default=200, ge=1, le=1024)
    max_files: int = Field(default=1000, ge=1, le=5000)
    archive_mib: int = Field(default=300, ge=1, le=1024)
    archive_ratio: int = Field(default=150, ge=1, le=1000)
    image_pixels: int = Field(default=40_000_000, ge=1000, le=40_000_000)
    download_mib: int = Field(default=64, ge=1, le=256)
    preview_mib: int = Field(default=12, ge=1, le=64)


class Upload(Protocol):
    name: str
    size: int

    def seek(self, offset: int, whence: int = 0) -> int: ...

    def read(self, size: int = -1) -> bytes: ...


class UploadError(ValueError):
    """A user-facing validation or staging failure."""


@dataclass(frozen=True, slots=True)
class StagedInputs:
    discovered: DiscoveredInputs
    labels: dict[Path, str]


def safe_filename(name: str) -> str:
    """Validate a single portable filename before creating a private file."""
    path = PureWindowsPath(name)
    if (
        not name
        or len(name) > 180
        or name in {".", ".."}
        or path.name != name
        or path.is_reserved()
        or name.endswith((" ", "."))
        or any(ord(character) < 32 or character in '<>:"/\\|?*' for character in name)
    ):
        raise UploadError("Unsafe or unsupported filename.")
    return name


def _copy_bounded(source: Upload | IO[bytes], destination: Path, expected: int, limit: int) -> None:
    if not 0 < expected <= limit:
        raise UploadError("File is empty or exceeds the permitted size.")
    written = 0
    with destination.open("xb") as target:
        while chunk := source.read(min(MIB, limit - written + 1)):
            written += len(chunk)
            if written > limit or written > expected:
                raise UploadError("File exceeds its declared or configured size.")
            target.write(chunk)
    if written != expected:
        raise UploadError("File size did not match the declared size.")


def _validate_content(path: Path, limits: WebLimits) -> None:
    if path.suffix.lower() in IMAGE_SUFFIXES:
        try:
            with Image.open(path) as image:
                if image.format != _IMAGE_FORMATS[path.suffix.lower()]:
                    raise UploadError("Image content does not match the file extension.")
                if image.width * image.height > limits.image_pixels:
                    raise UploadError("Image exceeds the configured pixel limit.")
                image.verify()
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise UploadError("Image is corrupt or has an unsupported encoding.") from exc
    else:
        with path.open("rb") as stream:
            header = stream.read(12)
        suffix = path.suffix.lower()
        if suffix == ".avi":
            valid = header[:4] == b"RIFF" and header[8:12] == b"AVI "
        elif suffix in {".mkv", ".webm"}:
            valid = header[:4] == b"\x1a\x45\xdf\xa3"
        else:
            valid = header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
        if not valid:
            raise UploadError("Video container does not match a supported file format.")
        try:
            with OpenCVFrameSource(max_pixels=limits.image_pixels).open(path) as frames:
                next(frames)
        except (ANPRError, StopIteration, OSError) as exc:
            raise UploadError("Video cannot be decoded. Check its format and codec.") from exc


def _check_archive_directory(path: Path, limits: WebLimits) -> None:
    """Reject oversized ZIP directories before ZipFile allocates member metadata."""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65557))
        tail = stream.read(65557)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0 or len(tail) - end < 22:
        raise UploadError("ZIP directory is missing or corrupt.")
    disk, directory_disk, disk_count, count, directory_size, _, comment_length = struct.unpack_from(
        "<4H2IH", tail, end + 4
    )
    if end + 22 + comment_length != len(tail) or disk or directory_disk or disk_count != count:
        raise UploadError("Unsupported ZIP directory or multi-volume archive.")
    if count > limits.max_files or directory_size > 8 * MIB:
        raise UploadError("ZIP contains too many entries or excessive metadata.")


def _archive_members(
    archive: zipfile.ZipFile, limits: WebLimits, remaining: int, budget: int
) -> list[tuple[zipfile.ZipInfo, str]]:
    entries = archive.infolist()
    if len(entries) > limits.max_files:
        raise UploadError("ZIP contains too many entries.")
    members = []
    total = 0
    for info in entries:
        raw = info.orig_filename
        path = PurePosixPath(raw)
        if (
            "\\" in raw
            or "\x00" in raw
            or path.is_absolute()
            or any(part in {"..", "."} for part in raw.split("/"))
            or any(PureWindowsPath(part).drive for part in path.parts)
        ):
            raise UploadError("ZIP contains an unsafe path.")
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise UploadError("ZIP contains a symbolic link or special file.")
        for part in path.parts:
            safe_filename(part)
        if info.is_dir():
            continue
        if path.suffix.lower() == ".zip":
            raise UploadError("Nested ZIP archives are unsupported.")
        if info.flag_bits & 1:
            raise UploadError("Encrypted ZIP entries are unsupported.")
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise UploadError("ZIP archives must contain supported images only.")
        if not 0 < info.file_size <= min(limits.upload_mib * MIB, 64 * MIB):
            raise UploadError("ZIP image exceeds its permitted size.")
        if info.file_size > max(1, info.compress_size) * limits.archive_ratio:
            raise UploadError("ZIP compression ratio exceeds the configured limit.")
        total += info.file_size
        if total > min(limits.archive_mib * MIB, budget):
            raise UploadError("ZIP expanded size exceeds the configured limit.")
        members.append((info, path.name))
        if len(members) > remaining:
            raise UploadError("ZIP would exceed the batch file limit.")
    if not members:
        raise UploadError("ZIP contains no supported images.")
    return members


def stage_uploads(uploads: list[Upload], root: Path, limits: WebLimits) -> StagedInputs:
    """Stage media in a new private directory and retain per-input validation errors."""
    if (
        len(uploads) > limits.max_files
        or sum(item.size for item in uploads) > limits.batch_mib * MIB
    ):
        raise UploadError("Selected uploads exceed the batch size or file-count limit.")
    root.mkdir(parents=True, exist_ok=False)
    paths: list[Path] = []
    labels: dict[Path, str] = {}
    failures: list[FailedInput] = []
    expanded = 0
    count = 0

    def accept(source: Upload | IO[bytes], path: Path, size: int, label: str) -> None:
        nonlocal expanded, count
        count += 1
        expanded += size
        try:
            path.parent.mkdir(parents=True)
            limit = limits.upload_mib * MIB
            if path.suffix.lower() in IMAGE_SUFFIXES:
                limit = min(limit, 64 * MIB)
            _copy_bounded(source, path, size, limit)
            _validate_content(path, limits)
        except (UploadError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
            path.unlink(missing_ok=True)
            message = str(exc) if isinstance(exc, UploadError) else "Unable to read uploaded media."
            failures.append(FailedInput(label, "InvalidInputError", message))
        else:
            resolved = path.resolve()
            paths.append(resolved)
            labels[resolved] = label

    for ordinal, upload in enumerate(uploads, 1):
        location = root / f"{ordinal:05d}"
        try:
            name = safe_filename(upload.name)
            suffix = Path(name).suffix.lower()
            if suffix not in UPLOAD_SUFFIXES:
                raise UploadError("Unsupported file extension.")
            if not 0 < upload.size <= limits.upload_mib * MIB:
                raise UploadError("File is empty or exceeds the upload size limit.")
            upload.seek(0)
            remaining = limits.max_files - count
            budget = limits.archive_mib * MIB - expanded
            if suffix == ".zip":
                # Copy in chunks. ZipFile needs seek and tell on a real file or file-like object.
                location.mkdir()
                archive_path = location / "upload.zip"
                try:
                    _copy_bounded(upload, archive_path, upload.size, limits.upload_mib * MIB)
                    _check_archive_directory(archive_path, limits)
                    with zipfile.ZipFile(archive_path) as archive:
                        members = _archive_members(archive, limits, remaining, budget)
                        for index, (info, filename) in enumerate(members, 1):
                            label = f"{name}/{info.filename}"
                            with archive.open(info) as source:
                                accept(
                                    source,
                                    location / f"{index:05d}" / filename,
                                    info.file_size,
                                    label,
                                )
                finally:
                    archive_path.unlink(missing_ok=True)
            else:
                if remaining < 1 or upload.size > budget:
                    raise UploadError("Expanded batch exceeds its size or file-count limit.")
                accept(upload, location / name, upload.size, name)
        except (UploadError, OSError, zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
            message = (
                str(exc) if isinstance(exc, UploadError) else "Unable to read uploaded file or ZIP."
            )
            failures.append(FailedInput(upload.name[:180], "InvalidInputError", message))
    return StagedInputs(DiscoveredInputs(tuple(paths), tuple(failures)), labels)
