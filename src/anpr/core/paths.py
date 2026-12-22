"""Portable validation of workbook destination filenames."""

from hashlib import sha256
from os.path import normcase
from pathlib import Path, PureWindowsPath


def validate_excel_filename(filename: str) -> str:
    """Reject path traversal, reserved Windows names and unsupported extensions."""
    path = PureWindowsPath(filename)
    if (
        path.name != filename
        or path.suffix.lower() != ".xlsx"
        or path.is_reserved()
        or any(character in '<>:"/\\|?*' or ord(character) < 32 for character in filename)
    ):
        raise ValueError("Excel output must be a .xlsx filename within the output directory")
    return filename


def source_identifier(path: Path) -> str:
    """Derive a stable identifier from a resolved local path without storing it in Excel."""
    canonical = normcase(str(path.resolve()))
    return "src-" + sha256(canonical.encode("utf-8", errors="surrogatepass")).hexdigest()[:24]


def source_artifact_stem(index: int, path: Path) -> str:
    """Use the same run-local source ordinal for all optional visual artifacts."""
    return f"{index:05d}_{path.stem[:48]}"
