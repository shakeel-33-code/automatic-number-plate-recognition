"""Portable validation of workbook destination filenames."""

from pathlib import PureWindowsPath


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
