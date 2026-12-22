"""Validated application settings loaded from environment variables or a dotenv file."""

from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Device = Annotated[str, StringConstraints(pattern=r"^(auto|cpu|cuda(?::[0-9]+)?)$")]
Confidence = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Runtime options shared by the ANPR application and its adapters."""

    model_config = SettingsConfigDict(
        env_prefix="ANPR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    model_path: Path = Path("models/anpr_model.pt")
    inference_device: Device = "auto"
    detection_confidence: Confidence = 0.25
    detection_iou_threshold: Confidence = 0.45
    input_image_size: Annotated[int, Field(ge=32, multiple_of=32)] = 640

    ocr_confidence: Confidence = 0.50
    ocr_device: Device = "cpu"
    ocr_model_dir: Path = Path("models/easyocr")
    ocr_preprocess_target_height: Annotated[int, Field(ge=1)] = 64
    ocr_preprocess_max_width: Annotated[int, Field(ge=1)] = 1024
    ocr_preprocess_grayscale: bool = False
    ocr_preprocess_clahe: bool = False
    ocr_preprocess_denoise: bool = False
    ocr_preprocess_sharpen: bool = False
    ocr_preprocess_adaptive_threshold: bool = False

    frame_sampling_interval: Annotated[int, Field(ge=1)] = 1
    plate_crop_padding: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] = 0.05
    duplicate_suppression_window_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 5.0

    input_dir: Path = Path("input")
    output_dir: Path = Path("output")
    excel_filename: str = "recognitions.xlsx"
    log_level: LogLevel = "INFO"

    @field_validator("model_path")
    @classmethod
    def validate_model_path(cls, path: Path) -> Path:
        if path.suffix.lower() != ".pt":
            raise ValueError("model path must refer to a .pt checkpoint")
        if path.exists() and not path.is_file():
            raise ValueError("model path must refer to a file")
        return path

    @field_validator("input_dir", "output_dir", "ocr_model_dir")
    @classmethod
    def validate_directory(cls, path: Path) -> Path:
        if path.exists() and not path.is_dir():
            raise ValueError("directory path must refer to a directory")
        return path

    @field_validator("excel_filename")
    @classmethod
    def validate_excel_filename(cls, filename: str) -> str:
        path = PureWindowsPath(filename)
        if (
            path.name != filename
            or path.suffix.lower() != ".xlsx"
            or path.is_reserved()
            or any(character in '<>:"/\\|?*' or ord(character) < 32 for character in filename)
        ):
            raise ValueError("Excel output must be a .xlsx filename within the output directory")
        return filename

    @property
    def excel_output_path(self) -> Path:
        """Return the configured workbook path."""
        return self.output_dir / self.excel_filename
