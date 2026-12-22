"""Validated application settings loaded from environment variables or a dotenv file."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from anpr.application.consensus import ConsensusStrategy
from anpr.core.paths import validate_excel_filename
from anpr.domain.registration import INDIAN_PREFIXES

Device = Annotated[str, StringConstraints(pattern=r"^(auto|cpu|cuda(?::[0-9]+)?)$")]
Confidence = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
StatePrefix = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]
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
    # One smaller-scale still-image retry for close-up plates. Zero disables it.
    image_detection_retry_size: Annotated[int, Field(ge=0, multiple_of=32)] = 192
    image_detection_retry_confidence: Confidence = 0.50

    ocr_confidence: Confidence = 0.50
    ocr_provider: Literal["easyocr", "easyocr_crop", "paddleocr"] = "paddleocr"
    ocr_device: Device = "cpu"
    ocr_model_dir: Path = Path("models/easyocr")
    paddle_ocr_model_dir: Path = Path("models/paddleocr/en_PP-OCRv5_mobile_rec_infer")
    paddle_ocr_python: Path = Path(".runtime/paddle-ocr/Scripts/python.exe")
    paddle_ocr_startup_timeout_seconds: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 60
    paddle_ocr_request_timeout_seconds: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 30
    ocr_preprocess_target_height: Annotated[int, Field(ge=1)] = 64
    ocr_preprocess_max_width: Annotated[int, Field(ge=1)] = 1024
    ocr_preprocess_grayscale: bool = False
    ocr_preprocess_clahe: bool = False
    ocr_preprocess_denoise: bool = False
    ocr_preprocess_sharpen: bool = False
    ocr_preprocess_adaptive_threshold: bool = False

    registration_state_prefixes: frozenset[StatePrefix] | None = None
    registration_allow_bharat: bool = True
    registration_minimum_confidence: Confidence = 0.95
    registration_automatic_acceptance: bool = False
    registration_refinement_enabled: bool = True
    registration_refinement_horizontal_padding: Confidence = 0.08
    registration_refinement_vertical_padding: Confidence = 0.03

    frame_sampling_interval: Annotated[int, Field(ge=1)] = 1
    plate_crop_padding: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] = 0.05
    duplicate_suppression_window_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 5.0
    tracking_iou_threshold: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.30
    tracking_max_gap_seconds: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 0.75
    tracking_max_gap_source_frames: Annotated[int, Field(ge=1)] = 30
    tracking_max_active_tracks: Annotated[int, Field(ge=1, le=1024)] = 128
    track_observation_history: Annotated[int, Field(ge=2, le=200)] = 24
    track_consensus_minimum_support: Annotated[int, Field(ge=2)] = 2
    track_consensus_strategy: ConsensusStrategy = ConsensusStrategy.MAJORITY

    input_dir: Path = Path("input")
    output_dir: Path = Path("output")
    excel_filename: str = "recognitions.xlsx"
    excel_overwrite: bool = False
    log_level: LogLevel = "INFO"

    @model_validator(mode="after")
    def validate_consensus_history(self) -> "Settings":
        if self.track_consensus_minimum_support > self.track_observation_history:
            raise ValueError("Track observation history must accommodate minimum consensus support")
        return self

    @field_validator("model_path")
    @classmethod
    def validate_model_path(cls, path: Path) -> Path:
        if path.suffix.lower() != ".pt":
            raise ValueError("model path must refer to a .pt checkpoint")
        if path.exists() and not path.is_file():
            raise ValueError("model path must refer to a file")
        return path

    @field_validator("input_dir", "output_dir", "ocr_model_dir", "paddle_ocr_model_dir")
    @classmethod
    def validate_directory(cls, path: Path) -> Path:
        if path.exists() and not path.is_dir():
            raise ValueError("directory path must refer to a directory")
        return path

    @field_validator("excel_filename")
    @classmethod
    def validate_excel_filename(cls, filename: str) -> str:
        return validate_excel_filename(filename)

    @property
    def enabled_registration_prefixes(self) -> frozenset[str]:
        """Resolve the optional local prefix list, retaining an explicitly empty list."""
        if self.registration_state_prefixes is None:
            return INDIAN_PREFIXES
        return self.registration_state_prefixes

    @property
    def excel_output_path(self) -> Path:
        """Return the configured workbook path."""
        return self.output_dir / self.excel_filename
