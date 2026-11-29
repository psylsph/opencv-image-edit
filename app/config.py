"""Application configuration via pydantic-settings.

All settings are read from environment variables (or .env file).
Use `get_settings()` to access the cached singleton.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    log_level: str = "INFO"

    # Image limits
    max_image_size_mb: int = Field(default=10, gt=0, le=100)
    max_image_dimension: int = Field(default=1536, gt=64, le=8192)

    # Model paths and lifecycle
    model_dir: Path = Path("./models")
    model_idle_timeout_seconds: int = Field(default=180, ge=1, le=3600)
    # Memory the stage cache (earlier runs' intermediate images) may hold; 0 turns it off.
    stage_cache_mb: int = Field(default=768, ge=0, le=8192)

    # Image generation: only in images built on a host with a suitable GPU (scripts/detect_gpu.py sets the build arg,
    # the Dockerfile bakes it in as IMAGEGEN_BACKEND). "none" = not built in.
    imagegen_backend: str = "none"
    # A Hugging Face repo id (downloaded into model_dir/imagegen at that revision) or a local diffusers directory.
    imagegen_model: str = "black-forest-labs/FLUX.2-klein-4B"
    imagegen_revision: str = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    # Optional LoRA fused into the transformer: a local .safetensors file or a Hugging Face repo id. Empty = none.
    # A repo id needs imagegen_lora_file (the .safetensors to download); a local path works offline.
    imagegen_lora: str = ""
    imagegen_lora_file: str = ""
    imagegen_lora_revision: str = "main"
    imagegen_lora_scale: float = Field(default=1.0, ge=0.0, le=2.0)

    # Metrics
    enable_metrics: bool = True
    metrics_port: int = 9090

    # Pipeline limits
    blur_strength_max: int = Field(default=50, gt=0, le=50)
    grain_intensity_max: float = Field(default=1.0, gt=0.0, le=2.0)

    # App metadata
    app_version: str = "1.25.0"
    app_name: str = "opencv-image-edit"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got {v!r}")
        return v_upper

    @field_validator("imagegen_backend")
    @classmethod
    def validate_imagegen_backend(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in {"none", "rocm", "cuda"}:
            raise ValueError(f"imagegen_backend must be none, rocm or cuda, got {v!r}")
        return v

    @field_validator("model_dir")
    @classmethod
    def validate_model_dir(cls, v: Path) -> Path:
        return Path(v).expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings singleton."""
    return Settings()
