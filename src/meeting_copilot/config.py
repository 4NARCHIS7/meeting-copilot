"""Application settings with a strict whitelist of environment variables.

Every setting comes from an ``MC_*`` environment variable or from ``.env``.
Unknown ``MC_*`` names are an error, not silently ignored: a typo in a variable
name must fail loudly instead of falling back to a default without anyone noticing.
"""

from __future__ import annotations

import ipaddress
import os
from enum import StrEnum
from pathlib import Path

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PREFIX = "MC_"


class ConfigError(RuntimeError):
    """Raised when the configuration is invalid or contains unknown variables."""


class Mode(StrEnum):
    LOCAL = "local"
    DEMO = "demo"


class STTEngineName(StrEnum):
    FAKE = "fake"
    WHISPER_MLX = "whisper-mlx"
    NEMOTRON_MLX = "nemotron-mlx"


class EmbeddingModelName(StrEnum):
    E5_SMALL = "e5-small"
    FAKE = "fake"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=".env",
        env_file_encoding="utf-8",
        # Unknown keys in .env are rejected by pydantic itself.
        extra="forbid",
        frozen=True,
    )

    mode: Mode = Mode.LOCAL
    data_dir: Path = Path("data")
    stt_engine: STTEngineName = STTEngineName.WHISPER_MLX
    stt_language: str = Field(default="ru", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    glossary_path: Path | None = None
    embedding_model: EmbeddingModelName = EmbeddingModelName.E5_SMALL
    max_document_mb: int = Field(default=20, ge=1, le=200)
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8765, ge=1, le=65535)
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR)$")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "meeting_copilot.sqlite3"

    @model_validator(mode="after")
    def _local_mode_binds_loopback_only(self) -> Settings:
        # Personal mode holds real meetings: never expose it on the network by accident.
        if self.mode is Mode.LOCAL and not _is_loopback(self.api_host):
            raise ValueError(
                f"MC_API_HOST={self.api_host!r} is not a loopback address; "
                "in local mode the API may listen on 127.0.0.1 / ::1 / localhost only"
            )
        return self


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def allowed_env_names() -> frozenset[str]:
    return frozenset(ENV_PREFIX + name.upper() for name in Settings.model_fields)


def unknown_env_names(environ: dict[str, str] | None = None) -> list[str]:
    env = os.environ if environ is None else environ
    allowed = allowed_env_names()
    return sorted(k for k in env if k.upper().startswith(ENV_PREFIX) and k.upper() not in allowed)


def load_settings(**overrides: object) -> Settings:
    """Build settings, failing on unknown ``MC_*`` variables or invalid values."""
    unknown = unknown_env_names()
    if unknown:
        raise ConfigError(
            "Unknown environment variables: "
            + ", ".join(unknown)
            + ". Allowed: "
            + ", ".join(sorted(allowed_env_names()))
        )
    try:
        return Settings(**overrides)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
