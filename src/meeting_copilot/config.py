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
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, model_validator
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
    GIGAAM = "gigaam"  # GigaAM-v4 on the CPU, needs the gigaam extra; the default (ADR 0009)


class EmbeddingModelName(StrEnum):
    E5_SMALL = "e5-small"
    FAKE = "fake"


class LLMProviderName(StrEnum):
    FAKE = "fake"  # deterministic, offline: tests and demos without a model
    OLLAMA = "ollama"  # local models through Ollama's OpenAI-compatible API, free
    OPENAI_COMPATIBLE = "openai-compatible"  # any other /v1/chat/completions API
    GEMINI = "gemini"  # Google Gemini through its OpenAI-compatible endpoint
    OPENROUTER = "openrouter"  # many vendors' models behind one key (OpenAI-compatible)
    CLAUDE = "claude"  # Anthropic API, native citations


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=".env",
        env_file_encoding="utf-8",
        # Unknown keys in .env are rejected by pydantic itself.
        extra="forbid",
        # "MC_LLM_MODEL=" (as in .env.example) means "not set", not an empty string.
        env_ignore_empty=True,
        frozen=True,
    )

    mode: Mode = Mode.LOCAL
    data_dir: Path = Path("data")
    stt_engine: STTEngineName = STTEngineName.GIGAAM  # ADR 0009
    stt_language: str = Field(default="ru", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    glossary_path: Path | None = None
    # Tell the people on the other side apart by voice (ADR 0013).
    speakers: bool = True
    embedding_model: EmbeddingModelName = EmbeddingModelName.E5_SMALL
    max_document_mb: int = Field(default=20, ge=1, le=200)
    max_audio_mb: int = Field(default=200, ge=1, le=2000)

    # Answering questions (stage 3)
    llm_provider: LLMProviderName = LLMProviderName.CLAUDE  # same as .env.example
    llm_model: str | None = Field(default=None, max_length=200)  # None: provider default
    llm_base_url: str | None = Field(default=None, pattern=r"^https?://")
    # Keys per provider, so switching MC_LLM_PROVIDER (or `--provider`) needs no other edits.
    # MC_LLM_API_KEY is the fallback for any provider. SecretStr: never printed or logged.
    gemini_api_key: SecretStr | None = None
    claude_api_key: SecretStr | None = None  # Claude also finds ANTHROPIC_API_KEY itself
    openrouter_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None
    # Thinking depth for OpenAI-compatible reasoning models; gemini defaults to "low".
    llm_reasoning_effort: str | None = Field(
        default=None, pattern=r"^(none|minimal|low|medium|high|xhigh)$"
    )
    llm_max_output_tokens: int = Field(default=800, ge=64, le=4000)
    llm_timeout_s: float = Field(default=60.0, gt=0, le=600)
    # Retries on overload / rate limits (429, 5xx) before any text is shown, with backoff.
    llm_max_retries: int = Field(default=3, ge=0, le=8)
    llm_daily_budget_usd: float = Field(default=1.0, ge=0)
    llm_price_input_per_mtok: float | None = Field(default=None, ge=0)  # for unknown models
    llm_price_output_per_mtok: float | None = Field(default=None, ge=0)
    rag_top_k: int = Field(default=6, ge=1, le=20)
    # Refuse without calling the model when the best vector similarity is below this and
    # there is no strong word match. None: the value calibrated for the embedding model
    # (kb.embeddings.CALIBRATED_MIN_COSINE), no threshold for unknown models.
    rag_min_cosine: float | None = Field(default=None, ge=0, le=1)
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8765, ge=1, le=65535)
    # Addresses whose X-Forwarded-For / -Proto headers are trusted (the reverse proxy),
    # comma-separated, "*" = any. The client address drives the demo's rate limits.
    forwarded_allow_ips: str = Field(default="127.0.0.1", max_length=500)
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR)$")

    # Public demo (stage 5), used only when mode = demo.
    # Signs the anonymous visitor cookie: 32+ random characters, kept out of git.
    demo_secret: SecretStr | None = None
    demo_sandbox_ttl_hours: int = Field(default=24, ge=1, le=168)
    # Questions that reach the model, per visitor and day; the example questions are free.
    # One IP address may ask three times as many (several visitors behind one office NAT).
    demo_questions_per_day: int = Field(default=20, ge=0, le=1000)
    demo_requests_per_minute: int = Field(default=30, ge=1, le=1000)  # writes, per IP
    demo_max_streams: int = Field(default=20, ge=1, le=200)  # open SSE streams, all visitors
    demo_max_documents: int = Field(default=5, ge=0, le=100)  # per visitor
    demo_max_chunks: int = Field(default=300, ge=1, le=10_000)  # per visitor: CPU for embeddings
    # Documents per IP address and day: without a cookie every request is a new visitor,
    # so per-visitor limits alone would let one address fill the disk sandbox by sandbox.
    demo_uploads_per_day: int = Field(default=20, ge=0, le=1000)
    # Search fragments of all visitors together: bounds the database and the vectors in RAM.
    demo_max_total_chunks: int = Field(default=10_000, ge=1, le=1_000_000)
    # Audio upload in the demo: off, speech-to-text on the server would cost money / CPU.
    demo_audio_upload: bool = False

    # Connected folders (ADR 0007), local mode only: folders are connected with
    # `mc folders add`, never by these settings and never from the web UI.
    folders_watch: bool = True  # `mc serve` keeps connected folders in step while it runs
    folders_rescan_minutes: int = Field(default=10, ge=0, le=1440)  # full pass; 0 = never
    folders_max_file_mb: int = Field(default=50, ge=1, le=500)
    folders_max_files: int = Field(default=20_000, ge=1, le=500_000)  # per folder
    folders_parse_timeout_s: float = Field(default=60.0, ge=5, le=600)  # per file and page
    folders_ocr: bool = True  # recognise scans and pictures (macOS with the ocr extra)
    folders_ocr_max_pages: int = Field(default=30, ge=1, le=300)  # per document
    # Vision language codes, comma-separated, most likely first (up to 4).
    folders_ocr_languages: str = Field(
        default="ru-RU,en-US", pattern=r"^[a-z]{2,3}-[A-Za-z]{2,4}(,[a-z]{2,3}-[A-Za-z]{2,4}){0,3}$"
    )

    # Post-call HITL agent (GitHub Issues only, local mode only).
    github_token: SecretStr | None = None
    github_repo: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    github_api_url: str = Field(default="https://api.github.com", pattern=r"^https?://")
    github_default_labels: str = Field(default="meeting-action", max_length=300)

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

    @model_validator(mode="after")
    def _github_token_goes_over_https(self) -> Settings:
        # The token travels with every request: plain http only to a server on this machine.
        url = urlsplit(self.github_api_url)
        if url.scheme != "https" and not _is_loopback(url.hostname or ""):
            raise ValueError(
                f"MC_GITHUB_API_URL={self.github_api_url!r} must be https "
                "(plain http is allowed for localhost only)"
            )
        return self

    @model_validator(mode="after")
    def _demo_mode_needs_a_secret(self) -> Settings:
        if self.mode is Mode.DEMO:
            secret = self.demo_secret.get_secret_value() if self.demo_secret else ""
            if len(secret) < 32:
                raise ValueError(
                    "MC_DEMO_SECRET must be set to 32+ random characters in demo mode, e.g. "
                    "python -c 'import secrets; print(secrets.token_urlsafe(32))'"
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
