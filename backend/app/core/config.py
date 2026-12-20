"""Application configuration loaded from environment variables / `.env`.

All settings are validated by Pydantic at startup so misconfiguration fails fast
with a clear message instead of surfacing later as an obscure runtime error.
Secrets (API keys) are typed as ``SecretStr`` so they never appear in logs or
``repr`` output.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

Effort = Literal["low", "medium", "high", "xhigh", "max"]
ProviderName = Literal["mock", "anthropic", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "Enterprise AI Platform"
    app_version: str = "1.0.0"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'enterprise_ai.db').as_posix()}"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    max_upload_mb: int = Field(default=20, ge=1, le=200)

    # --- LLM ---
    llm_provider: ProviderName = "ollama"
    llm_model: str = "claude-opus-5-5"
    llm_max_tokens: int = Field(default=16000, ge=256, le=128000)
    llm_effort: Effort = "medium"
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    llm_enable_fallbacks: bool = True
    anthropic_api_key: SecretStr | None = None

    # --- Ollama (local models) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_num_ctx: int = Field(default=16384, ge=2048, le=1_048_576)

    llm_input_cost_per_mtok: float = Field(default=4.0, ge=0)
    llm_output_cost_per_mtok: float = Field(default=20.0, ge=0)

    # --- API security ---
    api_auth_key: SecretStr | None = None
    cors_origins: str = "http://localhost:8501"

    # --- Frontend ---
    backend_url: str = "http://localhost:8000"

    @field_validator("upload_dir", mode="after")
    @classmethod
    def _resolve_upload_dir(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("database_url", mode="after")
    @classmethod
    def _resolve_sqlite_path(cls, value: str) -> str:
        # Make relative SQLite paths relative to the project root, not the CWD.
        prefix = "sqlite:///"
        if value.startswith(prefix) and not value.startswith(prefix + "/"):
            raw = value[len(prefix):]
            if raw != ":memory:" and not Path(raw).is_absolute():
                return prefix + (PROJECT_ROOT / raw).resolve().as_posix()
        return value

    @field_validator("anthropic_api_key", "api_auth_key", mode="before")
    @classmethod
    def _empty_secret_is_none(cls, value: object) -> object:
        return None if value in ("", None) else value

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
