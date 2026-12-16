"""Provider construction and runtime configuration.

Defaults come from environment settings; the Settings page can change the
provider, model and effort at runtime (process-local, reset on restart). API
keys are never accepted through the API: credentials stay in the environment.
"""

from __future__ import annotations

import os
import threading
from dataclasses import asdict, dataclass, replace
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import LLMConfigurationError
from app.llm.base import LLMProvider
from app.llm.mock_provider import MockProvider


@dataclass(frozen=True)
class LLMRuntimeConfig:
    provider: str
    model: str
    effort: str
    max_tokens: int
    enable_fallbacks: bool


_lock = threading.Lock()
_override: LLMRuntimeConfig | None = None
_cache: dict[LLMRuntimeConfig, LLMProvider] = {}


def default_config() -> LLMRuntimeConfig:
    s = get_settings()
    return LLMRuntimeConfig(
        provider=s.llm_provider,
        model=s.llm_model,
        effort=s.llm_effort,
        max_tokens=s.llm_max_tokens,
        enable_fallbacks=s.llm_enable_fallbacks,
    )


def current_config() -> LLMRuntimeConfig:
    return _override or default_config()


def update_config(**changes: Any) -> LLMRuntimeConfig:
    global _override
    clean = {k: v for k, v in changes.items() if v is not None}
    with _lock:
        _override = replace(current_config(), **clean)
    return _override


def reset_config() -> None:
    global _override
    with _lock:
        _override = None
        _cache.clear()


def anthropic_credentials_available() -> bool:
    """Best-effort check: an explicit key, a token, or an `ant` CLI profile."""
    s = get_settings()
    if s.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return True
    home = os.path.expanduser("~")
    return os.path.isdir(os.path.join(home, ".config", "anthropic"))


def build_provider(config: LLMRuntimeConfig | None = None) -> LLMProvider:
    config = config or current_config()
    with _lock:
        if config in _cache:
            return _cache[config]
        if config.provider == "mock":
            provider: LLMProvider = MockProvider()
        elif config.provider == "anthropic":
            from app.llm.anthropic_provider import AnthropicProvider

            s = get_settings()
            if not anthropic_credentials_available():
                raise LLMConfigurationError(
                    "No Anthropic credentials found. Set ANTHROPIC_API_KEY in .env or run "
                    "`ant auth login`, or switch LLM_PROVIDER to 'mock'."
                )
            provider = AnthropicProvider(
                model=config.model,
                api_key=s.anthropic_api_key.get_secret_value() if s.anthropic_api_key else None,
                max_tokens=config.max_tokens,
                effort=config.effort,
                timeout=s.llm_timeout_seconds,
                enable_fallbacks=config.enable_fallbacks,
            )
        else:  # pragma: no cover - guarded by Literal validation
            raise LLMConfigurationError(f"Unknown LLM provider '{config.provider}'.")
        _cache[config] = provider
        return provider


def config_as_dict() -> dict[str, Any]:
    data = asdict(current_config())
    data["anthropic_credentials_available"] = anthropic_credentials_available()
    return data
