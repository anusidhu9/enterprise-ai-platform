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


PROVIDERS = ("mock", "anthropic", "ollama")


def default_model(provider: str) -> str:
    """The model a provider uses unless one is chosen: Ollama has its own setting."""
    s = get_settings()
    return s.ollama_model if provider == "ollama" else s.llm_model


def default_config() -> LLMRuntimeConfig:
    s = get_settings()
    return LLMRuntimeConfig(
        provider=s.llm_provider,
        model=default_model(s.llm_provider),
        effort=s.llm_effort,
        max_tokens=s.llm_max_tokens,
        enable_fallbacks=s.llm_enable_fallbacks,
    )


def current_config() -> LLMRuntimeConfig:
    return _override or default_config()


def candidate_config(**changes: Any) -> LLMRuntimeConfig:
    """The configuration ``changes`` would produce. Switching provider without
    naming a model selects that provider's default model."""
    clean = {k: v for k, v in changes.items() if v is not None}
    current = current_config()
    if clean.get("provider", current.provider) != current.provider and "model" not in clean:
        clean["model"] = default_model(clean["provider"])
    return replace(current, **clean)


def update_config(**changes: Any) -> LLMRuntimeConfig:
    global _override
    with _lock:
        _override = candidate_config(**changes)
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
        elif config.provider == "ollama":
            from app.llm.ollama_provider import OllamaProvider

            s = get_settings()
            provider = OllamaProvider(
                model=config.model,
                base_url=s.ollama_base_url,
                max_tokens=config.max_tokens,
                num_ctx=s.ollama_num_ctx,
                timeout=s.llm_timeout_seconds,
            )
        else:  # pragma: no cover - guarded by Literal validation
            raise LLMConfigurationError(f"Unknown LLM provider '{config.provider}'.")
        _cache[config] = provider
        return provider


def config_as_dict() -> dict[str, Any]:
    data = asdict(current_config())
    data["anthropic_credentials_available"] = anthropic_credentials_available()
    data["default_models"] = {p: default_model(p) for p in PROVIDERS}
    return data


def ollama_status() -> dict[str, Any]:
    """Whether the configured Ollama server answers, and which models it has."""
    from app.llm.ollama_provider import OllamaProvider

    s = get_settings()
    probe = OllamaProvider(model=s.ollama_model, base_url=s.ollama_base_url, timeout=5.0)
    try:
        return {"base_url": s.ollama_base_url, "reachable": True, "models": probe.installed_models()}
    except LLMConfigurationError:
        return {"base_url": s.ollama_base_url, "reachable": False, "models": []}
