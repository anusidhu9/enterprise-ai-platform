"""Runtime LLM settings (provider, model, effort).

Changes are process-local and reset on restart; the environment holds the
defaults. Credentials are never accepted here: they stay in the environment.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.llm import factory
from app.schemas.api import LLMSettingsUpdate

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/llm", summary="Active LLM configuration")
def get_llm_settings() -> dict[str, Any]:
    return _describe()


@router.put("/llm", summary="Change provider, model, effort or limits at runtime")
def update_llm_settings(body: LLMSettingsUpdate) -> dict[str, Any]:
    changes = body.model_dump(exclude_none=True)
    candidate = factory.candidate_config(**changes)
    # Fail now (missing credentials, Ollama down, model not pulled) rather than on the next call.
    factory.build_provider(candidate).verify()
    factory.update_config(**changes)
    return _describe()


@router.post("/llm/reset", summary="Restore the configuration from the environment")
def reset_llm_settings() -> dict[str, Any]:
    factory.reset_config()
    return _describe()


def _describe() -> dict[str, Any]:
    return {**factory.config_as_dict(), "providers": list(factory.PROVIDERS),
            "overridden": factory.current_config() != factory.default_config(),
            "ollama": factory.ollama_status()}
