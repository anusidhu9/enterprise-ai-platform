"""Liveness / readiness endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.config import get_settings
from app.llm.factory import current_config

router = APIRouter(tags=["health"])


@router.get("/health", summary="Service health and active LLM provider")
def health() -> dict:
    settings = get_settings()
    llm = current_config()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "llm_provider": llm.provider,
        "llm_model": llm.model,
    }
