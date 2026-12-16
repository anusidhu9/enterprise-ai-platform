"""Shared FastAPI dependencies."""

from __future__ import annotations

import hmac

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.database import get_db
from app.llm.gateway import LLMGateway, get_gateway


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Optional shared-secret auth. Disabled when API_AUTH_KEY is unset."""
    if settings.api_auth_key is None:
        return
    expected = settings.api_auth_key.get_secret_value()
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header.",
        )


def get_llm(db: Session = Depends(get_db)) -> LLMGateway:
    return get_gateway(db)


DbSession = Depends(get_db)
