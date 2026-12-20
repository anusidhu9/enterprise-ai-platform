"""Thin HTTP client for the backend API.

The frontend never imports backend code: it talks to the API like any other
client would. Errors come back as ``ApiError`` carrying the backend's
consistent error body (code, message, details), so pages can show the real
reason instead of a stack trace.

``set_client`` lets tests inject Starlette's ``TestClient`` (an ``httpx.Client``)
so every page can be exercised against the real backend in-process.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

API_PREFIX = "/api/v1"
DEFAULT_TIMEOUT = httpx.Timeout(180.0, connect=5.0)  # LLM calls can take a while

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

_override: httpx.Client | None = None
_client: httpx.Client | None = None


class ApiError(Exception):
    def __init__(self, message: str, *, status: int = 0, code: str = "error",
                 details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.details = details or {}

    def describe(self) -> str:
        """Message plus field-level problems, for display."""
        errors = self.details.get("errors") or []
        lines = [self.message]
        for e in errors[:8]:
            if isinstance(e, dict):
                field = e.get("field") or ""
                lines.append(f"- {field + ': ' if field else ''}{e.get('message', e)}")
            else:
                lines.append(f"- {e}")
        return "\n".join(lines)


@lru_cache(maxsize=1)
def _dotenv() -> dict[str, str]:
    """KEY=VALUE pairs from the project's .env (shared with the backend), if present."""
    values: dict[str, str] = {}
    if ENV_FILE.is_file():
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.split(" #", 1)[0].strip().strip('"').strip("'")
    return values


def setting(name: str, default: str = "") -> str:
    """Process environment first, then .env, then the default."""
    return os.getenv(name) or _dotenv().get(name) or default


def backend_url() -> str:
    return setting("BACKEND_URL", "http://localhost:8000").rstrip("/")


def set_client(client: httpx.Client | None) -> None:
    global _override
    _override = client


def _http() -> httpx.Client:
    global _client
    if _override is not None:
        return _override
    if _client is None:
        headers = {}
        if key := setting("API_AUTH_KEY"):
            headers["X-API-Key"] = key
        _client = httpx.Client(base_url=backend_url(), timeout=DEFAULT_TIMEOUT, headers=headers)
    return _client


def request(method: str, path: str, **kwargs: Any) -> Any:
    try:
        resp = _http().request(method, API_PREFIX + path, **kwargs)
    except httpx.TimeoutException as exc:
        raise ApiError("The backend took too long to respond.", code="timeout") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the backend at {backend_url()}. Is it running?",
                       code="unreachable") from exc
    if resp.status_code == 204:
        return None
    try:
        body = resp.json()
    except ValueError:
        body = None
    if resp.is_error:
        err = (body or {}).get("error", {}) if isinstance(body, dict) else {}
        raise ApiError(err.get("message") or f"Request failed ({resp.status_code}).",
                       status=resp.status_code, code=err.get("code", "http_error"),
                       details=err.get("details"))
    return body


def get(path: str, **params: Any) -> Any:
    return request("GET", path, params={k: v for k, v in params.items() if v is not None})


def post(path: str, json: Any = None, **kwargs: Any) -> Any:
    return request("POST", path, json=json, **kwargs)


def put(path: str, json: Any = None) -> Any:
    return request("PUT", path, json=json)


def patch(path: str, json: Any = None) -> Any:
    return request("PATCH", path, json=json)


def delete(path: str) -> None:
    request("DELETE", path)


def upload(path: str, filename: str, data: bytes, mime: str = "application/octet-stream") -> Any:
    return request("POST", path, files={"file": (filename, data, mime)})
