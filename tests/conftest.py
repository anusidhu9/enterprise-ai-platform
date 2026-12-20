"""Shared pytest fixtures.

Every test gets an isolated SQLite database in a temp directory and the LLM
provider is forced to ``mock`` so the suite never needs network, credentials or
a local model server.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("API_AUTH_KEY", "")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Port 9 (discard) refuses at once: no test talks to a real Ollama server.
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")

    from app.core.config import get_settings
    from app.db.database import configure_database

    from app.llm.factory import reset_config

    get_settings.cache_clear()
    reset_config()
    configure_database()
    yield
    reset_config()  # runtime LLM overrides are process-global
    get_settings.cache_clear()


@pytest.fixture
def db_session():
    from app.db.database import init_db, session_factory

    init_db()
    session = session_factory()()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE_DIR
