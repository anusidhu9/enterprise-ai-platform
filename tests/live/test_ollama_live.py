"""Live checks against a real model served by Ollama.

Opt-in and slow (a few minutes on a laptop): ``pytest -m live``. They are
excluded from the default run and from CI, and skip when Ollama is not
reachable or the model is not installed.

The mock provider never reads the JSON schema, so only a real model catches
problems in what is sent to it (such as a field missing from the schema).
Assertions check structure and facts that the sample documents state
plainly, not wording, so they hold for any reasonable model.
"""

from __future__ import annotations

import os
from functools import lru_cache

import httpx
import pytest

# Read before the shared fixtures point OLLAMA_BASE_URL at a closed port.
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
API = "/api/v1"

pytestmark = pytest.mark.live


@lru_cache(maxsize=1)
def _unavailable() -> str | None:
    """Why the live tests cannot run, or None when they can."""
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return f"Ollama is not reachable at {OLLAMA_URL}"
    names = {m.get("name") for m in tags.get("models", [])}
    wanted = OLLAMA_MODEL if ":" in OLLAMA_MODEL else f"{OLLAMA_MODEL}:latest"
    if OLLAMA_MODEL not in names and wanted not in names:
        return f"model {OLLAMA_MODEL} is not installed (ollama pull {OLLAMA_MODEL})"
    return None


@pytest.fixture(autouse=True)
def _use_ollama(monkeypatch):
    if reason := _unavailable():
        pytest.skip(reason)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", OLLAMA_URL)
    monkeypatch.setenv("OLLAMA_MODEL", OLLAMA_MODEL)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "600")  # local models can be slow

    from app.core.config import get_settings
    from app.llm.factory import reset_config

    get_settings.cache_clear()
    reset_config()


def _ok(resp: httpx.Response, status: int = 200) -> dict:
    assert resp.status_code == status, resp.text
    return resp.json()


def _upload_meeting_notes(client, sample_dir) -> int:
    data = (sample_dir / "meeting_notes.txt").read_bytes()
    doc = _ok(client.post(f"{API}/documents", files={"file": ("meeting_notes.txt", data, "text/plain")}), 201)
    return doc["document"]["id"]


def test_provider_is_active(client):
    health = _ok(client.get(f"{API}/health"))
    assert (health["llm_provider"], health["llm_model"]) == ("ollama", OLLAMA_MODEL)


def test_content_generation(client):
    out = _ok(client.post(f"{API}/content/generate", json={
        "content_type": "email", "topic": "the Atlas pilot launch", "tone": "friendly",
        "key_points": ["Pilot starts in March"], "recipient_name": "Maria"}))
    assert len(out["content"].split()) > 20 and "Maria" in out["content"]
    assert out["usage"]["provider"] == "ollama"


def test_structured_extraction(client, sample_dir):
    text = (sample_dir / "meeting_notes.txt").read_text(encoding="utf-8")
    entities = _ok(client.post(f"{API}/extraction/entities", json={"text": text}))["data"]
    assert entities["summary"] and entities["key_points"]
    # DatedEvent.description once went missing from the schema; a real model exposed it.
    assert all(e["date"] and e["description"] for e in entities["important_dates"])

    fields = _ok(client.post(f"{API}/extraction/custom", json={"text": text, "fields": [
        {"name": "launch_date", "type": "string"}, {"name": "marketing_budget", "type": "number"}]}))["data"]
    assert fields["marketing_budget"] == 120000
    assert "15 September" in fields["launch_date"] or "2026-09-15" in fields["launch_date"]

    label = _ok(client.post(f"{API}/extraction/classify", json={
        "text": "My invoice was charged twice and I need a refund urgently.",
        "categories": ["billing", "technical support", "sales"]}))["data"]
    assert label["category"] == "billing"


def test_document_analysis_and_questions(client, sample_dir):
    doc_id = _upload_meeting_notes(client, sample_dir)
    analysis = _ok(client.post(f"{API}/documents/{doc_id}/analyze"))["analysis"]
    assert analysis["title"] and analysis["summary"] and analysis["key_points"]

    answer = _ok(client.post(f"{API}/documents/{doc_id}/ask",
                             json={"question": "What is the marketing budget for the launch?"}))["data"]
    assert answer["answerable"] and "120,000" in answer["answer"]
    assert answer["supporting_quotes"]


def test_assistant_conversation_uses_document(client, sample_dir):
    doc_id = _upload_meeting_notes(client, sample_dir)
    conv = _ok(client.post(f"{API}/assistant/conversations", json={"document_id": doc_id}), 201)
    reply = _ok(client.post(f"{API}/assistant/conversations/{conv['id']}/messages",
                            json={"message": "What is the marketing budget for the launch?"}))
    assert "120,000" in str(reply)


def test_workflow_runs_every_step(client):
    triage = next(w for w in _ok(client.get(f"{API}/workflows")) if w["name"] == "Support Ticket Triage")
    run = _ok(client.post(f"{API}/workflows/{triage['id']}/runs", json={"input_text": (
        "URGENT: our production dashboard is down and blocks the sales team. "
        "Invoice INV-7781 for $4,200 was also charged twice.")}), 201)
    assert run["status"] == "completed", run.get("error")


def test_dataset_insights(client, sample_dir):
    data = (sample_dir / "sales_2025.csv").read_bytes()
    ds = _ok(client.post(f"{API}/datasets", files={"file": ("sales_2025.csv", data, "text/csv")}), 201)
    insights = _ok(client.post(f"{API}/datasets/{ds['dataset']['id']}/insights"))["data"]
    assert insights["headline"] and insights["insights"]
    assert all(i["title"] for i in insights["insights"])


def test_usage_is_recorded_at_zero_cost(client):
    _ok(client.post(f"{API}/content/rewrite", json={"text": "hey we need the report asap", "style": "formal"}))
    usage = _ok(client.get(f"{API}/usage/overview"))["usage_30d"]
    assert usage["calls"] == 1 and usage["errors"] == 0 and usage["cost_usd"] == 0
