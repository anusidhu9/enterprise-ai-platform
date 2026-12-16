"""End-to-end tests of the assistant, content, extraction and history APIs (mock provider)."""

import pytest

pytestmark = pytest.mark.integration

API = "/api/v1"
TEXT = (
    "Project Atlas Kickoff\n"
    "On 3 February 2026, Maria Lopez from Northwind Traders met the operations team in Chicago. "
    "The budget is $250,000 and the target is a 15% cost reduction. The team agreed to start a "
    "pilot in March. David will send the vendor shortlist by 20 February 2026. "
    "Contact maria.lopez@northwind.com for questions.\n"
    "Invoice Number: INV-2041\n"
)


# ----------------------------------------------------------- assistant ---
def test_conversation_lifecycle_with_memory(client):
    conv = client.post(f"{API}/assistant/conversations", json={"persona": "analyst"}).json()
    cid = conv["id"]
    assert conv["title"] == "New conversation" and conv["message_count"] == 0

    first = client.post(f"{API}/assistant/conversations/{cid}/messages",
                        json={"message": f"Summarize this: {TEXT}"})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["reply"]["role"] == "assistant" and body["reply"]["content"]
    assert body["usage"]["provider"] == "mock"

    second = client.post(f"{API}/assistant/conversations/{cid}/messages",
                         json={"message": "What did I ask you earlier?"}).json()
    assert "Summarize this" in second["reply"]["content"]  # history was replayed

    detail = client.get(f"{API}/assistant/conversations/{cid}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["title"].startswith("Summarize this")  # auto-titled from the first message

    listed = client.get(f"{API}/assistant/conversations").json()
    assert listed[0]["id"] == cid and listed[0]["message_count"] == 4

    renamed = client.patch(f"{API}/assistant/conversations/{cid}", json={"title": "Atlas"}).json()
    assert renamed["title"] == "Atlas"

    assert client.delete(f"{API}/assistant/conversations/{cid}").status_code == 204
    missing = client.get(f"{API}/assistant/conversations/{cid}")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"


def test_chat_answers_from_attached_document(client):
    from app.db.database import session_factory
    from app.db.models import Document

    with session_factory()() as db:
        doc = Document(filename="atlas.txt", file_type="txt", size_bytes=len(TEXT), word_count=60, text=TEXT)
        db.add(doc)
        db.commit()
        doc_id = doc.id

    cid = client.post(f"{API}/assistant/conversations", json={"document_id": doc_id}).json()["id"]
    reply = client.post(f"{API}/assistant/conversations/{cid}/messages",
                        json={"message": "What is the budget?"}).json()["reply"]["content"]
    assert "$250,000" in reply

    bad = client.post(f"{API}/assistant/conversations", json={"document_id": 9999})
    assert bad.status_code == 404


def test_chat_validation_and_unknown_conversation(client):
    cid = client.post(f"{API}/assistant/conversations", json={}).json()["id"]
    blank = client.post(f"{API}/assistant/conversations/{cid}/messages", json={"message": "   "})
    assert blank.status_code == 422 and blank.json()["error"]["code"] == "invalid_request"
    assert client.post(f"{API}/assistant/conversations/999/messages",
                       json={"message": "hi"}).status_code == 404


# ------------------------------------------------------------- content ---
def test_generate_email(client):
    resp = client.post(f"{API}/content/generate", json={
        "content_type": "email", "topic": "the Atlas pilot launch", "tone": "friendly",
        "key_points": ["Pilot starts in March", "  "], "recipient_name": "Maria",
    })
    assert resp.status_code == 200, resp.text
    content = resp.json()["content"]
    assert content.startswith("Subject:") and "Maria" in content and "Pilot starts in March." in content


@pytest.mark.parametrize("path,payload", [
    ("rewrite", {"text": "hey we gonna need the report asap, thx", "style": "formal"}),
    ("summarize", {"text": TEXT, "length": "short"}),
])
def test_rewrite_and_summarize(client, path, payload):
    resp = client.post(f"{API}/content/{path}", json=payload)
    assert resp.status_code == 200, resp.text
    assert resp.json()["content"]


def test_content_rejects_bad_enum(client):
    resp = client.post(f"{API}/content/generate", json={"topic": "x", "tone": "sarcastic"})
    assert resp.status_code == 422
    assert resp.json()["error"]["details"]["errors"][0]["field"] == "tone"


# ---------------------------------------------------------- extraction ---
def test_extract_entities(client):
    data = client.post(f"{API}/extraction/entities", json={"text": TEXT}).json()["data"]
    assert "maria.lopez@northwind.com" in data["entities"]["emails"]
    assert data["summary"] and data["key_points"]


def test_custom_extraction(client):
    resp = client.post(f"{API}/extraction/custom", json={"text": TEXT, "fields": [
        {"name": "invoice_number", "type": "string"},
        {"name": "contact_email", "type": "string"},
        {"name": "budget", "type": "number"},
    ]})
    assert resp.status_code == 200, resp.text
    values = resp.json()["data"]
    assert set(values) == {"invoice_number", "contact_email", "budget"}
    assert values["invoice_number"] == "INV-2041"
    assert values["contact_email"] == "maria.lopez@northwind.com"


def test_custom_extraction_rejects_duplicate_fields(client):
    resp = client.post(f"{API}/extraction/custom", json={"text": TEXT, "fields": [
        {"name": "a"}, {"name": "a"}]})
    assert resp.status_code == 422


def test_classify(client):
    resp = client.post(f"{API}/extraction/classify", json={
        "text": "My invoice was charged twice and I need a refund urgently.",
        "categories": ["billing", "technical support", "sales"],
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["category"] == "billing"
    assert 0 <= data["confidence"] <= 1 and data["urgency"] in {"low", "medium", "high"}


# -------------------------------------------------- history & usage ---
def test_history_feed_and_usage_tracking(client):
    client.post(f"{API}/content/summarize", json={"text": TEXT})
    client.post(f"{API}/extraction/entities", json={"text": TEXT})

    page = client.get(f"{API}/history").json()
    assert page["total"] == 2 and page["items"][0]["feature"] == "extraction"
    only_content = client.get(f"{API}/history", params={"feature": "content"}).json()
    assert only_content["total"] == 1

    rid = page["items"][0]["id"]
    assert client.get(f"{API}/history/{rid}").json()["output"]["entities"]
    assert client.delete(f"{API}/history/{rid}").status_code == 204
    assert client.get(f"{API}/history/{rid}").status_code == 404

    from sqlalchemy import select

    from app.db.database import session_factory
    from app.db.models import LLMUsage

    with session_factory()() as db:
        features = {(u.feature, u.operation, u.success) for u in db.scalars(select(LLMUsage))}
    assert features == {("content", "summarize", True), ("extraction", "entities", True)}


# ----------------------------------------------------------------- auth ---
def test_api_key_required_when_configured(monkeypatch):
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    monkeypatch.setenv("API_AUTH_KEY", "s3cret")
    get_settings.cache_clear()
    with TestClient(create_app()) as c:
        assert c.get(f"{API}/health").status_code == 200  # health stays public
        denied = c.get(f"{API}/history")
        assert denied.status_code == 401 and denied.json()["error"]["code"] == "unauthorized"
        assert c.get(f"{API}/nope").json()["error"]["code"] == "not_found"
        assert c.get(f"{API}/history", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get(f"{API}/history", headers={"X-API-Key": "s3cret"}).status_code == 200
