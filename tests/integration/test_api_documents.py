"""End-to-end document intelligence tests (mock provider)."""

import pytest

from tests.helpers import make_docx, make_pdf

pytestmark = pytest.mark.integration

API = "/api/v1"


def _upload(client, name, data, mime="application/octet-stream"):
    return client.post(f"{API}/documents", files={"file": (name, data, mime)})


@pytest.fixture
def meeting_id(client, sample_dir):
    resp = _upload(client, "meeting_notes.txt", (sample_dir / "meeting_notes.txt").read_bytes(), "text/plain")
    assert resp.status_code == 201, resp.text
    return resp.json()["document"]["id"]


def test_upload_list_get_delete(client, meeting_id):
    listed = client.get(f"{API}/documents").json()
    assert listed[0]["id"] == meeting_id and listed[0]["analyzed"] is False
    assert listed[0]["stats"]["word_count"] > 100 and "text" not in listed[0]

    detail = client.get(f"{API}/documents/{meeting_id}").json()
    assert detail["text"].startswith("Product Strategy Meeting")

    assert client.delete(f"{API}/documents/{meeting_id}").status_code == 204
    assert client.get(f"{API}/documents/{meeting_id}").status_code == 404


def test_analyze_is_cached_until_refresh(client, meeting_id):
    first = client.post(f"{API}/documents/{meeting_id}/analyze").json()
    analysis = first["analysis"]
    assert first["cached"] is False and first["usage"]["provider"] == "mock"
    assert analysis["document_type"] == "meeting notes"
    assert "priya.shah@example.com" in analysis["entities"]["emails"]
    assert analysis["action_items"] and analysis["risks"]

    second = client.post(f"{API}/documents/{meeting_id}/analyze").json()
    assert second["cached"] is True and second["usage"] is None and second["analysis"] == analysis
    assert client.post(f"{API}/documents/{meeting_id}/analyze",
                       params={"refresh": True}).json()["cached"] is False
    assert client.get(f"{API}/documents").json()[0]["analyzed"] is True


def test_ask_answerable_and_unanswerable(client, meeting_id):
    ok = client.post(f"{API}/documents/{meeting_id}/ask",
                     json={"question": "What is the marketing budget for the launch?"}).json()["data"]
    assert ok["answerable"] and "$120,000" in ok["answer"] and ok["supporting_quotes"]

    no = client.post(f"{API}/documents/{meeting_id}/ask",
                     json={"question": "Zebra giraffe quantum?"}).json()["data"]
    assert no["answerable"] is False and no["confidence"] == "low"


def test_structured_summary(client, meeting_id):
    data = client.post(f"{API}/documents/{meeting_id}/summary").json()["data"]
    assert data["decisions"] and data["action_items"] and data["open_questions"]
    assert data["document_id"] == meeting_id


def test_pdf_docx_and_markdown_uploads(client, sample_dir):
    pdf = _upload(client, "q2.pdf", make_pdf([["Q2 revenue was $3.4 million."]]), "application/pdf").json()
    assert pdf["document"]["file_type"] == "pdf" and pdf["document"]["page_count"] == 1

    docx = _upload(client, "plan.docx", make_docx("Plan", ["Launch in September."])).json()
    assert docx["document"]["file_type"] == "docx"

    md = _upload(client, "agreement.md", (sample_dir / "service_agreement.md").read_bytes()).json()
    doc_id = md["document"]["id"]
    answer = client.post(f"{API}/documents/{doc_id}/ask",
                         json={"question": "What is the early termination penalty?"}).json()["data"]
    assert "$60,000" in answer["answer"]


@pytest.mark.parametrize("name,data,status,code", [
    ("photo.png", b"\x89PNG", 415, "unsupported_file"),
    ("fake.pdf", b"not a pdf", 415, "unsupported_file"),
    ("empty.txt", b"", 422, "validation_failed"),
])
def test_upload_rejections(client, name, data, status, code):
    resp = _upload(client, name, data)
    assert resp.status_code == status and resp.json()["error"]["code"] == code


def test_upload_size_limit(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 1)
    resp = _upload(client, "big.txt", b"a " * 600_000)
    assert resp.status_code == 413 and resp.json()["error"]["code"] == "file_too_large"


def test_deleting_document_detaches_conversation(client, meeting_id):
    cid = client.post(f"{API}/assistant/conversations", json={"document_id": meeting_id}).json()["id"]
    reply = client.post(f"{API}/assistant/conversations/{cid}/messages",
                        json={"message": "When is the dashboard launch?"}).json()["reply"]["content"]
    assert "15 September 2026" in reply

    client.delete(f"{API}/documents/{meeting_id}")
    assert client.get(f"{API}/assistant/conversations/{cid}").json()["document_id"] is None
