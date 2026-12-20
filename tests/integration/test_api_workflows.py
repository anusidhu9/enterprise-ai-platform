"""End-to-end workflow automation tests (mock provider)."""

import pytest

pytestmark = pytest.mark.integration

API = "/api/v1"

URGENT_TICKET = (
    "URGENT: our production dashboard is down and the outage is a blocker for the whole sales team. "
    "Please escalate immediately. I am Jordan Miles from Acme Corp; my account email is "
    "jordan.miles@acme.example and our invoice INV-7781 for $4,200 was charged twice this month."
)
CALM_TICKET = (
    "Hello, could you add an export to CSV option to the reports page? It would be a nice "
    "feature request for our analysts. Thanks, Sam Lee from Globex."
)
CUSTOM = {
    "name": "Summarise then formalise",
    "description": "Two-step test workflow",
    "steps": [
        {"id": "summary", "type": "summarize", "input": "{{ input }}", "config": {"length": "short"}},
        {"id": "formal", "type": "rewrite", "config": {"style": "formal"}},
    ],
}


def _builtin(client, name):
    return next(w for w in client.get(f"{API}/workflows").json() if w["name"] == name)


def _run(client, workflow_id, **body):
    resp = client.post(f"{API}/workflows/{workflow_id}/runs", json=body)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_builtins_are_seeded_and_step_types_listed(client):
    listed = client.get(f"{API}/workflows").json()
    assert len(listed) == 4 and all(w["is_builtin"] for w in listed)
    types = {t["type"] for t in client.get(f"{API}/workflows/step-types").json()}
    assert {"summarize", "generate", "classify", "answer", "prompt"} <= types


def test_meeting_notes_workflow(client, sample_dir):
    wf = _builtin(client, "Meeting Notes to Follow-up Email")
    run = _run(client, wf["id"], input_text=(sample_dir / "meeting_notes.txt").read_text(encoding="utf-8"))

    assert run["status"] == "completed" and run["error"] is None
    assert [s["status"] for s in run["step_results"]] == ["completed", "completed"]
    email = run["final_output"]
    assert email["step"] == "email" and email["topic"].startswith("Follow-up: ")
    assert email["key_points"] and email["text"].startswith("Subject:")
    assert run["usage"]["steps_completed"] == 2 and run["usage"]["output_tokens"] > 0

    history = client.get(f"{API}/history", params={"feature": "workflows"}).json()
    assert history["total"] == 1 and history["items"][0]["output"]["run_id"] == run["id"]


@pytest.mark.parametrize("ticket,escalated", [(URGENT_TICKET, True), (CALM_TICKET, False)])
def test_ticket_triage_escalates_only_urgent_tickets(client, ticket, escalated):
    wf = _builtin(client, "Support Ticket Triage")
    run = _run(client, wf["id"], input_text=ticket)

    statuses = {s["id"]: s["status"] for s in run["step_results"]}
    assert run["status"] == "completed"
    assert statuses["escalation"] == ("completed" if escalated else "skipped")
    triage = run["step_results"][0]["output"]
    assert triage["urgency"] == ("high" if escalated else "low")
    assert run["final_output"]["step"] == "reply"


def test_contract_review_on_uploaded_document(client, sample_dir):
    upload = client.post(f"{API}/documents", files={
        "file": ("agreement.md", (sample_dir / "service_agreement.md").read_bytes(), "text/markdown")})
    doc_id = upload.json()["document"]["id"]
    wf = _builtin(client, "Contract Review")
    run = _run(client, wf["id"], document_id=doc_id)

    assert run["status"] == "completed", run["error"]
    outputs = {s["id"]: s["output"] for s in run["step_results"]}
    assert "$60,000" in outputs["termination"]["answer"]
    assert set(outputs["terms"]["values"]) == {"parties", "effective_date", "term", "total_value", "governing_law"}


def test_content_repurposing(client, sample_dir):
    wf = _builtin(client, "Content Repurposing")
    run = _run(client, wf["id"], input_text=(sample_dir / "meeting_notes.txt").read_text(encoding="utf-8"))
    assert run["status"] == "completed" and run["final_output"]["step"] == "social"


def test_custom_workflow_crud_and_runs(client):
    created = client.post(f"{API}/workflows", json=CUSTOM)
    assert created.status_code == 201, created.text
    wf = created.json()
    assert wf["is_builtin"] is False and wf["steps"][1]["input"] == "{{ previous.text }}"

    duplicate = client.post(f"{API}/workflows", json={**CUSTOM, "name": CUSTOM["name"].upper()})
    assert duplicate.status_code == 409

    updated = client.put(f"{API}/workflows/{wf['id']}", json={**CUSTOM, "description": "Changed"}).json()
    assert updated["description"] == "Changed"

    run = _run(client, wf["id"], input_text="The board approved the merger. Integration starts in May.")
    assert run["status"] == "completed"
    assert client.get(f"{API}/workflows/runs/{run['id']}").json()["step_results"] == run["step_results"]
    runs = client.get(f"{API}/workflows/{wf['id']}/runs").json()
    assert runs["total"] == 1 and "step_results" not in runs["items"][0]
    assert client.get(f"{API}/workflows/runs").json()["total"] == 1

    assert client.delete(f"{API}/workflows/{wf['id']}").status_code == 204
    assert client.get(f"{API}/workflows/{wf['id']}").status_code == 404
    assert client.get(f"{API}/workflows/runs/{run['id']}").status_code == 404  # runs cascade


def test_builtins_are_read_only_but_cloneable(client):
    wf = _builtin(client, "Contract Review")
    assert client.delete(f"{API}/workflows/{wf['id']}").status_code == 409
    resp = client.put(f"{API}/workflows/{wf['id']}", json=CUSTOM)
    assert resp.status_code == 409 and resp.json()["error"]["code"] == "conflict"

    first = client.post(f"{API}/workflows/{wf['id']}/clone").json()
    second = client.post(f"{API}/workflows/{wf['id']}/clone").json()
    named = client.post(f"{API}/workflows/{wf['id']}/clone", json={"name": "My review"}).json()
    assert first["name"] == "Contract Review (copy)" and second["name"] == "Contract Review (copy 2)"
    assert named["name"] == "My review" and not named["is_builtin"] and named["steps"] == wf["steps"]
    assert client.delete(f"{API}/workflows/{named['id']}").status_code == 204


def test_invalid_definition_returns_readable_422(client):
    bad = {"name": "Broken", "steps": [{"id": "a", "type": "summarize", "input": "{{ steps.later.text }}"},
                                      {"id": "later", "type": "summarize"}]}
    resp = client.post(f"{API}/workflows", json=bad)
    assert resp.status_code == 422
    assert "not an earlier step" in str(resp.json()["error"]["details"])


def test_failed_run_is_recorded_with_step_error(client):
    wf = client.post(f"{API}/workflows", json={"name": "Fails", "steps": [
        {"id": "a", "type": "summarize", "input": "{{ input }}"},
        {"id": "b", "type": "rewrite", "input": "{{ steps.a.missing }}"},
    ]}).json()
    run = _run(client, wf["id"], input_text="Some text to summarise for the test.")
    assert run["status"] == "failed" and "missing" in run["error"]
    assert [s["status"] for s in run["step_results"]] == ["completed", "failed"]
    assert client.get(f"{API}/history", params={"feature": "workflows"}).json()["total"] == 0


@pytest.mark.parametrize("body", [{}, {"input_text": "  "}, {"input_text": "x", "document_id": 1}])
def test_run_request_needs_exactly_one_source(client, body):
    wf = _builtin(client, "Contract Review")
    resp = client.post(f"{API}/workflows/{wf['id']}/runs", json=body)
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "invalid_request"


def test_run_missing_workflow_or_document(client):
    assert client.post(f"{API}/workflows/999/runs", json={"input_text": "hi there"}).status_code == 404
    wf = _builtin(client, "Contract Review")
    assert client.post(f"{API}/workflows/{wf['id']}/runs", json={"document_id": 999}).status_code == 404
