"""Frontend smoke and interaction tests.

Each page is run with Streamlit's ``AppTest`` while the API client is pointed
at the real backend in-process (Starlette's ``TestClient`` is an
``httpx.Client``), so these tests catch broken widgets, wrong field names and
API contract drift between frontend and backend.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
sys.path.insert(0, str(FRONTEND))

import api_client  # noqa: E402

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

pytestmark = pytest.mark.frontend

PAGES = ["home", "assistant", "content", "extraction", "documents", "analysis", "workflows",
         "prompt_library", "usage", "history", "settings"]


def _page_script(view: str) -> None:
    import importlib
    import sys
    from pathlib import Path

    frontend = Path.cwd() / "frontend"
    if str(frontend) not in sys.path:
        sys.path.insert(0, str(frontend))
    import navigation

    navigation.build()  # registers pages so st.page_link works
    importlib.import_module(f"views.{view}").render()


@pytest.fixture
def backend(client):
    api_client.set_client(client)
    yield client
    api_client.set_client(None)


def page(view: str) -> AppTest:
    at = AppTest.from_function(_page_script, args=(view,), default_timeout=60)
    return at.run()


def assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("view", PAGES)
def test_every_page_renders_empty(backend, view):
    assert_clean(page(view))


def test_home_shows_connection_and_counts(backend):
    at = page("home")
    assert "offline demo mode" in at.success[0].value
    labels = {m.label: m.value for m in at.metric}
    assert labels["Prompt templates"] != "0"


def test_unreachable_backend_shows_error_not_crash(monkeypatch):
    import httpx

    api_client.set_client(httpx.Client(base_url="http://127.0.0.1:9"))  # nothing listens here
    try:
        at = page("home")
        assert not at.exception and "Cannot reach the backend" in at.error[0].value
    finally:
        api_client.set_client(None)


def test_content_generate(backend):
    at = page("content")
    at.text_input[0].input("Quarterly results")
    at.button[0].click().run()  # first form submit button: Generate
    assert_clean(at)
    assert any("Subject:" in m.value for m in at.markdown)
    assert backend.get("/api/v1/history", params={"feature": "content"}).json()["total"] == 1


def test_extraction_entities(backend):
    at = page("extraction")
    next(b for b in at.button if b.label == "Extract entities").click().run()
    assert_clean(at)
    assert any("Maria Lopez" in m.value for m in at.markdown)


def test_analysis_with_sample_dataset(backend):
    at = page("analysis")
    next(b for b in at.button if b.label.startswith("Load sample")).click().run()
    assert_clean(at)
    assert at.metric[0].value == "720"  # rows
    assert any("is increasing over" in m.value for m in at.markdown)
    assert any("unusual row" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Generate insights").click().run()
    assert_clean(at)
    assert any(m.value.startswith("### Analysed 720 rows") for m in at.markdown)


def test_documents_page_with_uploaded_document(backend, sample_dir):
    backend.post("/api/v1/documents", files={"file": ("meeting_notes.txt",
                                                      (sample_dir / "meeting_notes.txt").read_bytes(), "text/plain")})
    at = page("documents")
    assert_clean(at)
    next(b for b in at.button if b.label == "Analyse").click().run()
    assert_clean(at)
    assert any("Action items" in m.value for m in at.markdown)
    at = page("documents")  # a fresh session shows the saved analysis without re-running it
    assert any(b.label == "Re-run analysis" for b in at.button)
    assert any("cached result" in c.value for c in at.caption)
    next(b for b in at.button if b.label == "Create structured summary").click().run()
    assert_clean(at)


def test_workflow_run_and_failed_step_display(backend):
    at = page("workflows")
    at.text_area[0].input("URGENT: the dashboard is down, an outage and a blocker. Escalate immediately.")
    next(b for b in at.button if b.label == "Run workflow").click().run()
    assert_clean(at)
    assert any("Completed" in m.value for m in at.metric)
    assert any("Skipped" in e.label or "Completed" in e.label for e in at.expander)


def test_workflow_builder_reports_validation_errors(backend):
    at = page("workflows")
    builder = next(t for t in at.text_area if t.label == "Definition (JSON)")
    builder.input('{"name": "Bad", "steps": [{"id": "a", "type": "nope"}]}')
    next(b for b in at.button if b.label == "Save").click().run()
    assert any("unknown type 'nope'" in e.value for e in at.error)


def test_prompt_library_preview_and_run(backend):
    at = page("prompt_library")
    assert_clean(at)
    preview = next(b for b in at.button if b.label == "Preview prompt")
    preview.click().run()  # first template has a required parameter left empty
    assert any("'stats_json' is required" in e.value for e in at.error)

    next(s for s in at.selectbox if s.label == "Template").set_value("content.rewrite").run()
    next(t for t in at.text_area if t.label == "text").input("we shipped it, finally!!").run()
    next(b for b in at.button if b.label == "Preview prompt").click().run()
    assert_clean(at)
    assert any("we shipped it, finally!!" in c.value for c in at.code)
    next(b for b in at.button if b.label == "Run with the model").click().run()
    assert_clean(at)

    [t for t in at.text_area if t.label == "text"][-1].input("Onboarding time halved").run()  # playground input
    next(b for b in at.button if b.label == "Run draft").click().run()
    assert_clean(at)
    assert any("Onboarding time halved" in c.value for c in at.code)


def test_usage_after_activity(backend):
    backend.post("/api/v1/content/summarize", json={"text": "Sales grew. Costs fell.", "length": "short"})
    at = page("usage")
    assert_clean(at)
    assert {m.label for m in at.metric} >= {"Calls", "Success rate", "p95 latency"}


def test_settings_apply(backend):
    at = page("settings")
    at.select_slider[0].set_value("high")
    next(b for b in at.button if b.label == "Apply").click().run()
    assert_clean(at)
    assert backend.get("/api/v1/settings/llm").json()["effort"] == "high"
