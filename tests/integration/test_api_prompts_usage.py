"""Prompt Library, usage analytics and runtime settings APIs (mock provider)."""

import pytest

pytestmark = pytest.mark.integration

API = "/api/v1"

CUSTOM = {
    "key": "custom.headline",
    "name": "Headline writer",
    "category": "marketing",
    "description": "Writes a headline",
    "system_prompt": "You write punchy headlines.",
    "user_prompt": "Write a {{ tone }} headline for: {{ text }}",
    "task": "generate",
    "parameters": [
        {"name": "text", "type": "text"},
        {"name": "tone", "type": "enum", "options": ["bold", "calm"], "default": "bold"},
    ],
}


# ----------------------------------------------------------------- prompts ---
def test_list_filter_and_categories(client):
    everything = client.get(f"{API}/prompts").json()
    assert len(everything) >= 10 and all(p["is_builtin"] for p in everything)
    docs = client.get(f"{API}/prompts", params={"category": "documents"}).json()
    assert {p["key"] for p in docs} == {"documents.analyze", "documents.qa", "documents.structured_summary"}
    assert [p["key"] for p in client.get(f"{API}/prompts", params={"search": "REWRITE"}).json()] == ["content.rewrite"]
    cats = {c["category"]: c["count"] for c in client.get(f"{API}/prompts/categories").json()}
    assert cats["documents"] == 3


def test_get_render_and_test_builtin(client):
    tpl = client.get(f"{API}/prompts/content.rewrite").json()
    assert tpl["version"] == 1 and {p["name"] for p in tpl["parameters"]} == {"text", "style"}

    rendered = client.post(f"{API}/prompts/content.rewrite/render",
                           json={"params": {"text": "hi team", "style": "formal"}}).json()
    assert "formal style" in rendered["user"] and "<text>\nhi team\n</text>" in rendered["user"]

    tested = client.post(f"{API}/prompts/content.summarize/test",
                         json={"params": {"text": "Revenue rose 10%. Costs fell. Margins improved."}}).json()
    assert tested["output"] and tested["usage"]["provider"] == "mock"
    assert tested["rendered"]["key"] == "content.summarize"

    calls = client.get(f"{API}/usage/calls", params={"feature": "prompts"}).json()["items"]
    assert calls[0]["operation"] == "test" and calls[0]["prompt_key"] == "content.summarize"


def test_render_reports_parameter_errors(client):
    resp = client.post(f"{API}/prompts/content.rewrite/render", json={"params": {"style": "pirate"}})
    assert resp.status_code == 422
    errors = resp.json()["error"]["details"]["errors"]
    assert any("'text' is required" in e for e in errors) and any("'style' must be one of" in e for e in errors)


def test_custom_template_lifecycle_and_versioning(client):
    created = client.post(f"{API}/prompts", json=CUSTOM)
    assert created.status_code == 201, created.text
    assert created.json()["version"] == 1 and created.json()["is_builtin"] is False
    assert client.post(f"{API}/prompts", json=CUSTOM).status_code == 409

    same = client.put(f"{API}/prompts/custom.headline", json=CUSTOM).json()
    assert same["version"] == 1  # no change, no new version
    changed = client.put(f"{API}/prompts/custom.headline",
                         json={**CUSTOM, "user_prompt": "Headline ({{ tone }}): {{ text }}"}).json()
    assert changed["version"] == 2

    renamed = client.put(f"{API}/prompts/custom.headline", json={**CUSTOM, "key": "custom.other"})
    assert renamed.status_code == 409

    out = client.post(f"{API}/prompts/custom.headline/render", json={"params": {"text": "Q3 launch"}}).json()
    assert out["user"] == "Headline (bold): Q3 launch"

    assert client.delete(f"{API}/prompts/custom.headline").status_code == 204
    assert client.get(f"{API}/prompts/custom.headline").status_code == 404


def test_builtins_read_only_and_clone(client):
    assert client.delete(f"{API}/prompts/content.rewrite").status_code == 409
    resp = client.put(f"{API}/prompts/content.rewrite", json={**CUSTOM, "key": "content.rewrite"})
    assert resp.status_code == 409

    copy = client.post(f"{API}/prompts/content.rewrite/clone").json()
    assert copy["key"] == "content.rewrite-copy" and copy["name"] == "Rewrite in Style (copy)"
    second = client.post(f"{API}/prompts/content.rewrite/clone").json()
    assert second["key"] == "content.rewrite-copy2"
    named = client.post(f"{API}/prompts/content.rewrite/clone", json={"key": "my.rewrite", "name": "Mine"}).json()
    assert named["key"] == "my.rewrite" and named["user_prompt"] == copy["user_prompt"]


def test_invalid_template_definition(client):
    bad = {**CUSTOM, "user_prompt": "{{ text }} {{ undeclared }}"}
    resp = client.post(f"{API}/prompts", json=bad)
    assert resp.status_code == 422 and "undeclared" in str(resp.json()["error"]["details"])


def test_draft_playground(client):
    resp = client.post(f"{API}/prompts/draft/test",
                       json={"template": CUSTOM, "params": {"text": "We cut onboarding time in half."}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["rendered"]["user"] == "Write a bold headline for: We cut onboarding time in half."
    assert body["output"]
    assert client.get(f"{API}/prompts/custom.headline").status_code == 404  # nothing saved
    call = client.get(f"{API}/usage/calls").json()["items"][0]
    assert call["operation"] == "draft" and call["prompt_key"] == "draft:custom.headline"


# ------------------------------------------------------------------- usage ---
def test_usage_endpoints_after_activity(client):
    client.post(f"{API}/content/summarize", json={"text": "Sales grew. Costs fell. Margins rose.", "length": "short"})
    client.post(f"{API}/extraction/entities", json={"text": "Maria Lopez joined Acme in Paris on 3 May 2026."})
    client.post(f"{API}/extraction/entities", json={"text": "Tom works at Globex."})

    summary = client.get(f"{API}/usage/summary").json()
    assert summary["calls"] == 3 and summary["errors"] == 0 and summary["success_rate"] == 100.0
    assert summary["cost_usd"] == 0.0  # mock calls are free

    by_feature = {r["feature"]: r["calls"] for r in client.get(f"{API}/usage/breakdown").json()}
    assert by_feature == {"extraction": 2, "content": 1}
    by_model = client.get(f"{API}/usage/breakdown", params={"by": "model"}).json()
    assert by_model[0]["provider"] == "mock"

    series = client.get(f"{API}/usage/timeseries", params={"days": 7}).json()
    assert len(series) == 8 and series[-1]["calls"] == 3

    overview = client.get(f"{API}/usage/overview").json()
    assert overview["workflows"] == 4 and overview["saved_results"] == 3
    assert overview["usage_30d"]["calls"] == 3

    assert client.get(f"{API}/usage/summary", params={"days": 0}).status_code == 422
    assert client.get(f"{API}/usage/breakdown", params={"by": "nope"}).status_code == 422


# ---------------------------------------------------------------- settings ---
def test_runtime_llm_settings(client):
    current = client.get(f"{API}/settings/llm").json()
    assert current["provider"] == "mock" and current["overridden"] is False

    updated = client.put(f"{API}/settings/llm", json={"effort": "high", "max_tokens": 4000}).json()
    assert updated["effort"] == "high" and updated["max_tokens"] == 4000 and updated["overridden"]
    assert client.get(f"{API}/health").json()["llm_provider"] == "mock"

    reset = client.post(f"{API}/settings/llm/reset").json()
    assert reset["overridden"] is False and reset["effort"] == current["effort"]


def test_switching_to_anthropic_without_credentials_is_refused(client, monkeypatch):
    monkeypatch.setattr("app.llm.factory.anthropic_credentials_available", lambda: False)
    resp = client.put(f"{API}/settings/llm", json={"provider": "anthropic"})
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "llm_not_configured"
    assert client.get(f"{API}/settings/llm").json()["provider"] == "mock"  # unchanged


def test_switching_to_unreachable_ollama_is_rejected(client):
    status = client.get(f"{API}/settings/llm").json()
    assert "ollama" in status["providers"] and status["ollama"]["reachable"] is False
    assert status["default_models"]["ollama"] == "qwen2.5:3b"
    resp = client.put(f"{API}/settings/llm", json={"provider": "ollama"})
    assert resp.status_code == 503 and "Is it running" in resp.json()["error"]["message"]
    assert client.get(f"{API}/settings/llm").json()["provider"] == "mock"  # unchanged


@pytest.mark.parametrize("body", [{"provider": "openai"}, {"effort": "extreme"}, {"max_tokens": 10},
                                  {"api_key": "sk-123"}])
def test_settings_validation(client, body):
    assert client.put(f"{API}/settings/llm", json=body).status_code == 422
