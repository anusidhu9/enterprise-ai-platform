import json

import httpx
import pytest
from sqlalchemy import select

from app.core.exceptions import LLMConfigurationError, LLMError
from app.db.models import LLMUsage
from app.llm import factory
from app.llm.base import LLMMessage, LLMRequest
from app.llm.gateway import LLMGateway
from app.llm.ollama_provider import OllamaProvider
from app.llm.schema_utils import strict_schema
from app.schemas.ai_outputs import DocumentAnswer

INSTALLED = {"models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:latest"}]}


def _provider(handler, calls=None, **kwargs) -> OllamaProvider:
    def recorder(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        return handler(request)

    client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(recorder))
    return OllamaProvider("qwen2.5:3b", base_url="http://ollama.test", client=client, **kwargs)


def _chat(content: str, done_reason: str = "stop", status: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=INSTALLED)
        return httpx.Response(status, json={
            "model": "qwen2.5:3b", "message": {"role": "assistant", "content": content},
            "done": True, "done_reason": done_reason, "prompt_eval_count": 42, "eval_count": 9,
        })
    return handler


def _request(**kwargs) -> LLMRequest:
    return LLMRequest(messages=[LLMMessage(role="user", content="q")], **kwargs)


def test_text_request_body_and_usage():
    calls: list = []
    provider = _provider(_chat("Hello there"), calls, max_tokens=500, num_ctx=8192)
    resp = provider.complete(_request(system="Be brief."))
    assert resp.text == "Hello there" and resp.data is None
    assert (resp.input_tokens, resp.output_tokens, resp.tokens_estimated) == (42, 9, False)
    assert resp.provider == "ollama" and resp.stop_reason == "stop"
    body = json.loads(calls[0].content)
    assert calls[0].url.path == "/api/chat" and body["stream"] is False and "format" not in body
    assert body["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q"}]
    assert body["options"] == {"num_predict": 500, "num_ctx": 8192}


def test_structured_request_sends_schema_and_parses():
    calls: list = []
    payload = {"answer": "A", "supporting_quotes": [], "confidence": "high", "answerable": True}
    schema = strict_schema(DocumentAnswer)
    resp = _provider(_chat(json.dumps(payload)), calls).complete(_request(json_schema=schema))
    assert resp.data == payload
    body = json.loads(calls[0].content)
    assert body["format"] == schema
    assert body["messages"][0]["role"] == "system" and '"answerable"' in body["messages"][0]["content"]


@pytest.mark.parametrize("content,done_reason,match", [
    ('{"a": ', "length", "truncated"),
    ("not json", "stop", "invalid JSON"),
    ("[1, 2]", "stop", "not an object"),
])
def test_structured_error_paths(content, done_reason, match):
    with pytest.raises(LLMError, match=match):
        _provider(_chat(content, done_reason)).complete(_request(json_schema={"type": "object"}))


def test_http_errors_are_mapped():
    missing = _provider(lambda r: httpx.Response(404, json={"error": "model 'qwen2.5:3b' not found"}))
    with pytest.raises(LLMConfigurationError, match="ollama pull qwen2.5:3b"):
        missing.complete(_request())
    broken = _provider(lambda r: httpx.Response(500, json={"error": "out of memory"}))
    with pytest.raises(LLMError, match="out of memory"):
        broken.complete(_request())

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMConfigurationError, match="Is it running"):
        _provider(refuse).complete(_request())

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMError, match="timed out"):
        _provider(slow).complete(_request())


def test_verify_checks_installed_models():
    provider = _provider(_chat(""))
    assert provider.installed_models() == ["llama3.2:latest", "qwen2.5:3b"]
    provider.verify()
    provider.model = "llama3.2"  # bare names mean ":latest"
    provider.verify()
    provider.model = "mistral"
    with pytest.raises(LLMConfigurationError, match="not installed") as err:
        provider.verify()
    assert err.value.details["installed_models"] == ["llama3.2:latest", "qwen2.5:3b"]


def test_gateway_records_local_calls_at_zero_cost(db_session):
    gateway = LLMGateway(db_session, provider=_provider(_chat("ok")))
    gateway.complete(_request(), feature="content", operation="generate")
    row = db_session.scalars(select(LLMUsage)).one()
    assert (row.provider, row.input_tokens, row.output_tokens, row.cost_usd) == ("ollama", 42, 9, 0.0)


def test_switching_provider_selects_its_default_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")
    from app.core.config import get_settings

    get_settings.cache_clear()
    factory.reset_config()
    assert factory.update_config(provider="ollama").model == "llama3.2"
    assert factory.update_config(provider="anthropic").model == "claude-opus-5-5"
    assert factory.update_config(provider="ollama", model="qwen2.5:3b").model == "qwen2.5:3b"
    provider = factory.build_provider()
    assert isinstance(provider, OllamaProvider) and provider.local
    assert provider.base_url == "http://127.0.0.1:9"
