import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel
from sqlalchemy import select

from app.core.exceptions import LLMConfigurationError, LLMError
from app.db.models import LLMUsage
from app.llm import factory
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMMessage, LLMProvider, LLMRequest, LLMResponse
from app.llm.gateway import LLMGateway
from app.llm.mock_provider import MockProvider
from app.llm.schema_utils import strict_schema
from app.schemas.ai_outputs import (
    Classification,
    DocumentAnalysis,
    DocumentAnswer,
    EntityExtraction,
    StructuredSummary,
)

TEXT = (
    "Quarterly Business Review\n"
    "On 14 March 2026, Jane Smith from Acme Corp met the finance team in London. "
    "Revenue grew 12% to $4.2 million. The team decided to expand into Berlin. "
    "Sarah will prepare the hiring plan by 30 April 2026. "
    "There is a risk of delay in the supplier contract. Contact jane@acme.com for details. "
    "What budget is available for Q3?"
)


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


# ------------------------------------------------------------ schema ---
def test_strict_schema_is_inlined_and_closed():
    schema = strict_schema(DocumentAnalysis)
    assert "title" in schema["properties"]  # a field named "title" is kept...
    for node in _walk(schema):
        assert "$ref" not in node
        if "type" in node:  # ...but no schema node carries a "title" keyword
            assert "title" not in node
        if node.get("type") == "object" and "properties" in node:
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])


def _schema_fields(model: type[BaseModel]) -> None:
    """Every model field must appear in the strict schema, recursively."""
    import inspect
    import typing

    schema = strict_schema(model)
    assert schema["required"] == list(model.model_fields) == list(schema["properties"])
    for field in model.model_fields.values():
        for arg in [field.annotation, *typing.get_args(field.annotation)]:
            if inspect.isclass(arg) and issubclass(arg, BaseModel):
                _schema_fields(arg)


def test_strict_schema_keeps_fields_named_like_keywords():
    import inspect

    import app.schemas.ai_outputs as outputs

    models = [c for _, c in inspect.getmembers(outputs, inspect.isclass)
              if issubclass(c, BaseModel) and c.__module__ == outputs.__name__]
    assert len(models) > 5
    for model in models:
        _schema_fields(model)
    dated = strict_schema(outputs.DatedEvent)
    assert set(dated["properties"]) == {"date", "description"} and "title" not in dated


# -------------------------------------------------------------- mock ---
@pytest.mark.parametrize("model,hints", [
    (EntityExtraction, {"text": TEXT}),
    (DocumentAnalysis, {"text": TEXT}),
    (DocumentAnswer, {"text": TEXT, "question": "How much did revenue grow?"}),
    (StructuredSummary, {"text": TEXT}),
    (Classification, {"text": TEXT, "categories": ["finance", "hr", "legal"]}),
])
def test_mock_structured_outputs_validate(db_session, model: type[BaseModel], hints):
    gateway = LLMGateway(db_session, provider=MockProvider())
    request = LLMRequest(messages=[LLMMessage(role="user", content=TEXT)], hints=hints)
    parsed, response = gateway.structured(request, model, feature="test", operation="op")
    assert isinstance(parsed, model)
    assert response.tokens_estimated and response.output_tokens > 0


def test_mock_extraction_finds_entities():
    data = MockProvider().complete(LLMRequest(
        messages=[LLMMessage(role="user", content=TEXT)], hints={"text": TEXT},
        json_schema=strict_schema(EntityExtraction), schema_name="entity_extraction",
    )).data
    assert "jane@acme.com" in data["entities"]["emails"]
    assert any("12%" in p for p in data["entities"]["percentages"])


def test_mock_text_tasks():
    mock = MockProvider()
    email = mock.complete(LLMRequest(messages=[LLMMessage(role="user", content="x")], task="generate",
                                     hints={"content_type": "email", "topic": "the launch",
                                            "key_points": ["Ships Monday"]})).text
    assert email.startswith("Subject:") and "Ships Monday." in email
    chat = mock.complete(LLMRequest(messages=[LLMMessage(role="user", content="what is 6 * 7?")])).text
    assert "42" in chat


# ----------------------------------------------------------- gateway ---
class _Boom(LLMProvider):
    name, model = "boom", "boom-1"

    def complete(self, request):
        raise RuntimeError("kaput")


class _BadJson(LLMProvider):
    name, model = "bad", "bad-1"

    def complete(self, request):
        return LLMResponse(text="{}", data={"unexpected": 1}, provider=self.name, model=self.model,
                           input_tokens=5, output_tokens=2)


def _rows(db):
    return db.scalars(select(LLMUsage).order_by(LLMUsage.id)).all()


def test_gateway_records_success(db_session):
    LLMGateway(db_session, provider=MockProvider()).complete(
        LLMRequest(messages=[LLMMessage(role="user", content="hello")]),
        feature="assistant", operation="chat")
    (row,) = _rows(db_session)
    assert row.success and row.feature == "assistant" and row.cost_usd == 0.0


def test_gateway_wraps_and_records_unexpected_errors(db_session):
    with pytest.raises(LLMError, match="kaput"):
        LLMGateway(db_session, provider=_Boom()).complete(
            LLMRequest(messages=[LLMMessage(role="user", content="x")]), feature="f", operation="o")
    (row,) = _rows(db_session)
    assert not row.success and "kaput" in row.error


def test_gateway_marks_schema_failures(db_session):
    with pytest.raises(LLMError, match="expected structure"):
        LLMGateway(db_session, provider=_BadJson()).structured(
            LLMRequest(messages=[LLMMessage(role="user", content="x")]), DocumentAnswer,
            feature="f", operation="o")
    (row,) = _rows(db_session)
    assert not row.success and row.error.startswith("Schema validation failed")
    assert row.cost_usd > 0  # non-mock providers are costed


def test_run_template_structured_and_text(db_session):
    gateway = LLMGateway(db_session, provider=MockProvider())
    parsed, _ = gateway.run_template("documents.qa", {"text": TEXT, "question": "How much did revenue grow?"},
                                     feature="documents", operation="qa", output_model=DocumentAnswer)
    assert parsed.answerable and "12%" in parsed.answer
    response = gateway.run_template("content.rewrite", {"text": "we gonna ship it", "style": "formal"},
                                    feature="content", operation="rewrite")
    assert response.text
    assert {r.prompt_key for r in _rows(db_session)} == {"documents.qa", "content.rewrite"}


# ----------------------------------------------------------- factory ---
def test_factory_runtime_config_and_cache():
    factory.reset_config()
    assert isinstance(factory.build_provider(), MockProvider)
    assert factory.build_provider() is factory.build_provider()
    cfg = factory.update_config(effort="high", model=None)
    assert cfg.effort == "high" and cfg.model == factory.default_config().model
    factory.reset_config()
    assert factory.current_config() == factory.default_config()


def test_factory_requires_anthropic_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    factory.reset_config()
    factory.update_config(provider="anthropic")
    try:
        with pytest.raises(LLMConfigurationError, match="credentials"):
            factory.build_provider()
    finally:
        factory.reset_config()


# ---------------------------------------------------------- anthropic ---
def _fake_client(message, calls):
    class _Stream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return message

    def stream(**kwargs):
        calls.append(kwargs)
        return _Stream()

    messages = SimpleNamespace(stream=stream)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))


def _message(text, stop_reason="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason,
        model="claude-opus-5-5", usage=SimpleNamespace(input_tokens=11, output_tokens=7),
    )


def test_anthropic_structured_request_and_parse():
    calls: list = []
    payload = {"answer": "A", "supporting_quotes": [], "confidence": "high", "answerable": True}
    provider = AnthropicProvider("claude-opus-5-5", client=_fake_client(_message(json.dumps(payload)), calls),
                                 effort="low")
    schema = strict_schema(DocumentAnswer)
    resp = provider.complete(LLMRequest(system="sys", messages=[LLMMessage(role="user", content="q")],
                                        json_schema=schema))
    assert resp.data == payload and resp.input_tokens == 11 and not resp.tokens_estimated
    sent = calls[0]
    assert sent["system"] == "sys" and sent["fallbacks"] == "default"
    assert sent["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": schema}}


def test_anthropic_without_fallbacks_uses_plain_stream():
    calls: list = []
    provider = AnthropicProvider("m", client=_fake_client(_message("hi"), calls), enable_fallbacks=False)
    assert provider.complete(LLMRequest(messages=[LLMMessage(role="user", content="q")])).text == "hi"
    assert "betas" not in calls[0] and "system" not in calls[0]


@pytest.mark.parametrize("message,match", [
    (_message("", stop_reason="refusal"), "declined"),
    (_message("{\"a\": ", stop_reason="max_tokens"), "truncated"),
    (_message("not json"), "invalid JSON"),
])
def test_anthropic_error_paths(message, match):
    provider = AnthropicProvider("m", client=_fake_client(message, []))
    with pytest.raises(LLMError, match=match):
        provider.complete(LLMRequest(messages=[LLMMessage(role="user", content="q")],
                                     json_schema={"type": "object"}))
