"""Workflow step types.

Each step type wraps one prompt template from the library and declares:

* ``config``: a Pydantic model validated when the workflow is saved, so a bad
  definition is rejected up front instead of failing halfway through a run;
* ``templates`` / ``expressions``: config fields that are Jinja templates
  (rendered to text) or Jinja expressions (evaluated to native values such as
  lists), so the definition validator can check their syntax and references;
* ``run``: executes the step on its input text and returns a JSON-serialisable
  output. Every output has a ``text`` key, so any step can feed the next one
  with the default input ``{{ previous.text }}``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.llm.base import LLMResponse
from app.llm.gateway import LLMGateway
from app.schemas.ai_outputs import DocumentAnswer, EntityExtraction, StructuredSummary
from app.schemas.api import ContentType, FieldDefinition, Length, RewriteStyle, Tone
from app.services import extraction

FEATURE = "workflows"


class StepContext:
    """What a running step can use: the gateway and the run's template scope."""

    def __init__(self, gateway: LLMGateway, render: Callable[[str], str],
                 evaluate: Callable[[str], Any]) -> None:
        self.gateway = gateway
        self.render = render
        self.evaluate = evaluate


# --------------------------------------------------------------- configs ---
class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoConfig(_Config):
    pass


class SummarizeConfig(_Config):
    length: Length = "medium"


class RewriteConfig(_Config):
    style: RewriteStyle = "professional"


class GenerateConfig(_Config):
    content_type: ContentType = "email"
    topic: str = Field(min_length=1, max_length=1000, description="Template, e.g. 'Follow-up: {{ steps.notes.title }}'.")
    tone: Tone = "professional"
    length: Length = "medium"
    audience: str = Field(default="the team", max_length=200)
    key_points: str | None = Field(default=None, max_length=1000,
                                   description="Expression that evaluates to a list, e.g. 'steps.notes.action_items'.")
    call_to_action: str | None = Field(default=None, max_length=500)


class FieldsConfig(_Config):
    fields: list[FieldDefinition] = Field(min_length=1, max_length=30)

    @field_validator("fields")
    @classmethod
    def _unique(cls, fields: list[FieldDefinition]) -> list[FieldDefinition]:
        names = [f.name for f in fields]
        if len(names) != len(set(names)):
            raise ValueError("Field names must be unique.")
        return fields


class ClassifyConfig(_Config):
    categories: list[str] = Field(min_length=2, max_length=30)

    @field_validator("categories")
    @classmethod
    def _clean(cls, cats: list[str]) -> list[str]:
        clean = list(dict.fromkeys(c.strip() for c in cats if c and c.strip()))
        if len(clean) < 2:
            raise ValueError("Provide at least two distinct categories.")
        return clean


class AnswerConfig(_Config):
    question: str = Field(min_length=3, max_length=2000, description="Template.")


class PromptConfig(_Config):
    template_key: str = Field(pattern=r"^[a-z0-9_.-]+$", max_length=100)
    params: dict[str, str] = Field(default_factory=dict,
                                   description="Parameter values; each is a template. "
                                               "'text' defaults to the step input.")


# --------------------------------------------------------------- runners ---
def _bullets(title: str, items: list[str]) -> str:
    return f"{title}:\n" + "\n".join(f"- {i}" for i in items) if items else ""


def _join(*parts: str) -> str:
    return "\n\n".join(p for p in parts if p)


def _text_template(key: str, param: str):
    def run(ctx: StepContext, text: str, cfg: BaseModel) -> tuple[dict[str, Any], LLMResponse]:
        response = ctx.gateway.run_template(key, {"text": text, param: getattr(cfg, param)},
                                            feature=FEATURE, operation=key)
        return {"text": response.text.strip()}, response
    return run


def _generate(ctx: StepContext, text: str, cfg: GenerateConfig) -> tuple[dict[str, Any], LLMResponse]:
    points: list[str] = []
    if cfg.key_points:
        value = ctx.evaluate(cfg.key_points)
        items = value if isinstance(value, list | tuple) else [value]
        points = [str(i).strip() for i in items if i is not None and str(i).strip()][:30]
    params = {
        "content_type": cfg.content_type, "topic": ctx.render(cfg.topic), "tone": cfg.tone,
        "length": cfg.length, "audience": cfg.audience, "key_points": points,
        "call_to_action": ctx.render(cfg.call_to_action) if cfg.call_to_action else None,
        "context": text,
    }
    response = ctx.gateway.run_template("content.generate", params, feature=FEATURE,
                                        operation="content.generate")
    return {"text": response.text.strip(), "topic": params["topic"], "key_points": points}, response


def _entities(ctx: StepContext, text: str, _: NoConfig) -> tuple[dict[str, Any], LLMResponse]:
    parsed, response = ctx.gateway.run_template(
        "extraction.entities", {"text": text}, feature=FEATURE, operation="extraction.entities",
        output_model=EntityExtraction)
    data = parsed.model_dump()
    found = [f"{k.replace('_', ' ').title()}: {', '.join(v)}" for k, v in data["entities"].items() if v]
    return {**data, "text": _join(data["summary"], _bullets("Entities", found))}, response


def _fields(ctx: StepContext, text: str, cfg: FieldsConfig) -> tuple[dict[str, Any], LLMResponse]:
    fields = [f.model_dump() for f in cfg.fields]
    values, response = extraction.custom_values(gateway=ctx.gateway, text=text, fields=fields,
                                                feature=FEATURE, operation="extraction.custom")
    lines = [f"{k}: {'not found' if v in (None, [], '') else v}" for k, v in values.items()]
    return {"values": values, "text": "\n".join(lines)}, response


def _classify(ctx: StepContext, text: str, cfg: ClassifyConfig) -> tuple[dict[str, Any], LLMResponse]:
    data, response = extraction.classify_text(ctx.gateway, text, cfg.categories, feature=FEATURE,
                                              operation="extraction.classify")
    summary = (f"Category: {data['category']} (confidence {data['confidence']:.0%}); "
               f"sentiment: {data['sentiment']}; urgency: {data['urgency']}.")
    return {**data, "text": _join(summary, data["rationale"])}, response


def _structured_summary(ctx: StepContext, text: str, _: NoConfig) -> tuple[dict[str, Any], LLMResponse]:
    parsed, response = ctx.gateway.run_template(
        "documents.structured_summary", {"text": text}, feature=FEATURE,
        operation="documents.structured_summary", output_model=StructuredSummary)
    d = parsed.model_dump()
    rendered = _join(d["tldr"], _bullets("Key points", d["key_points"]),
                     _bullets("Decisions", d["decisions"]), _bullets("Action items", d["action_items"]),
                     _bullets("Open questions", d["open_questions"]))
    return {**d, "text": rendered}, response


def _answer(ctx: StepContext, text: str, cfg: AnswerConfig) -> tuple[dict[str, Any], LLMResponse]:
    question = ctx.render(cfg.question)
    parsed, response = ctx.gateway.run_template(
        "documents.qa", {"text": text, "question": question}, feature=FEATURE,
        operation="documents.qa", output_model=DocumentAnswer)
    return {**parsed.model_dump(), "question": question, "text": parsed.answer}, response


def _prompt(ctx: StepContext, text: str, cfg: PromptConfig) -> tuple[dict[str, Any], LLMResponse]:
    params = {name: ctx.render(value) for name, value in cfg.params.items()}
    params.setdefault("text", text)
    response = ctx.gateway.run_template(cfg.template_key, params, feature=FEATURE,
                                        operation=f"prompt:{cfg.template_key}")
    return {"text": response.text.strip()}, response


# -------------------------------------------------------------- registry ---
@dataclass(frozen=True)
class StepType:
    type: str
    name: str
    description: str
    config: type[BaseModel]
    run: Callable[..., tuple[dict[str, Any], LLMResponse]]
    output_keys: tuple[str, ...] = ("text",)
    templates: tuple[str, ...] = ()
    expressions: tuple[str, ...] = ()


STEP_TYPES: dict[str, StepType] = {s.type: s for s in [
    StepType("summarize", "Summarize", "Prose summary followed by key points.",
             SummarizeConfig, _text_template("content.summarize", "length")),
    StepType("rewrite", "Rewrite", "Rewrite the input in a chosen style, keeping every fact.",
             RewriteConfig, _text_template("content.rewrite", "style")),
    StepType("generate", "Generate content",
             "Draft an email, report, proposal, announcement or post; the input is the background.",
             GenerateConfig, _generate, ("text", "topic", "key_points"),
             templates=("topic", "call_to_action"), expressions=("key_points",)),
    StepType("extract_entities", "Extract entities",
             "People, organisations, dates, amounts, topics and key points.",
             NoConfig, _entities, ("text", "summary", "entities", "topics", "key_points", "important_dates")),
    StepType("extract_fields", "Extract fields", "User-defined fields as JSON (null when not found).",
             FieldsConfig, _fields, ("text", "values")),
    StepType("classify", "Classify", "One of the given categories, plus sentiment and urgency.",
             ClassifyConfig, _classify, ("text", "category", "confidence", "sentiment", "urgency", "rationale")),
    StepType("structured_summary", "Structured summary",
             "TL;DR, key points, decisions, action items and open questions.",
             NoConfig, _structured_summary,
             ("text", "title", "tldr", "key_points", "decisions", "action_items", "open_questions")),
    StepType("answer", "Answer a question", "Answer a question from the input, with supporting quotes.",
             AnswerConfig, _answer, ("text", "answer", "supporting_quotes", "confidence", "answerable", "question"),
             templates=("question",)),
    StepType("prompt", "Run a prompt template", "Run any text template from the Prompt Library.",
             PromptConfig, _prompt),
]}


def catalog() -> list[dict[str, Any]]:
    """Step types with their config schema, for the workflow builder UI."""
    return [{"type": s.type, "name": s.name, "description": s.description,
             "outputs": list(s.output_keys), "config_schema": s.config.model_json_schema()}
            for s in STEP_TYPES.values()]
