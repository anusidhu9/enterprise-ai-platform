"""Request and response models for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.llm.base import LLMResponse

MAX_TEXT = 400_000

Persona = Literal["general", "analyst", "writer", "support", "technical"]
ContentType = Literal["email", "report", "proposal", "announcement", "social_post", "executive_summary"]
Tone = Literal["professional", "formal", "friendly", "persuasive", "concise", "enthusiastic", "empathetic"]
Length = Literal["short", "medium", "long"]
RewriteStyle = Literal["professional", "formal", "concise", "friendly", "simple", "persuasive", "executive"]
FieldType = Literal["string", "number", "boolean", "date", "list"]


class UsageInfo(BaseModel):
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    tokens_estimated: bool
    latency_ms: float

    @classmethod
    def from_response(cls, r: LLMResponse) -> UsageInfo:
        return cls(provider=r.provider, model=r.model, input_tokens=r.input_tokens,
                   output_tokens=r.output_tokens, tokens_estimated=r.tokens_estimated,
                   latency_ms=round(r.latency_ms, 1))


# ------------------------------------------------------------ assistant ---
class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    persona: Persona = "general"
    document_id: int | None = None


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    persona: Persona | None = None
    document_id: int | None = None
    detach_document: bool = False


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    created_at: datetime


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    persona: str
    document_id: int | None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_TEXT)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Message must not be blank.")
        return v


class ChatResponse(BaseModel):
    conversation_id: int
    user_message: MessageOut
    reply: MessageOut
    usage: UsageInfo


# -------------------------------------------------------------- content ---
class GenerateRequest(BaseModel):
    content_type: ContentType = "email"
    topic: str = Field(min_length=1, max_length=500)
    tone: Tone = "professional"
    audience: str = Field(default="the team", max_length=200)
    length: Length = "medium"
    key_points: list[str] = Field(default_factory=list, max_length=30)
    recipient_name: str | None = Field(default=None, max_length=100)
    sender_name: str | None = Field(default=None, max_length=100)
    call_to_action: str | None = Field(default=None, max_length=500)
    context: str | None = Field(default=None, max_length=MAX_TEXT)


class RewriteRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    style: RewriteStyle = "professional"


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    length: Length = "medium"


class ContentResponse(BaseModel):
    result_id: int
    content: str
    usage: UsageInfo


# ----------------------------------------------------------- extraction ---
class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class FieldDefinition(BaseModel):
    name: str = Field(pattern=r"^[a-z_][a-z0-9_]*$", max_length=50)
    type: FieldType = "string"
    description: str = Field(default="", max_length=300)


class CustomExtractionRequest(TextRequest):
    fields: list[FieldDefinition] = Field(min_length=1, max_length=30)

    @field_validator("fields")
    @classmethod
    def _unique(cls, fields: list[FieldDefinition]) -> list[FieldDefinition]:
        names = [f.name for f in fields]
        if len(names) != len(set(names)):
            raise ValueError("Field names must be unique.")
        return fields


class ClassifyRequest(TextRequest):
    categories: list[str] = Field(min_length=2, max_length=30)

    @field_validator("categories")
    @classmethod
    def _clean(cls, cats: list[str]) -> list[str]:
        clean = list(dict.fromkeys(c.strip() for c in cats if c and c.strip()))
        if len(clean) < 2:
            raise ValueError("Provide at least two distinct categories.")
        return clean


class StructuredResponse(BaseModel):
    result_id: int
    data: dict[str, Any]
    usage: UsageInfo


# -------------------------------------------------------------- history ---
class AIResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    feature: str
    title: str
    input_preview: str
    output: dict[str, Any]
    created_at: datetime


class Page(BaseModel):
    total: int
    items: list[Any]


# ------------------------------------------------------------ documents ---
class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_type: str
    size_bytes: int
    page_count: int | None
    word_count: int
    stats: dict[str, Any]
    analyzed: bool = False
    created_at: datetime


class DocumentDetail(DocumentOut):
    text: str
    analysis: dict[str, Any] | None


class UploadResponse(BaseModel):
    document: DocumentOut
    warnings: list[str]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class AnalysisResponse(BaseModel):
    document_id: int
    analysis: dict[str, Any]
    cached: bool
    truncated: bool
    usage: UsageInfo | None


# ------------------------------------------------------------ workflows ---
class WorkflowOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    input_label: str
    steps: list[dict[str, Any]]
    is_builtin: bool
    created_at: datetime


class CloneRequest(BaseModel):
    name: str | None = Field(default=None, max_length=200)


class RunRequest(BaseModel):
    input_text: str | None = Field(default=None, max_length=MAX_TEXT)
    document_id: int | None = None

    @model_validator(mode="after")
    def _one_source(self) -> RunRequest:
        has_text = bool(self.input_text and self.input_text.strip())
        if has_text == (self.document_id is not None):
            raise ValueError("Provide exactly one of input_text or document_id.")
        return self


class RunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    workflow_id: int
    status: str
    error: str | None
    started_at: datetime
    finished_at: datetime | None
    duration_ms: float | None


class RunOut(RunSummary):
    input_text: str
    step_results: list[dict[str, Any]]
    final_output: dict[str, Any] | None
    usage: dict[str, int]

    @classmethod
    def from_run(cls, run: Any) -> RunOut:
        results = run.step_results or []
        usage = {
            "input_tokens": sum(r.get("input_tokens", 0) for r in results),
            "output_tokens": sum(r.get("output_tokens", 0) for r in results),
            "steps_completed": sum(1 for r in results if r.get("status") == "completed"),
        }
        return cls.model_validate({**RunSummary.model_validate(run).model_dump(),
                                   "input_text": run.input_text, "step_results": results,
                                   "final_output": run.final_output, "usage": usage})


# ------------------------------------------------------------- datasets ---
class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    row_count: int
    column_count: int
    columns: list[str]
    created_at: datetime


class DatasetUploadResponse(BaseModel):
    dataset: DatasetOut
    column_kinds: dict[str, str]


class InsightsRequest(BaseModel):
    question: str | None = Field(default=None, max_length=1000)


# -------------------------------------------------------------- prompts ---
class PromptTemplateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    key: str
    name: str
    category: str
    description: str
    system_prompt: str
    user_prompt: str
    parameters: list[dict[str, Any]]
    task: str
    version: int
    is_builtin: bool
    created_at: datetime
    updated_at: datetime


class PromptCloneRequest(BaseModel):
    key: str | None = Field(default=None, pattern=r"^[a-z0-9_.-]+$", max_length=100)
    name: str | None = Field(default=None, min_length=1, max_length=200)


class PromptParamsRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class RenderedOut(BaseModel):
    key: str
    system: str
    user: str


class PromptTestResponse(BaseModel):
    rendered: RenderedOut
    output: str
    usage: UsageInfo


# ---------------------------------------------------------------- usage ---
class UsageCallOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    provider: str
    model: str
    feature: str
    operation: str
    prompt_key: str | None
    input_tokens: int
    output_tokens: int
    tokens_estimated: bool
    latency_ms: float
    cost_usd: float
    success: bool
    error: str | None


# ------------------------------------------------------------- settings ---
class LLMSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["mock", "anthropic", "ollama"] | None = None
    model: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._:\-\[\]/]+$", max_length=100)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    max_tokens: int | None = Field(default=None, ge=256, le=128000)
    enable_fallbacks: bool | None = None
