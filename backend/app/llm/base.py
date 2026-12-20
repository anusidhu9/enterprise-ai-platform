"""Provider-neutral LLM contracts.

Every AI feature talks to an ``LLMProvider`` through ``LLMRequest`` /
``LLMResponse``. Swapping Claude for another vendor, or for the offline mock,
requires no change to services, routes or the UI.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["user", "assistant"]
TaskType = Literal[
    "chat", "generate", "rewrite", "summarize", "extract", "classify", "answer", "analyze",
]


class LLMMessage(BaseModel):
    role: Role
    content: str


class LLMRequest(BaseModel):
    messages: list[LLMMessage]
    system: str = ""
    task: TaskType = "chat"
    # JSON schema the response must satisfy (structured output). ``schema_name``
    # identifies it for logging and for the offline mock's builders.
    json_schema: dict[str, Any] | None = None
    schema_name: str | None = None
    max_tokens: int | None = None
    effort: str | None = None
    # Structured inputs of the task (source text, tone, fields...). Real LLMs
    # read the rendered prompt; the offline mock reads these directly.
    hints: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    text: str
    data: dict[str, Any] | None = None
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_estimated: bool = False
    latency_ms: float = 0.0
    stop_reason: str | None = None


class LLMProvider(ABC):
    name: str
    model: str
    # Local providers run on this machine: the gateway records no cost for them.
    local: bool = False

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        """Run one completion. Raise ``app.core.exceptions.LLMError`` on failure."""

    def describe(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model}

    def verify(self) -> None:
        """Cheap readiness check before the provider is selected. Raise
        ``LLMConfigurationError`` if it cannot serve requests."""
