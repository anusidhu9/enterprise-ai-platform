"""Prompt template contracts."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ParamType = Literal["string", "text", "enum", "integer", "boolean", "list"]
TemplateTask = Literal["chat", "generate", "rewrite", "summarize", "extract", "classify", "answer", "analyze"]


class PromptParameter(BaseModel):
    name: str = Field(pattern=r"^[a-z_][a-z0-9_]*$", max_length=50)
    type: ParamType = "string"
    description: str = ""
    required: bool = True
    default: Any = None
    options: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enum_needs_options(self) -> PromptParameter:
        if self.type == "enum" and not self.options:
            raise ValueError(f"Enum parameter '{self.name}' must define options.")
        return self


class PromptSpec(BaseModel):
    key: str = Field(pattern=r"^[a-z0-9_.-]+$", max_length=100)
    name: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=50)
    description: str = ""
    system_prompt: str = ""
    user_prompt: str = Field(min_length=1)
    parameters: list[PromptParameter] = Field(default_factory=list)
    task: TemplateTask = "generate"

    @field_validator("parameters")
    @classmethod
    def _unique_names(cls, params: list[PromptParameter]) -> list[PromptParameter]:
        names = [p.name for p in params]
        if len(names) != len(set(names)):
            raise ValueError("Parameter names must be unique.")
        return params

    @model_validator(mode="after")
    def _variables_declared(self) -> PromptSpec:
        declared = {p.name for p in self.parameters}
        used = template_variables(self.system_prompt) | template_variables(self.user_prompt)
        missing = used - declared
        if missing:
            raise ValueError(f"Template uses undeclared parameter(s): {', '.join(sorted(missing))}")
        return self


class RenderedPrompt(BaseModel):
    key: str
    system: str
    user: str
    params: dict[str, Any]


_VAR_RE = re.compile(r"{{\s*([a-zA-Z_][a-zA-Z0-9_]*)")
_BLOCK_RE = re.compile(r"{%\s*(?:if|elif|for\s+\w+\s+in)\s+([a-zA-Z_][a-zA-Z0-9_]*)")
_LOOP_VAR_RE = re.compile(r"{%\s*for\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+in")
_BUILTINS = {"loop", "true", "false", "none", "not"}


def template_variables(template: str) -> set[str]:
    """Top-level variables referenced in a Jinja2 template (excluding loop vars)."""
    names = set(_VAR_RE.findall(template)) | set(_BLOCK_RE.findall(template))
    return names - set(_LOOP_VAR_RE.findall(template)) - _BUILTINS
