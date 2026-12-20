"""Workflow definition contracts.

A workflow is an ordered list of steps. Each step reads its input from a Jinja
template over the run's scope:

* ``input``: the text the run was started with;
* ``previous``: the output of the most recent step that ran (``{"text": input}``
  before the first step);
* ``steps.<id>``: the output of an earlier step, e.g. ``steps.triage.urgency``.

A step may carry a ``when`` expression; if it evaluates false the step is
skipped (and is then absent from ``steps``, so later references should guard
with ``steps.x is defined``). Definitions are checked when saved: unknown step
types, invalid config, template syntax errors, unknown variables and references
to steps that are not *earlier* in the list are all rejected.
"""

from __future__ import annotations

import re
from typing import Any

from jinja2 import TemplateSyntaxError, meta
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.workflows.scope import env
from app.workflows.steps import STEP_TYPES

MAX_STEPS = 12
SCOPE_NAMES = {"input", "previous", "steps"}
DEFAULT_INPUT = "{{ previous.text }}"
_STEP_REF = re.compile(r"""steps\s*(?:\.\s*([A-Za-z_]\w*)|\[\s*['"]([A-Za-z_]\w*)['"]\s*\])""")


class StepSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=40)
    type: str
    name: str = Field(default="", max_length=120)
    input: str = Field(default=DEFAULT_INPUT, min_length=1, max_length=4000)
    when: str | None = Field(default=None, max_length=1000)
    continue_on_error: bool = False
    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known_type_and_valid_config(self) -> StepSpec:
        step_type = STEP_TYPES.get(self.type)
        if step_type is None:
            raise ValueError(f"Step '{self.id}': unknown type '{self.type}'. "
                             f"Available: {', '.join(STEP_TYPES)}")
        try:
            parsed = step_type.config.model_validate(self.config)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}"
                                 for e in exc.errors())
            raise ValueError(f"Step '{self.id}' has invalid config: {problems}") from None
        self.config = parsed.model_dump(mode="json", exclude_none=True)
        if not self.name:
            self.name = step_type.name
        return self

    def sources(self) -> list[tuple[str, str, bool]]:
        """(label, source, is_expression) for every template/expression in the step."""
        step_type = STEP_TYPES[self.type]
        out: list[tuple[str, str, bool]] = [("input", self.input, False)]
        if self.when:
            out.append(("when", self.when, True))
        for key in step_type.templates:
            if self.config.get(key):
                out.append((f"config.{key}", self.config[key], False))
        for key in step_type.expressions:
            if self.config.get(key):
                out.append((f"config.{key}", self.config[key], True))
        if self.type == "prompt":
            out += [(f"config.params.{k}", v, False) for k, v in self.config.get("params", {}).items()]
        return out


class WorkflowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    input_label: str = Field(default="Input text", min_length=1, max_length=200)
    steps: list[StepSpec] = Field(min_length=1, max_length=MAX_STEPS)

    @field_validator("name")
    @classmethod
    def _strip(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Name must not be blank.")
        return v.strip()

    @model_validator(mode="after")
    def _references(self) -> WorkflowSpec:
        errors: list[str] = []
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                errors.append(f"Duplicate step id '{step.id}'.")
            for label, source, is_expr in step.sources():
                errors += _check_source(step.id, label, source, is_expr, seen)
            seen.add(step.id)
        if errors:
            raise ValueError(" ".join(errors))
        return self


def _check_source(step_id: str, label: str, source: str, is_expr: bool, earlier: set[str]) -> list[str]:
    where = f"Step '{step_id}' {label}"
    try:
        ast = env.parse("{{ (" + source + ") }}" if is_expr else source)
    except TemplateSyntaxError as exc:
        kind = "expression" if is_expr else "template"
        return [f"{where}: invalid {kind} ({exc.message})."]
    errors = []
    unknown = meta.find_undeclared_variables(ast) - SCOPE_NAMES
    if unknown:
        errors.append(f"{where}: unknown variable(s) {', '.join(sorted(unknown))}; "
                      f"use input, previous or steps.<id>.")
    for match in _STEP_REF.finditer(source):
        ref = match.group(1) or match.group(2)
        if ref not in earlier:
            errors.append(f"{where}: refers to step '{ref}', which is not an earlier step.")
    return errors
