"""The sandboxed Jinja environment that renders step inputs and conditions.

Workflow definitions are user-authored, so they are rendered in a sandbox and
with ``StrictUndefined``: a typo such as ``steps.notes.tldrr`` fails the step
loudly instead of silently sending an empty prompt to the model.
"""

from __future__ import annotations

from typing import Any

from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

env = SandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True,
                           autoescape=False)


def render(source: str, scope: dict[str, Any]) -> str:
    return env.from_string(source).render(**scope).strip()


def evaluate(expression: str, scope: dict[str, Any]) -> Any:
    return env.compile_expression(expression, undefined_to_none=False)(**scope)
