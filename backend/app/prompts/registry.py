"""Template lookup, parameter validation and rendering.

Templates are rendered with a *sandboxed* Jinja2 environment and
``StrictUndefined``, so user-authored templates cannot execute arbitrary code
and a typo in a variable name fails loudly instead of sending an empty prompt.
"""

from __future__ import annotations

from typing import Any

from jinja2 import StrictUndefined, TemplateError
from jinja2.sandbox import SandboxedEnvironment
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, ValidationFailedError
from app.db.models import PromptTemplate
from app.prompts.models import PromptParameter, RenderedPrompt

_env = SandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True,
                            autoescape=False)

MAX_PARAM_CHARS = 400_000


def get_template(db: Session, key: str) -> PromptTemplate:
    template = db.scalar(select(PromptTemplate).where(PromptTemplate.key == key))
    if template is None:
        raise NotFoundError(f"Prompt template '{key}' not found.")
    return template


def validate_params(definitions: list[PromptParameter], params: dict[str, Any]) -> dict[str, Any]:
    """Apply defaults, check required/enum constraints and coerce types."""
    clean: dict[str, Any] = {}
    errors: list[str] = []
    for p in definitions:
        value = params.get(p.name)
        if value in (None, "", []):
            value = p.default
        if value in (None, "", []):
            if p.required:
                errors.append(f"'{p.name}' is required")
            clean[p.name] = [] if p.type == "list" else ("" if p.type != "boolean" else False)
            continue
        try:
            if p.type == "integer":
                value = int(value)
            elif p.type == "boolean":
                value = value if isinstance(value, bool) else str(value).lower() in {"true", "1", "yes"}
            elif p.type == "list":
                value = value if isinstance(value, list) else [v.strip() for v in str(value).splitlines() if v.strip()]
            else:
                value = str(value)
        except (TypeError, ValueError):
            errors.append(f"'{p.name}' must be of type {p.type}")
            continue
        if p.type == "enum" and value not in p.options:
            errors.append(f"'{p.name}' must be one of: {', '.join(p.options)}")
        if isinstance(value, str) and len(value) > MAX_PARAM_CHARS:
            errors.append(f"'{p.name}' exceeds {MAX_PARAM_CHARS:,} characters")
        clean[p.name] = value
    if errors:
        raise ValidationFailedError("Invalid prompt parameters: " + "; ".join(errors),
                                    details={"errors": errors})
    # Pass through extra params (e.g. context injected by services) untouched.
    for k, v in params.items():
        clean.setdefault(k, v)
    return clean


def render_strings(system: str, user: str, definitions: list[PromptParameter],
                   params: dict[str, Any], key: str = "adhoc") -> RenderedPrompt:
    values = validate_params(definitions, params)
    try:
        rendered_system = _env.from_string(system).render(**values).strip() if system else ""
        rendered_user = _env.from_string(user).render(**values).strip()
    except TemplateError as exc:
        raise ValidationFailedError(f"Template rendering failed: {exc}") from exc
    return RenderedPrompt(key=key, system=rendered_system, user=rendered_user, params=values)


def render_template(template: PromptTemplate, params: dict[str, Any]) -> RenderedPrompt:
    definitions = [PromptParameter(**p) for p in template.parameters]
    return render_strings(template.system_prompt, template.user_prompt, definitions, params, template.key)
