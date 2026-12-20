"""Prompt Library management: browse, render, test, and maintain custom templates.

Built-in templates are owned by code and re-seeded on startup (see
``app.db.seed``), so they are read-only here; users clone one to experiment.
Custom templates get a version number that increases on every change, so test
results and usage rows can be traced to the wording that produced them.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError
from app.db.models import PromptTemplate
from app.llm.base import LLMResponse
from app.llm.gateway import LLMGateway
from app.prompts.models import PromptParameter, PromptSpec, RenderedPrompt
from app.prompts.registry import get_template, render_strings, render_template

FEATURE = "prompts"
_SPEC_FIELDS = ("name", "category", "description", "system_prompt", "user_prompt", "task")


def list_templates(db: Session, category: str | None = None, search: str | None = None,
                   builtin: bool | None = None) -> list[PromptTemplate]:
    query = select(PromptTemplate)
    if category:
        query = query.where(PromptTemplate.category == category)
    if builtin is not None:
        query = query.where(PromptTemplate.is_builtin == builtin)
    if search:
        like = f"%{search.lower()}%"
        query = query.where(or_(func.lower(PromptTemplate.name).like(like),
                                func.lower(PromptTemplate.key).like(like),
                                func.lower(PromptTemplate.description).like(like)))
    return list(db.scalars(query.order_by(PromptTemplate.category, PromptTemplate.key)))


def categories(db: Session) -> list[dict[str, Any]]:
    rows = db.execute(select(PromptTemplate.category, func.count(PromptTemplate.id))
                      .group_by(PromptTemplate.category).order_by(PromptTemplate.category))
    return [{"category": c, "count": n} for c, n in rows]


def create_template(db: Session, spec: PromptSpec) -> PromptTemplate:
    if db.scalar(select(PromptTemplate.id).where(PromptTemplate.key == spec.key)) is not None:
        raise ConflictError(f"A prompt template with key '{spec.key}' already exists.")
    row = PromptTemplate(key=spec.key, version=1, is_builtin=False, **_fields(spec))
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def update_template(db: Session, key: str, spec: PromptSpec) -> PromptTemplate:
    row = _editable(db, key)
    if spec.key != key:
        raise ConflictError("A template's key cannot be changed; clone it under the new key instead.")
    fields = _fields(spec)
    if any(getattr(row, k) != v for k, v in fields.items()):
        for k, v in fields.items():
            setattr(row, k, v)
        row.version += 1
        db.commit()
        db.refresh(row)
    return row


def clone_template(db: Session, key: str, new_key: str | None = None,
                   name: str | None = None) -> PromptTemplate:
    source = get_template(db, key)
    new_key = new_key or _copy_key(db, source.key)
    spec = PromptSpec(key=new_key, name=name or f"{source.name} (copy)", category=source.category,
                      description=source.description, system_prompt=source.system_prompt,
                      user_prompt=source.user_prompt, task=source.task,
                      parameters=[PromptParameter(**p) for p in source.parameters])
    return create_template(db, spec)


def delete_template(db: Session, key: str) -> None:
    db.delete(_editable(db, key))
    db.commit()


def _editable(db: Session, key: str) -> PromptTemplate:
    row = get_template(db, key)
    if row.is_builtin:
        raise ConflictError("Built-in templates are read-only. Clone it to make an editable copy.")
    return row


def _fields(spec: PromptSpec) -> dict[str, Any]:
    return {**{f: getattr(spec, f) for f in _SPEC_FIELDS},
            "parameters": [p.model_dump() for p in spec.parameters]}


def _copy_key(db: Session, key: str) -> str:
    for n in range(1, 100):
        candidate = f"{key}-copy" if n == 1 else f"{key}-copy{n}"
        if db.scalar(select(PromptTemplate.id).where(PromptTemplate.key == candidate)) is None:
            return candidate[:100]
    raise ConflictError("Too many copies of this template; choose a key.")


# --------------------------------------------------------- render & test ---
def render(db: Session, key: str, params: dict[str, Any]) -> RenderedPrompt:
    """Preview the exact prompt that would be sent, without calling the model."""
    return render_template(get_template(db, key), params)


def try_template(db: Session, gateway: LLMGateway, key: str,
                  params: dict[str, Any]) -> tuple[RenderedPrompt, LLMResponse]:
    template = get_template(db, key)
    rendered = render_template(template, params)
    response = gateway.run_rendered(rendered, template.task, feature=FEATURE, operation="test",
                                    prompt_key=template.key)
    return rendered, response


def try_draft(gateway: LLMGateway, spec: PromptSpec,
               params: dict[str, Any]) -> tuple[RenderedPrompt, LLMResponse]:
    """Run an unsaved template (prompt playground). Usage is recorded under ``draft:<key>``."""
    rendered = render_strings(spec.system_prompt, spec.user_prompt, spec.parameters, params,
                              f"draft:{spec.key}")
    response = gateway.run_rendered(rendered, spec.task, feature=FEATURE, operation="draft")
    return rendered, response
