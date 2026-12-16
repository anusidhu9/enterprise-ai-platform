"""Idempotent seeding of built-in prompt templates and workflows.

Built-ins are upserted by key/name on every startup, so improving a built-in
template in code reaches existing databases; user-created records are untouched.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.models import PromptTemplate, Workflow

logger = get_logger(__name__)


def seed_prompts(db: Session) -> int:
    from app.prompts.library import BUILTIN_PROMPTS

    count = 0
    for spec in BUILTIN_PROMPTS:
        existing = db.scalar(select(PromptTemplate).where(PromptTemplate.key == spec.key))
        fields = {
            "name": spec.name,
            "category": spec.category,
            "description": spec.description,
            "system_prompt": spec.system_prompt,
            "user_prompt": spec.user_prompt,
            "parameters": [p.model_dump() for p in spec.parameters],
            "task": spec.task,
            "is_builtin": True,
        }
        if existing is None:
            db.add(PromptTemplate(key=spec.key, version=1, **fields))
            count += 1
        elif existing.is_builtin:
            changed = any(getattr(existing, k) != v for k, v in fields.items())
            if changed:
                for k, v in fields.items():
                    setattr(existing, k, v)
                existing.version += 1
    db.commit()
    return count


def seed_workflows(db: Session) -> int:
    from app.workflows.library import BUILTIN_WORKFLOWS

    count = 0
    for spec in BUILTIN_WORKFLOWS:
        existing = db.scalar(select(Workflow).where(Workflow.name == spec["name"]))
        if existing is None:
            db.add(Workflow(is_builtin=True, **spec))
            count += 1
        elif existing.is_builtin:
            existing.description = spec["description"]
            existing.input_label = spec["input_label"]
            existing.steps = spec["steps"]
    db.commit()
    return count


def seed_defaults(db: Session) -> None:
    prompts = seed_prompts(db)
    workflows = seed_workflows(db)
    if prompts or workflows:
        logger.info("Seeded %d prompt templates and %d workflows", prompts, workflows)
