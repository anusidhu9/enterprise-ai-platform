"""Activity feed of AI results (generated content, extractions, analyses)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.models import AIResult

PREVIEW_CHARS = 300


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def record_result(db: Session, feature: str, title: str, input_text: str,
                  output: dict[str, Any]) -> AIResult:
    row = AIResult(feature=feature, title=title[:255], input_preview=preview(input_text), output=output)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def list_results(db: Session, feature: str | None = None, limit: int = 20,
                 offset: int = 0) -> tuple[int, list[AIResult]]:
    query = select(AIResult)
    count = select(func.count(AIResult.id))
    if feature:
        query = query.where(AIResult.feature == feature)
        count = count.where(AIResult.feature == feature)
    rows = db.scalars(query.order_by(AIResult.id.desc()).limit(limit).offset(offset)).all()
    return db.scalar(count) or 0, list(rows)


def get_result(db: Session, result_id: int) -> AIResult:
    row = db.get(AIResult, result_id)
    if row is None:
        raise NotFoundError(f"Result {result_id} not found.")
    return row


def delete_result(db: Session, result_id: int) -> None:
    db.delete(get_result(db, result_id))
    db.commit()
