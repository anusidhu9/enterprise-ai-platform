"""Business content generation, rewriting and summarisation."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.db.models import AIResult
from app.llm.base import LLMResponse
from app.llm.gateway import LLMGateway
from app.services.history import record_result


def _run(db: Session, gateway: LLMGateway, key: str, operation: str, params: dict[str, Any],
         title: str, input_text: str) -> tuple[AIResult, LLMResponse]:
    response: LLMResponse = gateway.run_template(key, params, feature="content", operation=operation)
    content = response.text.strip()
    result = record_result(db, "content", title, input_text,
                           {"operation": operation, "params": _public(params), "content": content})
    return result, response


def generate(db: Session, gateway: LLMGateway, params: dict[str, Any]) -> tuple[AIResult, LLMResponse]:
    ctype = params["content_type"].replace("_", " ")
    title = f"{ctype.capitalize()}: {params['topic']}"
    source = "\n".join([params["topic"], *params.get("key_points", []), params.get("context") or ""])
    return _run(db, gateway, "content.generate", "generate", params, title, source)


def rewrite(db: Session, gateway: LLMGateway, text: str, style: str) -> tuple[AIResult, LLMResponse]:
    return _run(db, gateway, "content.rewrite", "rewrite", {"text": text, "style": style},
                f"Rewrite ({style})", text)


def summarize(db: Session, gateway: LLMGateway, text: str, length: str) -> tuple[AIResult, LLMResponse]:
    return _run(db, gateway, "content.summarize", "summarize", {"text": text, "length": length},
                f"Summary ({length})", text)


def _public(params: dict[str, Any]) -> dict[str, Any]:
    """Parameters worth keeping in history; long source text is already in the preview."""
    return {k: v for k, v in params.items() if k not in {"text", "context"} and v not in (None, "", [])}
