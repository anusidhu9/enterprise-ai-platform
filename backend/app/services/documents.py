"""Document intelligence: upload, statistics, AI analysis, Q&A and summaries.

Documents longer than ``LLM_CHAR_LIMIT`` are truncated before being sent to the
model; responses flag this so the UI can tell the user that only the first part
was analysed.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.models import AIResult, Document
from app.documents.parsers import parse_document
from app.llm import local_nlp as nlp
from app.llm.base import LLMResponse
from app.llm.gateway import LLMGateway
from app.schemas.ai_outputs import DocumentAnalysis, DocumentAnswer, StructuredSummary
from app.services.history import record_result

LLM_CHAR_LIMIT = 150_000
WORDS_PER_MINUTE = 230


# --------------------------------------------------------------- upload ---
def compute_stats(text: str) -> dict[str, Any]:
    word_count = len(text.split())
    return {
        "char_count": len(text),
        "word_count": word_count,
        "sentence_count": len(nlp.split_sentences(text)),
        "paragraph_count": len([p for p in text.split("\n\n") if p.strip()]),
        "reading_time_minutes": round(max(word_count / WORDS_PER_MINUTE, 0.1), 1),
        "estimated_tokens": nlp.estimate_tokens(text),
        "keywords": nlp.extract_keywords(text, 10),
        "truncated_for_llm": len(text) > LLM_CHAR_LIMIT,
    }


def create_document(db: Session, filename: str, data: bytes) -> tuple[Document, list[str]]:
    parsed = parse_document(filename, data)
    stats = compute_stats(parsed.text)
    doc = Document(
        filename=filename[:255],
        file_type=parsed.file_type,
        size_bytes=len(data),
        page_count=parsed.page_count,
        word_count=stats["word_count"],
        text=parsed.text,
        stats=stats,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc, parsed.warnings


def get_document(db: Session, document_id: int) -> Document:
    doc = db.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found.")
    return doc


def list_documents(db: Session, limit: int = 50, offset: int = 0) -> list[Document]:
    return list(db.scalars(select(Document).order_by(Document.id.desc()).limit(limit).offset(offset)))


def delete_document(db: Session, document_id: int) -> None:
    db.delete(get_document(db, document_id))  # conversations are detached (ON DELETE SET NULL)
    db.commit()


# ------------------------------------------------------------------- AI ---
def llm_text(doc: Document) -> str:
    return doc.text[:LLM_CHAR_LIMIT]


def analyze(db: Session, gateway: LLMGateway, document_id: int,
            refresh: bool = False) -> tuple[Document, LLMResponse | None]:
    """Full analysis, cached on the document; ``refresh`` forces a new LLM call."""
    doc = get_document(db, document_id)
    if doc.analysis and not refresh:
        return doc, None
    parsed, response = gateway.run_template(
        "documents.analyze", {"text": llm_text(doc), "filename": doc.filename},
        feature="documents", operation="analyze", output_model=DocumentAnalysis,
    )
    doc.analysis = parsed.model_dump()
    db.commit()
    record_result(db, "documents", f"Analysis: {doc.filename}", doc.text,
                  {"document_id": doc.id, **doc.analysis})
    return doc, response


def ask(db: Session, gateway: LLMGateway, document_id: int,
        question: str) -> tuple[AIResult, LLMResponse]:
    doc = get_document(db, document_id)
    parsed, response = gateway.run_template(
        "documents.qa", {"text": llm_text(doc), "question": question},
        feature="documents", operation="qa", output_model=DocumentAnswer,
    )
    output = {"document_id": doc.id, "question": question, **parsed.model_dump()}
    return record_result(db, "documents", f"Q&A: {doc.filename}", question, output), response


def structured_summary(db: Session, gateway: LLMGateway,
                       document_id: int) -> tuple[AIResult, LLMResponse]:
    doc = get_document(db, document_id)
    parsed, response = gateway.run_template(
        "documents.structured_summary", {"text": llm_text(doc)},
        feature="documents", operation="summary", output_model=StructuredSummary,
    )
    output = {"document_id": doc.id, **parsed.model_dump()}
    return record_result(db, "documents", f"Summary: {doc.filename}", doc.text, output), response
