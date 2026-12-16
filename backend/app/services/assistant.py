"""AI assistant: conversations with persistent memory and optional document context.

Memory model: the most recent ``HISTORY_MESSAGES`` turns are replayed to the
model, trimmed further if they exceed ``HISTORY_CHARS`` so long conversations
stay within the context budget. Both turns of an exchange are stored only after
the model replies, so a failed call never leaves a dangling user message.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.models import Conversation, Document, Message, utcnow
from app.llm.base import LLMMessage, LLMResponse
from app.llm.gateway import LLMGateway

HISTORY_MESSAGES = 20
HISTORY_CHARS = 60_000
DOCUMENT_CHARS = 150_000
TITLE_WORDS = 8

PERSONAS: dict[str, str] = {
    "general": "",
    "analyst": ("Act as a business analyst: quantify where possible, separate facts from "
                "assumptions and end with clear recommendations."),
    "writer": ("Act as a professional business writer: favour clear structure, plain language "
               "and polished, ready-to-use text."),
    "support": ("Act as a customer-support specialist: be empathetic, give step-by-step "
                "resolutions and confirm next steps."),
    "technical": ("Act as a senior technical advisor: be precise, include examples or code "
                  "where helpful and flag trade-offs."),
}


# -------------------------------------------------------- conversations ---
def create_conversation(db: Session, title: str | None = None, persona: str = "general",
                        document_id: int | None = None) -> Conversation:
    if document_id is not None:
        _require_document(db, document_id)
    conv = Conversation(title=(title or "New conversation").strip(), persona=persona,
                        document_id=document_id)
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


def get_conversation(db: Session, conversation_id: int) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise NotFoundError(f"Conversation {conversation_id} not found.")
    return conv


def list_conversations(db: Session, limit: int = 50, offset: int = 0) -> list[tuple[Conversation, int]]:
    counts = (select(Message.conversation_id, func.count(Message.id).label("n"))
              .group_by(Message.conversation_id).subquery())
    rows = db.execute(
        select(Conversation, func.coalesce(counts.c.n, 0))
        .outerjoin(counts, counts.c.conversation_id == Conversation.id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .limit(limit).offset(offset)
    ).all()
    return [(conv, n) for conv, n in rows]


def update_conversation(db: Session, conversation_id: int, *, title: str | None = None,
                        persona: str | None = None, document_id: int | None = None,
                        detach_document: bool = False) -> Conversation:
    conv = get_conversation(db, conversation_id)
    if title is not None:
        conv.title = title.strip()
    if persona is not None:
        conv.persona = persona
    if detach_document:
        conv.document_id = None
    elif document_id is not None:
        _require_document(db, document_id)
        conv.document_id = document_id
    db.commit()
    db.refresh(conv)
    return conv


def delete_conversation(db: Session, conversation_id: int) -> None:
    db.delete(get_conversation(db, conversation_id))
    db.commit()


# ----------------------------------------------------------------- chat ---
def send_message(db: Session, gateway: LLMGateway, conversation_id: int,
                 text: str) -> tuple[Message, Message, LLMResponse]:
    conv = get_conversation(db, conversation_id)
    history = build_history(conv.messages)
    params = {"message": text, "document_text": _document_text(db, conv.document_id)}

    response: LLMResponse = gateway.run_template(
        "assistant.chat", params, feature="assistant", operation="chat",
        history=history, system_suffix=PERSONAS.get(conv.persona, ""),
    )

    user_msg = Message(role="user", content=text)
    reply = Message(role="assistant", content=response.text.strip(),
                    input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                    latency_ms=round(response.latency_ms, 1))
    conv.messages.extend([user_msg, reply])
    if conv.title == "New conversation" and not history:
        conv.title = auto_title(text)
    conv.updated_at = utcnow()  # adding messages alone does not touch the conversation row
    db.commit()
    db.refresh(user_msg)
    db.refresh(reply)
    return user_msg, reply, response


def build_history(messages: list[Message]) -> list[LLMMessage]:
    """Most recent turns within budget, starting with a user turn."""
    recent = messages[-HISTORY_MESSAGES:]
    selected: list[Message] = []
    total = 0
    for msg in reversed(recent):
        total += len(msg.content)
        if total > HISTORY_CHARS and selected:
            break
        selected.append(msg)
    selected.reverse()
    while selected and selected[0].role != "user":
        selected.pop(0)
    return [LLMMessage(role=m.role, content=m.content) for m in selected]  # type: ignore[arg-type]


def auto_title(text: str) -> str:
    words = " ".join(text.split()).split(" ")
    title = " ".join(words[:TITLE_WORDS]).strip(" .,:;!?")
    return (title + ("…" if len(words) > TITLE_WORDS else ""))[:200] or "New conversation"


def _require_document(db: Session, document_id: int) -> Document:
    doc = db.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found.")
    return doc


def _document_text(db: Session, document_id: int | None) -> str:
    if document_id is None:
        return ""
    doc = db.get(Document, document_id)
    return doc.text[:DOCUMENT_CHARS] if doc else ""
