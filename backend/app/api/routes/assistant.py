"""AI assistant: conversations and chat."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_llm
from app.db.database import get_db
from app.llm.gateway import LLMGateway
from app.schemas.api import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationDetail,
    ConversationOut,
    ConversationUpdate,
    MessageOut,
    UsageInfo,
)
from app.services import assistant

router = APIRouter(prefix="/assistant", tags=["assistant"])


def _out(conv, count: int) -> ConversationOut:
    return ConversationOut.model_validate(conv).model_copy(update={"message_count": count})


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED,
             summary="Start a conversation")
def create_conversation(body: ConversationCreate, db: Session = Depends(get_db)):
    return _out(assistant.create_conversation(db, body.title, body.persona, body.document_id), 0)


@router.get("/conversations", response_model=list[ConversationOut], summary="List conversations")
def list_conversations(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                       db: Session = Depends(get_db)):
    return [_out(conv, n) for conv, n in assistant.list_conversations(db, limit, offset)]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail,
            summary="Conversation with its messages")
def get_conversation(conversation_id: int, db: Session = Depends(get_db)):
    conv = assistant.get_conversation(db, conversation_id)
    base = _out(conv, len(conv.messages))
    return ConversationDetail(**base.model_dump(),
                              messages=[MessageOut.model_validate(m) for m in conv.messages])


@router.patch("/conversations/{conversation_id}", response_model=ConversationOut,
              summary="Rename, change persona or attach/detach a document")
def update_conversation(conversation_id: int, body: ConversationUpdate, db: Session = Depends(get_db)):
    conv = assistant.update_conversation(db, conversation_id, title=body.title, persona=body.persona,
                                         document_id=body.document_id,
                                         detach_document=body.detach_document)
    return _out(conv, len(conv.messages))


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a conversation and its messages")
def delete_conversation(conversation_id: int, db: Session = Depends(get_db)):
    assistant.delete_conversation(db, conversation_id)


@router.post("/conversations/{conversation_id}/messages", response_model=ChatResponse,
             summary="Send a message and get the assistant's reply")
def send_message(conversation_id: int, body: ChatRequest, db: Session = Depends(get_db),
                 llm: LLMGateway = Depends(get_llm)):
    user_msg, reply, response = assistant.send_message(db, llm, conversation_id, body.message)
    return ChatResponse(conversation_id=conversation_id,
                        user_message=MessageOut.model_validate(user_msg),
                        reply=MessageOut.model_validate(reply),
                        usage=UsageInfo.from_response(response))
