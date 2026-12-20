"""Document upload, analysis, Q&A and summaries."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_llm
from app.core.config import Settings, get_settings
from app.core.exceptions import FileTooLargeError
from app.db.database import get_db
from app.db.models import Document
from app.llm.gateway import LLMGateway
from app.schemas.api import (
    AnalysisResponse,
    AskRequest,
    DocumentDetail,
    DocumentOut,
    StructuredResponse,
    UploadResponse,
    UsageInfo,
)
from app.services import documents

router = APIRouter(prefix="/documents", tags=["documents"])


def _out(doc: Document) -> DocumentOut:
    return DocumentOut.model_validate(doc).model_copy(update={"analyzed": doc.analysis is not None})


@router.post("", response_model=UploadResponse, status_code=status.HTTP_201_CREATED,
             summary="Upload a PDF, Word (.docx), text or Markdown file")
async def upload(file: UploadFile = File(...), db: Session = Depends(get_db),
                 settings: Settings = Depends(get_settings)):
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise FileTooLargeError(f"File exceeds the {settings.max_upload_mb} MB upload limit.")
    doc, warnings = documents.create_document(db, file.filename or "upload", data)
    return UploadResponse(document=_out(doc), warnings=warnings)


@router.get("", response_model=list[DocumentOut], summary="List uploaded documents")
def list_documents(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                   db: Session = Depends(get_db)):
    return [_out(d) for d in documents.list_documents(db, limit, offset)]


@router.get("/{document_id}", response_model=DocumentDetail, summary="Document with full text")
def get_document(document_id: int, db: Session = Depends(get_db)):
    doc = documents.get_document(db, document_id)
    return DocumentDetail(**_out(doc).model_dump(), text=doc.text, analysis=doc.analysis)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a document")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    documents.delete_document(db, document_id)


@router.post("/{document_id}/analyze", response_model=AnalysisResponse,
             summary="Summary, entities, dates, action items, risks (cached; refresh=true re-runs)")
def analyze(document_id: int, refresh: bool = Query(False), db: Session = Depends(get_db),
            llm: LLMGateway = Depends(get_llm)):
    doc, response = documents.analyze(db, llm, document_id, refresh)
    return AnalysisResponse(document_id=doc.id, analysis=doc.analysis or {}, cached=response is None,
                            truncated=doc.stats.get("truncated_for_llm", False),
                            usage=UsageInfo.from_response(response) if response else None)


@router.post("/{document_id}/ask", response_model=StructuredResponse,
             summary="Answer a question from the document, with supporting quotes")
def ask(document_id: int, body: AskRequest, db: Session = Depends(get_db),
        llm: LLMGateway = Depends(get_llm)):
    result, response = documents.ask(db, llm, document_id, body.question)
    return StructuredResponse(result_id=result.id, data=result.output,
                              usage=UsageInfo.from_response(response))


@router.post("/{document_id}/summary", response_model=StructuredResponse,
             summary="Structured summary: TL;DR, key points, decisions, actions, open questions")
def summary(document_id: int, db: Session = Depends(get_db), llm: LLMGateway = Depends(get_llm)):
    result, response = documents.structured_summary(db, llm, document_id)
    return StructuredResponse(result_id=result.id, data=result.output,
                              usage=UsageInfo.from_response(response))
