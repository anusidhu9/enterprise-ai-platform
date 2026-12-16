"""Information extraction and classification."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_llm
from app.db.database import get_db
from app.llm.gateway import LLMGateway
from app.schemas.api import (
    ClassifyRequest,
    CustomExtractionRequest,
    StructuredResponse,
    TextRequest,
    UsageInfo,
)
from app.services import extraction

router = APIRouter(prefix="/extraction", tags=["extraction"])


def _respond(result, response, data=None) -> StructuredResponse:
    return StructuredResponse(result_id=result.id, data=data if data is not None else result.output,
                              usage=UsageInfo.from_response(response))


@router.post("/entities", response_model=StructuredResponse,
             summary="Extract entities, topics, key points and dates")
def entities(body: TextRequest, db: Session = Depends(get_db), llm: LLMGateway = Depends(get_llm)):
    return _respond(*extraction.extract_entities(db, llm, body.text))


@router.post("/custom", response_model=StructuredResponse,
             summary="Extract user-defined fields as JSON (null when not found)")
def custom(body: CustomExtractionRequest, db: Session = Depends(get_db),
           llm: LLMGateway = Depends(get_llm)):
    fields = [f.model_dump() for f in body.fields]
    result, response = extraction.extract_custom(db, llm, body.text, fields)
    return _respond(result, response, result.output["values"])


@router.post("/classify", response_model=StructuredResponse,
             summary="Classify text into one of the given categories")
def classify(body: ClassifyRequest, db: Session = Depends(get_db), llm: LLMGateway = Depends(get_llm)):
    return _respond(*extraction.classify(db, llm, body.text, body.categories))
