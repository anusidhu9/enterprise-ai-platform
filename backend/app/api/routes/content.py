"""Business content generation, rewriting and summarisation."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_llm
from app.db.database import get_db
from app.llm.gateway import LLMGateway
from app.schemas.api import (
    ContentResponse,
    GenerateRequest,
    RewriteRequest,
    SummarizeRequest,
    UsageInfo,
)
from app.services import content

router = APIRouter(prefix="/content", tags=["content"])


def _respond(result, response) -> ContentResponse:
    return ContentResponse(result_id=result.id, content=result.output["content"],
                           usage=UsageInfo.from_response(response))


@router.post("/generate", response_model=ContentResponse,
             summary="Draft an email, report, proposal, announcement or social post")
def generate(body: GenerateRequest, db: Session = Depends(get_db), llm: LLMGateway = Depends(get_llm)):
    params = body.model_dump()
    params["key_points"] = [p.strip() for p in body.key_points if p.strip()]
    return _respond(*content.generate(db, llm, params))


@router.post("/rewrite", response_model=ContentResponse, summary="Rewrite text in a chosen style")
def rewrite(body: RewriteRequest, db: Session = Depends(get_db), llm: LLMGateway = Depends(get_llm)):
    return _respond(*content.rewrite(db, llm, body.text, body.style))


@router.post("/summarize", response_model=ContentResponse, summary="Summarise text")
def summarize(body: SummarizeRequest, db: Session = Depends(get_db), llm: LLMGateway = Depends(get_llm)):
    return _respond(*content.summarize(db, llm, body.text, body.length))
