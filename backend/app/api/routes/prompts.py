"""Prompt Library: browse, preview, test and maintain prompt templates."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_llm
from app.db.database import get_db
from app.llm.gateway import LLMGateway
from app.prompts.models import PromptSpec
from app.prompts.registry import get_template
from app.schemas.api import (
    PromptCloneRequest,
    PromptParamsRequest,
    PromptTemplateOut,
    PromptTestResponse,
    RenderedOut,
    UsageInfo,
)
from app.services import prompts

router = APIRouter(prefix="/prompts", tags=["prompts"])

# Template keys contain dots ("content.rewrite"); the default path converter
# accepts them. Literal paths are declared first so they are not captured as keys.


@router.get("/categories", summary="Template categories with counts")
def categories(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return prompts.categories(db)


@router.post("/draft/test", response_model=PromptTestResponse,
             summary="Run an unsaved template (prompt playground)")
def test_draft(template: PromptSpec = Body(...), params: dict[str, Any] = Body(default_factory=dict),
               llm: LLMGateway = Depends(get_llm)):
    rendered, response = prompts.try_draft(llm, template, params)
    return _test_response(rendered, response)


@router.get("", response_model=list[PromptTemplateOut], summary="List templates")
def list_templates(category: str | None = Query(None, max_length=50),
                   search: str | None = Query(None, max_length=100),
                   builtin: bool | None = None, db: Session = Depends(get_db)):
    return prompts.list_templates(db, category, search, builtin)


@router.post("", response_model=PromptTemplateOut, status_code=status.HTTP_201_CREATED,
             summary="Create a custom template")
def create_template(spec: PromptSpec, db: Session = Depends(get_db)):
    return prompts.create_template(db, spec)


@router.get("/{key}", response_model=PromptTemplateOut, summary="One template")
def get_one(key: str, db: Session = Depends(get_db)):
    return get_template(db, key)


@router.put("/{key}", response_model=PromptTemplateOut,
            summary="Update a custom template (its version increases when anything changes)")
def update_template(key: str, spec: PromptSpec, db: Session = Depends(get_db)):
    return prompts.update_template(db, key, spec)


@router.delete("/{key}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a custom template")
def delete_template(key: str, db: Session = Depends(get_db)):
    prompts.delete_template(db, key)


@router.post("/{key}/clone", response_model=PromptTemplateOut, status_code=status.HTTP_201_CREATED,
             summary="Copy a template (e.g. a built-in) into an editable one")
def clone_template(key: str, body: PromptCloneRequest | None = None, db: Session = Depends(get_db)):
    body = body or PromptCloneRequest()
    return prompts.clone_template(db, key, body.key, body.name)


@router.post("/{key}/render", response_model=RenderedOut,
             summary="Preview the exact prompt for given parameters (no model call)")
def render(key: str, body: PromptParamsRequest, db: Session = Depends(get_db)):
    rendered = prompts.render(db, key, body.params)
    return RenderedOut(key=rendered.key, system=rendered.system, user=rendered.user)


@router.post("/{key}/test", response_model=PromptTestResponse,
             summary="Run a saved template with given parameters and return the raw output")
def test_template(key: str, body: PromptParamsRequest, db: Session = Depends(get_db),
                  llm: LLMGateway = Depends(get_llm)):
    rendered, response = prompts.try_template(db, llm, key, body.params)
    return _test_response(rendered, response)


def _test_response(rendered, response) -> PromptTestResponse:
    return PromptTestResponse(rendered=RenderedOut(key=rendered.key, system=rendered.system, user=rendered.user),
                              output=response.text, usage=UsageInfo.from_response(response))
