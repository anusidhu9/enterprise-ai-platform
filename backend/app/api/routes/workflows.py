"""Workflow automation: definitions, step catalogue and runs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_llm
from app.db.database import get_db
from app.llm.gateway import LLMGateway
from app.schemas.api import CloneRequest, Page, RunOut, RunRequest, RunSummary, WorkflowOut
from app.services import workflows
from app.workflows.models import WorkflowSpec
from app.workflows.steps import catalog

router = APIRouter(prefix="/workflows", tags=["workflows"])

# Literal paths are declared before "/{workflow_id}" so they are not captured by it.


@router.get("/step-types", summary="Available step types with their config schema")
def step_types() -> list[dict[str, Any]]:
    return catalog()


@router.get("/runs", response_model=Page, summary="Recent runs across all workflows")
def list_all_runs(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
                  db: Session = Depends(get_db)):
    total, rows = workflows.list_runs(db, None, limit, offset)
    return Page(total=total, items=[RunSummary.model_validate(r) for r in rows])


@router.get("/runs/{run_id}", response_model=RunOut, summary="One run with per-step results")
def get_run(run_id: int, db: Session = Depends(get_db)):
    return RunOut.from_run(workflows.get_run(db, run_id))


@router.get("", response_model=list[WorkflowOut], summary="List workflows (built-ins first)")
def list_workflows(db: Session = Depends(get_db)):
    return workflows.list_workflows(db)


@router.post("", response_model=WorkflowOut, status_code=status.HTTP_201_CREATED,
             summary="Create a custom workflow")
def create_workflow(spec: WorkflowSpec, db: Session = Depends(get_db)):
    return workflows.create_workflow(db, spec)


@router.get("/{workflow_id}", response_model=WorkflowOut, summary="One workflow definition")
def get_workflow(workflow_id: int, db: Session = Depends(get_db)):
    return workflows.get_workflow(db, workflow_id)


@router.put("/{workflow_id}", response_model=WorkflowOut, summary="Replace a custom workflow")
def update_workflow(workflow_id: int, spec: WorkflowSpec, db: Session = Depends(get_db)):
    return workflows.update_workflow(db, workflow_id, spec)


@router.delete("/{workflow_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a custom workflow and its runs")
def delete_workflow(workflow_id: int, db: Session = Depends(get_db)):
    workflows.delete_workflow(db, workflow_id)


@router.post("/{workflow_id}/clone", response_model=WorkflowOut, status_code=status.HTTP_201_CREATED,
             summary="Copy a workflow (e.g. a built-in) into an editable one")
def clone_workflow(workflow_id: int, body: CloneRequest | None = None, db: Session = Depends(get_db)):
    return workflows.clone_workflow(db, workflow_id, body.name if body else None)


@router.post("/{workflow_id}/runs", response_model=RunOut, status_code=status.HTTP_201_CREATED,
             summary="Run a workflow on text or an uploaded document (status: completed or failed)")
def run_workflow(workflow_id: int, body: RunRequest, db: Session = Depends(get_db),
                 llm: LLMGateway = Depends(get_llm)):
    run = workflows.run_workflow(db, llm, workflow_id, body.input_text, body.document_id)
    return RunOut.from_run(run)


@router.get("/{workflow_id}/runs", response_model=Page, summary="Runs of one workflow, newest first")
def list_runs(workflow_id: int, limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
              db: Session = Depends(get_db)):
    total, rows = workflows.list_runs(db, workflow_id, limit, offset)
    return Page(total=total, items=[RunSummary.model_validate(r) for r in rows])
