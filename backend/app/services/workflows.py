"""Workflow management and execution.

Built-in workflows are read-only (they are re-seeded from code on startup);
users create their own, or clone a built-in and edit the copy. Runs execute
synchronously and are persisted with per-step results, so a failed run shows
exactly which step broke and what the earlier steps produced.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError, WorkflowError
from app.core.logging import get_logger
from app.db.models import Workflow, WorkflowRun
from app.llm.gateway import LLMGateway
from app.services.documents import get_document
from app.services.history import record_result
from app.workflows import engine
from app.workflows.models import WorkflowSpec

logger = get_logger(__name__)

# ------------------------------------------------------------- definitions ---
def list_workflows(db: Session) -> list[Workflow]:
    return list(db.scalars(select(Workflow).order_by(Workflow.is_builtin.desc(), Workflow.name)))


def get_workflow(db: Session, workflow_id: int) -> Workflow:
    wf = db.get(Workflow, workflow_id)
    if wf is None:
        raise NotFoundError(f"Workflow {workflow_id} not found.")
    return wf


def _ensure_unique_name(db: Session, name: str, exclude_id: int | None = None) -> None:
    query = select(Workflow.id).where(func.lower(Workflow.name) == name.lower())
    if exclude_id is not None:
        query = query.where(Workflow.id != exclude_id)
    if db.scalar(query) is not None:
        raise ConflictError(f"A workflow named '{name}' already exists.")


def create_workflow(db: Session, spec: WorkflowSpec) -> Workflow:
    _ensure_unique_name(db, spec.name)
    wf = Workflow(is_builtin=False, **spec.model_dump(mode="json"))
    db.add(wf)
    db.commit()
    db.refresh(wf)
    return wf


def update_workflow(db: Session, workflow_id: int, spec: WorkflowSpec) -> Workflow:
    wf = _editable(db, workflow_id)
    _ensure_unique_name(db, spec.name, exclude_id=wf.id)
    for key, value in spec.model_dump(mode="json").items():
        setattr(wf, key, value)
    db.commit()
    db.refresh(wf)
    return wf


def clone_workflow(db: Session, workflow_id: int, name: str | None = None) -> Workflow:
    source = get_workflow(db, workflow_id)
    name = (name or "").strip() or _copy_name(db, source.name)
    spec = WorkflowSpec(name=name, description=source.description, input_label=source.input_label,
                        steps=source.steps)
    return create_workflow(db, spec)


def delete_workflow(db: Session, workflow_id: int) -> None:
    db.delete(_editable(db, workflow_id))  # runs cascade
    db.commit()


def _editable(db: Session, workflow_id: int) -> Workflow:
    wf = get_workflow(db, workflow_id)
    if wf.is_builtin:
        raise ConflictError("Built-in workflows are read-only. Clone it to make an editable copy.")
    return wf


def _copy_name(db: Session, name: str) -> str:
    for n in range(1, 100):
        candidate = f"{name} (copy)" if n == 1 else f"{name} (copy {n})"
        if db.scalar(select(Workflow.id).where(func.lower(Workflow.name) == candidate.lower())) is None:
            return candidate[:200]
    raise ConflictError("Too many copies of this workflow; choose a name.")


def spec_of(wf: Workflow) -> WorkflowSpec:
    try:
        return WorkflowSpec(name=wf.name, description=wf.description, input_label=wf.input_label,
                            steps=wf.steps)
    except ValueError as exc:  # stored definition no longer valid (e.g. a step type was removed)
        raise WorkflowError(f"Workflow '{wf.name}' has an invalid definition: {exc}") from exc


# -------------------------------------------------------------------- runs ---
def run_workflow(db: Session, gateway: LLMGateway, workflow_id: int, input_text: str | None = None,
                 document_id: int | None = None) -> WorkflowRun:
    wf = get_workflow(db, workflow_id)
    spec = spec_of(wf)
    if document_id is not None:
        input_text = get_document(db, document_id).text
    if not input_text or not input_text.strip():
        raise WorkflowError("Provide input text or a document to run the workflow on.")

    run = WorkflowRun(workflow_id=wf.id, status="running", input_text=input_text)
    db.add(run)
    db.commit()

    start = time.perf_counter()
    try:
        outcome = engine.execute(spec, input_text, gateway)
    except Exception:  # the engine isolates step errors; this is a last resort so no run stays "running"
        db.rollback()
        outcome = engine.RunOutcome(status="failed", error="The workflow engine failed unexpectedly.")
        logger.exception("Workflow %s run %s crashed", wf.id, run.id)
    run.status = outcome.status
    run.step_results = outcome.step_results
    run.final_output = outcome.final_output
    run.error = outcome.error
    run.finished_at = datetime.now(UTC).replace(tzinfo=None)
    run.duration_ms = round((time.perf_counter() - start) * 1000, 1)
    db.commit()
    db.refresh(run)

    if outcome.status == "completed":
        record_result(db, "workflows", f"Workflow: {wf.name}", input_text,
                      {"workflow_id": wf.id, "run_id": run.id, **(outcome.final_output or {})})
    return run


def list_runs(db: Session, workflow_id: int | None = None, limit: int = 20,
              offset: int = 0) -> tuple[int, list[WorkflowRun]]:
    query = select(WorkflowRun)
    count = select(func.count(WorkflowRun.id))
    if workflow_id is not None:
        get_workflow(db, workflow_id)
        query = query.where(WorkflowRun.workflow_id == workflow_id)
        count = count.where(WorkflowRun.workflow_id == workflow_id)
    rows = db.scalars(query.order_by(WorkflowRun.id.desc()).limit(limit).offset(offset)).all()
    return db.scalar(count) or 0, list(rows)


def get_run(db: Session, run_id: int) -> WorkflowRun:
    run = db.get(WorkflowRun, run_id)
    if run is None:
        raise NotFoundError(f"Workflow run {run_id} not found.")
    return run
