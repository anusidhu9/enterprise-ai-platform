"""Sequential workflow executor.

The engine is independent of HTTP and persistence: it takes a validated
``WorkflowSpec`` and input text, and returns a ``RunOutcome`` with one record per
step. A step that fails stops the run unless it has ``continue_on_error``; every
LLM call is still recorded in ``llm_usage`` by the gateway, so partially
completed runs show up in usage analytics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from jinja2 import TemplateError

from app.core.exceptions import PlatformError
from app.core.logging import get_logger
from app.llm.gateway import LLMGateway
from app.workflows import scope as jinja_scope
from app.workflows.models import StepSpec, WorkflowSpec
from app.workflows.steps import STEP_TYPES, StepContext

logger = get_logger(__name__)

MAX_STEP_INPUT_CHARS = 400_000


@dataclass
class RunOutcome:
    status: str  # completed | failed
    step_results: list[dict[str, Any]] = field(default_factory=list)
    final_output: dict[str, Any] | None = None
    error: str | None = None


class StepFailed(Exception):
    pass


def execute(spec: WorkflowSpec, input_text: str, gateway: LLMGateway) -> RunOutcome:
    outputs: dict[str, dict[str, Any]] = {}
    previous: dict[str, Any] = {"text": input_text}
    outcome = RunOutcome(status="completed")
    last_step: str | None = None

    for index, step in enumerate(spec.steps):
        scope = {"input": input_text, "previous": previous, "steps": outputs}
        record: dict[str, Any] = {"id": step.id, "name": step.name, "type": step.type, "index": index}
        start = time.perf_counter()
        try:
            if step.when and not _condition(step, scope):
                record["status"] = "skipped"
                outcome.step_results.append(record)
                continue
            output, response = _run_step(step, scope, gateway)
        except StepFailed as exc:
            record.update(status="failed", error=str(exc), duration_ms=_ms(start))
            outcome.step_results.append(record)
            logger.warning("Workflow '%s' step '%s' failed: %s", spec.name, step.id, exc)
            if step.continue_on_error:
                continue
            outcome.status = "failed"
            outcome.error = f"Step '{step.name}' ({step.id}) failed: {exc}"
            break

        record.update(status="completed", output=output, duration_ms=_ms(start),
                      input_tokens=response.input_tokens, output_tokens=response.output_tokens)
        outcome.step_results.append(record)
        outputs[step.id] = output
        previous = output
        last_step = step.id

    for step in spec.steps[len(outcome.step_results):]:  # steps never reached after a failure
        outcome.step_results.append({"id": step.id, "name": step.name, "type": step.type,
                                     "index": len(outcome.step_results), "status": "not_run"})
    if outcome.status == "completed":
        if last_step is None:
            outcome.status = "failed"
            outcome.error = "No step produced an output (all steps were skipped or failed)."
        else:
            outcome.final_output = {"step": last_step, **outputs[last_step]}
    return outcome


def _condition(step: StepSpec, scope: dict[str, Any]) -> bool:
    try:
        return bool(jinja_scope.evaluate(step.when or "true", scope))
    except TemplateError as exc:
        raise StepFailed(f"Condition could not be evaluated: {exc}") from exc


def _run_step(step: StepSpec, scope: dict[str, Any], gateway: LLMGateway):
    step_type = STEP_TYPES[step.type]
    try:
        text = jinja_scope.render(step.input, scope)
    except TemplateError as exc:
        raise StepFailed(f"Input template could not be rendered: {exc}") from exc
    if not text:
        raise StepFailed("The step input is empty.")
    if len(text) > MAX_STEP_INPUT_CHARS:
        raise StepFailed(f"The step input exceeds {MAX_STEP_INPUT_CHARS:,} characters.")

    def render(source: str) -> str:
        return jinja_scope.render(source, scope)

    def evaluate(source: str) -> Any:
        return jinja_scope.evaluate(source, scope)

    config = step_type.config.model_validate(step.config)
    try:
        return step_type.run(StepContext(gateway, render, evaluate), text, config)
    except TemplateError as exc:
        raise StepFailed(f"Config template could not be rendered: {exc}") from exc
    except PlatformError as exc:
        raise StepFailed(exc.message) from exc
    except Exception as exc:  # never let one step crash the request with a raw traceback
        logger.exception("Unexpected error in workflow step '%s'", step.id)
        raise StepFailed(f"Unexpected error: {type(exc).__name__}") from exc


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
