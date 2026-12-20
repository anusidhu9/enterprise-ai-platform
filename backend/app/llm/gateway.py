"""LLM gateway: the single entry point services use to call a model.

Responsibilities
----------------
* Resolve the active provider.
* Render prompt templates from the prompt library.
* Validate structured outputs against Pydantic models.
* Record every call (success *and* failure) in ``llm_usage`` with latency,
  token counts and estimated cost; this is what powers usage analytics.
"""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import LLMError
from app.core.logging import get_logger
from app.db.models import LLMUsage
from app.llm.base import LLMMessage, LLMProvider, LLMRequest, LLMResponse
from app.llm.factory import build_provider
from app.llm.schema_utils import strict_schema
from app.prompts.models import RenderedPrompt

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMGateway:
    def __init__(self, db: Session, provider: LLMProvider | None = None) -> None:
        self.db = db
        self._provider = provider

    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            self._provider = build_provider()
        return self._provider

    # ----------------------------------------------------------- core ---
    def complete(
        self,
        request: LLMRequest,
        *,
        feature: str,
        operation: str,
        prompt_key: str | None = None,
    ) -> LLMResponse:
        provider = self.provider
        try:
            response = provider.complete(request)
        except LLMError as exc:
            self._record(provider, feature, operation, prompt_key, request, None, error=exc.message)
            raise
        except Exception as exc:  # unexpected provider bug: never leak a raw traceback
            logger.exception("Provider %s failed", provider.name)
            self._record(provider, feature, operation, prompt_key, request, None, error=str(exc))
            raise LLMError(f"LLM provider error: {exc}") from exc
        self._record(provider, feature, operation, prompt_key, request, response)
        return response

    def structured(
        self,
        request: LLMRequest,
        output_model: type[T],
        *,
        feature: str,
        operation: str,
        prompt_key: str | None = None,
    ) -> tuple[T, LLMResponse]:
        """Call the model with a JSON schema and return a validated Pydantic object."""
        request = request.model_copy(update={
            "json_schema": request.json_schema or strict_schema(output_model),
            "schema_name": request.schema_name or _schema_name(output_model),
        })
        response = self.complete(request, feature=feature, operation=operation, prompt_key=prompt_key)
        try:
            parsed = output_model.model_validate(response.data or {})
        except ValidationError as exc:
            self._mark_last_failed(f"Schema validation failed: {exc.error_count()} error(s)")
            raise LLMError("The model output did not match the expected structure.",
                           details={"errors": exc.errors(include_url=False)[:5]}) from exc
        return parsed, response

    # ------------------------------------------------------ templates ---
    def run_template(
        self,
        key: str,
        params: dict[str, Any],
        *,
        feature: str,
        operation: str,
        hints: dict[str, Any] | None = None,
        history: list[LLMMessage] | None = None,
        output_model: type[BaseModel] | None = None,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        system_suffix: str = "",
    ):
        """Render prompt template ``key`` and execute it.

        Returns ``LLMResponse`` for text templates or ``(model, LLMResponse)``
        when ``output_model`` is given.
        """
        from app.prompts.registry import get_template, render_template

        template = get_template(self.db, key)
        rendered = render_template(template, params)
        return self.run_rendered(
            rendered, template.task, feature=feature, operation=operation, hints=hints,
            history=history, output_model=output_model, json_schema=json_schema,
            schema_name=schema_name, system_suffix=system_suffix,
        )

    def run_rendered(
        self,
        rendered: RenderedPrompt,
        task: str,
        *,
        feature: str,
        operation: str,
        prompt_key: str | None = None,
        hints: dict[str, Any] | None = None,
        history: list[LLMMessage] | None = None,
        output_model: type[BaseModel] | None = None,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        system_suffix: str = "",
    ):
        """Execute an already-rendered prompt (a saved template or an unsaved draft)."""
        key = prompt_key if prompt_key is not None else rendered.key
        system = rendered.system + (f"\n\n{system_suffix}" if system_suffix else "")
        request = LLMRequest(
            system=system,
            messages=[*(history or []), LLMMessage(role="user", content=rendered.user)],
            task=task,  # type: ignore[arg-type]
            hints={**rendered.params, **(hints or {})},
            json_schema=json_schema,
            schema_name=schema_name,
        )
        if output_model is not None:
            return self.structured(request, output_model, feature=feature, operation=operation, prompt_key=key)
        return self.complete(request, feature=feature, operation=operation, prompt_key=key)

    # -------------------------------------------------------- tracking ---
    def _record(self, provider: LLMProvider, feature: str, operation: str, prompt_key: str | None,
                request: LLMRequest, response: LLMResponse | None, error: str | None = None) -> None:
        settings = get_settings()
        in_tok = response.input_tokens if response else 0
        out_tok = response.output_tokens if response else 0
        cost = 0.0
        if response and provider.name != "mock":
            cost = (in_tok * settings.llm_input_cost_per_mtok
                    + out_tok * settings.llm_output_cost_per_mtok) / 1_000_000
        row = LLMUsage(
            provider=provider.name,
            model=response.model if response else provider.model,
            feature=feature,
            operation=operation,
            prompt_key=prompt_key,
            input_tokens=in_tok,
            output_tokens=out_tok,
            tokens_estimated=response.tokens_estimated if response else False,
            latency_ms=round(response.latency_ms, 2) if response else 0.0,
            cost_usd=round(cost, 6),
            success=error is None,
            error=error,
        )
        try:
            self.db.add(row)
            self.db.commit()
            self._last_usage_id = row.id
        except Exception:  # analytics must never break the user-facing call
            self.db.rollback()
            logger.exception("Failed to record LLM usage")
        logger.info("LLM %s/%s %s.%s tokens=%s/%s latency=%.0fms ok=%s",
                    provider.name, row.model, feature, operation, in_tok, out_tok,
                    row.latency_ms, error is None)

    def _mark_last_failed(self, error: str) -> None:
        usage_id = getattr(self, "_last_usage_id", None)
        if usage_id is None:
            return
        row = self.db.get(LLMUsage, usage_id)
        if row is not None:
            row.success = False
            row.error = error
            self.db.commit()


def _schema_name(model: type[BaseModel]) -> str:
    import re

    return re.sub(r"(?<!^)(?=[A-Z])", "_", model.__name__).lower()


def get_gateway(db: Session) -> LLMGateway:
    return LLMGateway(db)
