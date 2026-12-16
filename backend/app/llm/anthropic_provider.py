"""Claude provider built on the official Anthropic Python SDK.

Implementation notes
--------------------
* Requests are streamed and collected with ``get_final_message()`` so long
  generations never hit HTTP timeouts.
* Structured outputs use ``output_config.format`` with a strict JSON schema,
  which guarantees the response text is schema-valid JSON.
* Reasoning depth is controlled with ``output_config.effort``; Claude Opus 5.5
  uses adaptive thinking automatically.
* With fallbacks enabled, the server-side refusal fallback re-runs a declined
  request on a fallback model inside the same call.
* SDK exceptions are mapped to the platform's ``LLMError`` hierarchy, most
  specific first, so the API returns meaningful messages.
"""

from __future__ import annotations

import json
import time
from typing import Any

import anthropic

from app.core.exceptions import LLMConfigurationError, LLMError
from app.core.logging import get_logger
from app.llm.base import LLMProvider, LLMRequest, LLMResponse

logger = get_logger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        max_tokens: int = 16000,
        effort: str = "medium",
        timeout: float = 120.0,
        enable_fallbacks: bool = True,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.enable_fallbacks = enable_fallbacks
        # With no explicit key the SDK resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN
        # or an `ant auth login` profile from the environment.
        kwargs: dict[str, Any] = {"timeout": timeout, "max_retries": 2}
        if api_key:
            kwargs["api_key"] = api_key
        self._client = client or anthropic.Anthropic(**kwargs)

    def describe(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "effort": self.effort,
                "fallbacks": self.enable_fallbacks}

    def _build_params(self, request: LLMRequest) -> dict[str, Any]:
        output_config: dict[str, Any] = {"effort": request.effort or self.effort}
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens or self.max_tokens,
            "messages": [m.model_dump() for m in request.messages],
            "output_config": output_config,
        }
        if request.system:
            params["system"] = request.system
        return params

    def complete(self, request: LLMRequest) -> LLMResponse:
        params = self._build_params(request)
        start = time.perf_counter()
        try:
            if self.enable_fallbacks:
                stream_ctx = self._client.beta.messages.stream(
                    **params, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                stream_ctx = self._client.messages.stream(**params)
            with stream_ctx as stream:
                message = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise LLMConfigurationError(
                "Anthropic authentication failed. Set ANTHROPIC_API_KEY or run `ant auth login`."
            ) from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMConfigurationError("The Anthropic credential lacks permission for this model.") from exc
        except anthropic.NotFoundError as exc:
            raise LLMConfigurationError(f"Model '{self.model}' was not found. Check LLM_MODEL.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit reached after retries. Please try again shortly.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"The LLM rejected the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API (network error or timeout).") from exc
        except anthropic.AnthropicError as exc:
            # e.g. no credentials could be resolved at all.
            raise LLMConfigurationError(f"Anthropic client error: {exc}") from exc
        latency_ms = (time.perf_counter() - start) * 1000

        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMError("The model declined this request.", details={"category": category})

        text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text")
        data = None
        if request.json_schema is not None:
            if message.stop_reason == "max_tokens":
                raise LLMError("The structured response was truncated (max_tokens reached).")
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError("The model returned invalid JSON.") from exc

        usage = message.usage
        return LLMResponse(
            text=text,
            data=data,
            provider=self.name,
            model=getattr(message, "model", self.model),
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            tokens_estimated=False,
            latency_ms=latency_ms,
            stop_reason=message.stop_reason,
        )
