"""Local models through an Ollama server (free, offline, no API key).

Implementation notes
--------------------
* Uses Ollama's native ``/api/chat`` endpoint without streaming: the server is
  local, so the request timeout is the only limit that matters.
* Structured outputs pass the JSON schema as ``format``; Ollama constrains
  generation to it. The schema is also written into the system prompt, which
  Ollama recommends so small models fill the fields sensibly.
* ``num_ctx`` is set explicitly: Ollama's default context window is small and it
  silently drops the start of longer prompts (e.g. a long document).
* Effort and refusal fallbacks are Claude features and are ignored here.
* Calls are local, so the gateway records no cost for them.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from app.core.exceptions import LLMConfigurationError, LLMError
from app.llm.base import LLMProvider, LLMRequest, LLMResponse

JSON_INSTRUCTION = (
    "Respond only with a JSON object that matches this JSON schema. "
    "Fill every field from the input; do not invent facts.\n{schema}"
)


class OllamaProvider(LLMProvider):
    name = "ollama"
    local = True

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        max_tokens: int = 16000,
        num_ctx: int = 16384,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self._client = client or httpx.Client(base_url=self.base_url,
                                              timeout=httpx.Timeout(timeout, connect=5.0))

    def describe(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "base_url": self.base_url,
                "num_ctx": self.num_ctx}

    # ----------------------------------------------------------- checks ---
    def installed_models(self) -> list[str]:
        """Names of the models pulled into the server. Raises if it is unreachable."""
        try:
            resp = self._client.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMConfigurationError(
                f"Cannot reach Ollama at {self.base_url}. Is it running (`ollama serve`)?"
            ) from exc
        return sorted(m.get("name", "") for m in resp.json().get("models", []))

    def verify(self) -> None:
        models = self.installed_models()
        if not _model_installed(self.model, models):
            raise LLMConfigurationError(
                f"Ollama model '{self.model}' is not installed. Run `ollama pull {self.model}`.",
                details={"installed_models": models},
            )

    # ------------------------------------------------------------ calls ---
    def _build_body(self, request: LLMRequest) -> dict[str, Any]:
        system = request.system
        if request.json_schema is not None:
            instruction = JSON_INSTRUCTION.format(schema=json.dumps(request.json_schema))
            system = f"{system}\n\n{instruction}" if system else instruction
        messages = [{"role": "system", "content": system}] if system else []
        messages += [m.model_dump() for m in request.messages]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": request.max_tokens or self.max_tokens, "num_ctx": self.num_ctx},
        }
        if request.json_schema is not None:
            body["format"] = request.json_schema
        return body

    def complete(self, request: LLMRequest) -> LLMResponse:
        body = self._build_body(request)
        start = time.perf_counter()
        try:
            resp = self._client.post("/api/chat", json=body)
        except httpx.ConnectError as exc:
            raise LLMConfigurationError(
                f"Cannot reach Ollama at {self.base_url}. Is it running (`ollama serve`)?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError("The local model timed out. Try a smaller model or raise "
                           "LLM_TIMEOUT_SECONDS.") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - start) * 1000

        if resp.status_code != 200:
            message = _error_text(resp)
            if resp.status_code == 404:
                raise LLMConfigurationError(
                    f"Ollama model '{self.model}' is not installed. Run `ollama pull {self.model}`."
                )
            raise LLMError(f"Ollama error ({resp.status_code}): {message}")

        payload = resp.json()
        text = (payload.get("message") or {}).get("content", "")
        done_reason = payload.get("done_reason")
        data = None
        if request.json_schema is not None:
            if done_reason == "length":
                raise LLMError("The structured response was truncated (max_tokens reached).")
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError("The model returned invalid JSON.") from exc
            if not isinstance(data, dict):
                raise LLMError("The model returned JSON that is not an object.")

        return LLMResponse(
            text=text,
            data=data,
            provider=self.name,
            model=payload.get("model", self.model),
            input_tokens=int(payload.get("prompt_eval_count") or 0),
            output_tokens=int(payload.get("eval_count") or 0),
            tokens_estimated=False,
            latency_ms=latency_ms,
            stop_reason=done_reason,
        )


def _model_installed(model: str, installed: list[str]) -> bool:
    # "llama3.2" means "llama3.2:latest" to Ollama.
    candidates = {model} if ":" in model else {model, f"{model}:latest"}
    return any(name in candidates for name in installed)


def _error_text(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("error") or resp.text)
    except ValueError:
        return resp.text[:300]
