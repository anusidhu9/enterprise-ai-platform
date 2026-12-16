"""Domain exceptions.

Services raise these; the API layer maps them to HTTP responses in one place
(`app.main`), so route handlers stay free of try/except boilerplate and every
error reaches the client as a consistent JSON body.
"""

from __future__ import annotations


class PlatformError(Exception):
    """Base class for all expected application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(PlatformError):
    status_code = 404
    code = "not_found"


class ValidationFailedError(PlatformError):
    status_code = 422
    code = "validation_failed"


class UnsupportedFileError(PlatformError):
    status_code = 415
    code = "unsupported_file"


class FileTooLargeError(PlatformError):
    status_code = 413
    code = "file_too_large"


class ConflictError(PlatformError):
    status_code = 409
    code = "conflict"


class LLMError(PlatformError):
    """The LLM provider failed (network, auth, rate limit, refusal, bad output)."""

    status_code = 502
    code = "llm_error"


class LLMConfigurationError(LLMError):
    status_code = 503
    code = "llm_not_configured"


class WorkflowError(PlatformError):
    status_code = 422
    code = "workflow_error"
