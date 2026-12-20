import time
from collections.abc import Callable
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.errors import GatewayTimeoutError, UpstreamLLMError

TModel = TypeVar("TModel", bound=BaseModel)


class LLMUsage(BaseModel):
    """Token counts reported by an LLM provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RetryableProviderError(Exception):
    """Transient 429, 5xx, or per-call timeout error eligible for exponential-backoff retry."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        is_timeout: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.is_timeout = is_timeout
        self.retry_after_s = retry_after_s


class InvalidLLMOutputError(ValueError):
    """Raised when an LLM returns unparseable JSON or invalid schema output."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class LLMProvider(Protocol):
    """Provider-agnostic interface for structured planning and text phrasing."""

    provider_name: str
    model_name: str

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        timeout_s: int,
    ) -> tuple[TModel, LLMUsage]:
        """Generate and validate a structured Pydantic output."""

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: int,
    ) -> tuple[str, LLMUsage]:
        """Generate a plain-text response."""


def run_with_retries[TResult](
    operation: Callable[[], TResult],
    *,
    max_retries: int = 2,
    max_503_retries: int = 3,
    base_delay_s: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[], None] | None = None,
    on_wait: Callable[[float], None] | None = None,
) -> TResult:
    """Execute operation with exponential backoff retries (up to 4 total tries on 503)."""
    last_error: RetryableProviderError | None = None
    max_attempts = max(max_retries, max_503_retries) + 1
    for attempt in range(max_attempts):
        try:
            return operation()
        except RetryableProviderError as exc:
            last_error = exc
            allowed_retries = max_503_retries if exc.status_code == 503 else max_retries
            if attempt >= allowed_retries:
                break
            if on_retry is not None:
                on_retry()
            delay_s = (
                exc.retry_after_s
                if exc.retry_after_s is not None
                else (base_delay_s * (2**attempt))
            )
            if delay_s > 0:
                if on_wait is not None:
                    on_wait(delay_s)
                sleep_fn(delay_s)
        except GatewayTimeoutError:
            raise
    assert last_error is not None
    if last_error.is_timeout:
        raise GatewayTimeoutError(last_error.message, code="LLM_TIMEOUT")
    raise UpstreamLLMError(
        f"LLM provider failed after retries (HTTP {last_error.status_code}): {last_error.message}",
        code="LLM_FAILURE",
    )
