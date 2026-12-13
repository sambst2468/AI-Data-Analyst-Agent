from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.errors import GatewayTimeoutError
from app.llm.base import (
    InvalidLLMOutputError,
    LLMUsage,
    RetryableProviderError,
    run_with_retries,
)

TModel = TypeVar("TModel", bound=BaseModel)

FakeResponseItem = BaseModel | str | Exception | Callable[[str, str], BaseModel | str]


@dataclass(frozen=True)
class CapturedLLMCall:
    """Recorded prompt and metadata sent to FakeLLM."""

    kind: str
    system_prompt: str
    user_prompt: str
    response_model_name: str | None = None


class FakeLLM:
    """Deterministic fake LLM provider for unit and integration tests."""

    provider_name = "fake"

    def __init__(
        self,
        structured_responses: Sequence[FakeResponseItem] = (),
        text_responses: Sequence[str | Exception | Callable[[str, str], str]] = (),
        model_name: str = "fake-model",
        max_retries: int = 2,
    ) -> None:
        self.model_name = model_name
        self._structured_queue = list(structured_responses)
        self._text_queue = list(text_responses)
        self._max_retries = max_retries
        self.calls: list[CapturedLLMCall] = []

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        timeout_s: int,
    ) -> tuple[TModel, LLMUsage]:
        """Return scripted structured response while recording prompt text."""
        self.calls.append(
            CapturedLLMCall(
                kind="structured",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model_name=response_model.__name__,
            )
        )

        def _invoke() -> tuple[TModel, LLMUsage]:
            if not self._structured_queue:
                raise InvalidLLMOutputError("FakeLLM structured queue exhausted.")
            item = self._structured_queue.pop(0)
            if isinstance(item, TimeoutError):
                raise GatewayTimeoutError(
                    f"LLM provider timed out after {timeout_s}s.",
                    code="LLM_TIMEOUT",
                ) from item
            if isinstance(item, RetryableProviderError):
                raise item
            if isinstance(item, Exception):
                raise item
            raw: Any = item(system_prompt, user_prompt) if callable(item) else item
            usage = LLMUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140)
            if isinstance(raw, response_model):
                return raw, usage
            if isinstance(raw, BaseModel):
                try:
                    return response_model.model_validate(raw.model_dump()), usage
                except ValidationError as exc:
                    raise InvalidLLMOutputError(f"Schema mismatch: {exc}") from exc
            if isinstance(raw, str):
                try:
                    return response_model.model_validate_json(raw), usage
                except ValidationError as exc:
                    raise InvalidLLMOutputError(f"Invalid JSON output: {exc}") from exc
            raise InvalidLLMOutputError("Unsupported FakeLLM response type.")

        return run_with_retries(_invoke, max_retries=self._max_retries, base_delay_s=0.0)

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: int,
    ) -> tuple[str, LLMUsage]:
        """Return scripted text response while recording prompt text."""
        self.calls.append(
            CapturedLLMCall(
                kind="text",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        )

        def _invoke() -> tuple[str, LLMUsage]:
            if not self._text_queue:
                return "", LLMUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70)
            item = self._text_queue.pop(0)
            if isinstance(item, TimeoutError):
                raise GatewayTimeoutError(
                    f"LLM provider timed out after {timeout_s}s.",
                    code="LLM_TIMEOUT",
                ) from item
            if isinstance(item, RetryableProviderError):
                raise item
            if isinstance(item, Exception):
                raise item
            text = item(system_prompt, user_prompt) if callable(item) else item
            return text, LLMUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70)

        return run_with_retries(_invoke, max_retries=self._max_retries, base_delay_s=0.0)
