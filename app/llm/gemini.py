import time
from collections.abc import Callable
from typing import TypeVar

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from app.errors import GatewayTimeoutError, UpstreamLLMError
from app.llm.base import (
    InvalidLLMOutputError,
    LLMUsage,
    RetryableProviderError,
    run_with_retries,
)

TModel = TypeVar("TModel", bound=BaseModel)


class GeminiProvider:
    """Gemini LLM adapter backed by the official google-genai SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        max_retries: int = 2,
        base_delay_s: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_retry: Callable[[], None] | None = None,
    ) -> None:
        self._api_key = api_key
        self.model_name = model_name.strip()
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._sleep_fn = sleep_fn
        self.on_retry = on_retry

    def _build_client(self, timeout_s: int) -> genai.Client:
        if not self._api_key.strip():
            raise UpstreamLLMError("LLM_API_KEY is not configured.", code="LLM_NOT_CONFIGURED")
        if not self.model_name:
            raise UpstreamLLMError("LLM_MODEL is not configured.", code="LLM_NOT_CONFIGURED")
        return genai.Client(
            api_key=self._api_key,
            http_options=genai_types.HttpOptions(timeout=timeout_s * 1000),
        )

    @staticmethod
    def _extract_usage(response: genai_types.GenerateContentResponse) -> LLMUsage:
        metadata = response.usage_metadata
        if metadata is None:
            return LLMUsage()
        return LLMUsage(
            prompt_tokens=int(metadata.prompt_token_count or 0),
            completion_tokens=int(metadata.candidates_token_count or 0),
            total_tokens=int(metadata.total_token_count or 0),
        )

    def _call_gemini(
        self,
        *,
        contents: str,
        config: genai_types.GenerateContentConfig,
        timeout_s: int,
    ) -> genai_types.GenerateContentResponse:
        client = self._build_client(timeout_s)

        def _invoke() -> genai_types.GenerateContentResponse:
            try:
                return client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except (TimeoutError, httpx.TimeoutException, httpx2.TimeoutException) as exc:
                raise GatewayTimeoutError(
                    f"LLM provider timed out after {timeout_s}s.",
                    code="LLM_TIMEOUT",
                ) from exc
            except genai_errors.APIError as exc:
                status = int(exc.code or 502)
                if status == 429 or status >= 500:
                    raise RetryableProviderError(
                        status, str(exc.message or "Transient error")
                    ) from exc
                raise UpstreamLLMError(
                    f"LLM provider error ({status}): {exc.message}",
                    code="LLM_FAILURE",
                ) from exc

        return run_with_retries(
            _invoke,
            max_retries=self._max_retries,
            base_delay_s=self._base_delay_s,
            sleep_fn=self._sleep_fn,
            on_retry=self.on_retry,
        )

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        timeout_s: int,
    ) -> tuple[TModel, LLMUsage]:
        """Generate structured JSON validated by both Gemini schema mode and Pydantic."""
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_model,
            temperature=0.1,
        )
        response = self._call_gemini(contents=user_prompt, config=config, timeout_s=timeout_s)
        usage = self._extract_usage(response)
        raw_text = response.text or ""
        try:
            parsed = response_model.model_validate_json(raw_text)
        except ValidationError as exc:
            raise InvalidLLMOutputError(f"Invalid structured output from Gemini: {exc}") from exc
        return parsed, usage

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: int,
    ) -> tuple[str, LLMUsage]:
        """Generate plain text from Gemini."""
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        )
        response = self._call_gemini(contents=user_prompt, config=config, timeout_s=timeout_s)
        return (response.text or "").strip(), self._extract_usage(response)
