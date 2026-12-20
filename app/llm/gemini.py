import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import TypeVar

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from app.errors import UpstreamLLMError
from app.llm.base import (
    InvalidLLMOutputError,
    LLMUsage,
    RetryableProviderError,
    run_with_retries,
)
from app.llm.rate_limit import LLMRateLimiter, check_rate_limit_429

TModel = TypeVar("TModel", bound=BaseModel)

_GEMINI_LEVEL_MODEL_RE = re.compile(r"gemini-(?:[3-9]|\d{2,})(?:\.\d+)?\b")
_BUDGET_BY_LEVEL: dict[str, int] = {
    "minimal": 128,
    "low": 256,
    "medium": 1024,
    "high": 4096,
    "auto": -1,
    "dynamic": -1,
    "off": 0,
    "none": 0,
}


def build_thinking_config(
    model_name: str,
    thinking_level: str,
) -> genai_types.ThinkingConfig | None:
    """Build a model-appropriate Gemini ThinkingConfig from LLM_THINKING_LEVEL."""
    normalized_level = (thinking_level or "low").strip().lower()
    if normalized_level == "default":
        return None

    normalized_model = model_name.strip().lower().removeprefix("models/")
    if _GEMINI_LEVEL_MODEL_RE.search(normalized_model):
        if normalized_level in {"auto", "dynamic"}:
            return None
        level_map: dict[str, genai_types.ThinkingLevel] = {
            "off": genai_types.ThinkingLevel.MINIMAL,
            "none": genai_types.ThinkingLevel.MINIMAL,
            "minimal": genai_types.ThinkingLevel.MINIMAL,
            "low": genai_types.ThinkingLevel.LOW,
            "medium": genai_types.ThinkingLevel.MEDIUM,
            "high": genai_types.ThinkingLevel.HIGH,
            "xhigh": genai_types.ThinkingLevel.XHIGH,
        }
        chosen = level_map.get(normalized_level, genai_types.ThinkingLevel.LOW)
        return genai_types.ThinkingConfig(thinking_level=chosen)

    if "gemini-2.5" in normalized_model:
        budget = _BUDGET_BY_LEVEL.get(normalized_level, 256)
        if (
            normalized_level == "minimal"
            and "flash" in normalized_model
            and "pro" not in normalized_model
        ):
            budget = 0
        if budget == 0 and "pro" in normalized_model:
            budget = 128
        return genai_types.ThinkingConfig(thinking_budget=budget)

    return None


class GeminiProvider:
    """Gemini LLM adapter backed by the official google-genai SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        thinking_level: str = "low",
        max_retries: int = 2,
        base_delay_s: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_retry: Callable[[], None] | None = None,
        on_wait: Callable[[float], None] | None = None,
        max_requests_per_minute: int = 12,
        rate_limiter: LLMRateLimiter | None = None,
    ) -> None:
        self._api_key = api_key
        self.model_name = model_name.strip()
        self._thinking_level = thinking_level
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._sleep_fn = sleep_fn
        self.on_retry = on_retry
        self.on_wait = on_wait
        self._rate_limiter = rate_limiter or LLMRateLimiter(
            max_requests_per_minute=max_requests_per_minute,
            sleep_fn=sleep_fn,
            on_wait=on_wait,
        )

    def _build_client(self, timeout_s: float) -> genai.Client:
        if not self._api_key.strip():
            raise UpstreamLLMError("LLM_API_KEY is not configured.", code="LLM_NOT_CONFIGURED")
        if not self.model_name:
            raise UpstreamLLMError("LLM_MODEL is not configured.", code="LLM_NOT_CONFIGURED")
        timeout_ms = max(1, int(round(timeout_s * 1000)))
        return genai.Client(
            api_key=self._api_key,
            http_options=genai_types.HttpOptions(
                timeout=timeout_ms,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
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
        timeout_s: float,
    ) -> genai_types.GenerateContentResponse:
        client = self._build_client(timeout_s)

        def _invoke() -> genai_types.GenerateContentResponse:
            self._rate_limiter.acquire()
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(
                client.models.generate_content,
                model=self.model_name,
                contents=contents,
                config=config,
            )
            timed_out = False
            try:
                return future.result(timeout=timeout_s)
            except (
                FutureTimeoutError,
                TimeoutError,
                httpx.TimeoutException,
                httpx2.TimeoutException,
            ) as exc:
                timed_out = True
                future.cancel()
                raise RetryableProviderError(
                    504,
                    f"LLM provider timed out after {timeout_s}s.",
                    is_timeout=True,
                ) from exc
            except genai_errors.APIError as exc:
                status = int(exc.code or 502)
                if status == 429:
                    headers = getattr(exc.response, "headers", None)
                    retry_delay_s = check_rate_limit_429(
                        message=str(exc.message or "Rate limited"),
                        details=getattr(exc, "details", None),
                        headers=headers,
                    )
                    raise RetryableProviderError(
                        429,
                        str(exc.message or "Rate limited"),
                        retry_after_s=retry_delay_s,
                    ) from exc
                if status >= 500:
                    raise RetryableProviderError(
                        status,
                        str(exc.message or "Transient error"),
                        is_timeout=status == 504,
                    ) from exc
                raise UpstreamLLMError(
                    f"LLM provider error ({status}): {exc.message}",
                    code="LLM_FAILURE",
                ) from exc
            finally:
                executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

        return run_with_retries(
            _invoke,
            max_retries=self._max_retries,
            base_delay_s=self._base_delay_s,
            sleep_fn=self._sleep_fn,
            on_retry=self.on_retry,
            on_wait=self.on_wait,
        )

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        timeout_s: float,
    ) -> tuple[TModel, LLMUsage]:
        """Generate structured JSON validated by both Gemini schema mode and Pydantic."""
        thinking_config = build_thinking_config(self.model_name, self._thinking_level)
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_model,
            temperature=0.1,
            thinking_config=thinking_config,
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
        timeout_s: float,
    ) -> tuple[str, LLMUsage]:
        """Generate plain text from Gemini."""
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        )
        response = self._call_gemini(contents=user_prompt, config=config, timeout_s=timeout_s)
        return (response.text or "").strip(), self._extract_usage(response)
