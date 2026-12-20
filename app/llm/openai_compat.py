import json
import time
from collections.abc import Callable
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.errors import GatewayTimeoutError, UpstreamLLMError
from app.llm.base import (
    InvalidLLMOutputError,
    LLMUsage,
    RetryableProviderError,
    run_with_retries,
)
from app.llm.rate_limit import LLMRateLimiter, check_rate_limit_429

TModel = TypeVar("TModel", bound=BaseModel)


class OpenAICompatProvider:
    """OpenAI-compatible chat completions adapter over HTTP."""

    provider_name = "openai_compat"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        base_url: str,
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
        self._base_url = base_url.rstrip("/")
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

    def _post_chat(
        self,
        *,
        payload: dict[str, Any],
        timeout_s: int,
    ) -> dict[str, Any]:
        if not self._api_key.strip():
            raise UpstreamLLMError("LLM_API_KEY is not configured.", code="LLM_NOT_CONFIGURED")
        if not self.model_name:
            raise UpstreamLLMError("LLM_MODEL is not configured.", code="LLM_NOT_CONFIGURED")
        if not self._base_url:
            raise UpstreamLLMError("LLM_BASE_URL is not configured.", code="LLM_NOT_CONFIGURED")

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        def _invoke() -> dict[str, Any]:
            self._rate_limiter.acquire()
            try:
                response = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
            except httpx.TimeoutException as exc:
                raise GatewayTimeoutError(
                    f"LLM provider timed out after {timeout_s}s.",
                    code="LLM_TIMEOUT",
                ) from exc
            except httpx.HTTPError as exc:
                raise RetryableProviderError(502, str(exc)) from exc

            if response.status_code == 429:
                retry_delay_s = check_rate_limit_429(
                    message=response.text[:500],
                    details=response.text[:500],
                    headers=getattr(response, "headers", None),
                )
                raise RetryableProviderError(
                    429,
                    response.text[:200],
                    retry_after_s=retry_delay_s,
                )
            if response.status_code >= 500:
                raise RetryableProviderError(response.status_code, response.text[:200])
            if response.status_code >= 400:
                raise UpstreamLLMError(
                    f"LLM provider error ({response.status_code}).",
                    code="LLM_FAILURE",
                )
            data: dict[str, Any] = response.json()
            return data

        return run_with_retries(
            _invoke,
            max_retries=self._max_retries,
            base_delay_s=self._base_delay_s,
            sleep_fn=self._sleep_fn,
            on_retry=self.on_retry,
            on_wait=self.on_wait,
        )

    @staticmethod
    def _extract_content_and_usage(data: dict[str, Any]) -> tuple[str, LLMUsage]:
        choices = data.get("choices") or []
        if not choices:
            raise InvalidLLMOutputError("LLM response contained no choices.")
        message = choices[0].get("message") or {}
        content = str(message.get("content") or "")
        raw_usage = data.get("usage") or {}
        usage = LLMUsage(
            prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
            completion_tokens=int(raw_usage.get("completion_tokens") or 0),
            total_tokens=int(raw_usage.get("total_tokens") or 0),
        )
        return content, usage

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        timeout_s: int,
    ) -> tuple[TModel, LLMUsage]:
        """Generate structured JSON validated against response_model."""
        schema = json.dumps(response_model.model_json_schema())
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": f"{system_prompt}\nReturn JSON matching schema: {schema}",
                },
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_chat(payload=payload, timeout_s=timeout_s)
        content, usage = self._extract_content_and_usage(data)
        try:
            parsed = response_model.model_validate_json(content)
        except ValidationError as exc:
            raise InvalidLLMOutputError(f"Invalid structured output: {exc}") from exc
        return parsed, usage

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: int,
    ) -> tuple[str, LLMUsage]:
        """Generate plain text from an OpenAI-compatible provider."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_chat(payload=payload, timeout_s=timeout_s)
        content, usage = self._extract_content_and_usage(data)
        return content.strip(), usage
