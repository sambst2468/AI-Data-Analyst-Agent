import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from app.errors import UpstreamLLMError

_EPSILON_S = 1e-9
_MAX_RETRY_DELAY_S = 90.0

_DAILY_QUOTA_MARKERS = (
    "perday",
    "per day",
    "per_day",
    "requestsperday",
    "requests_per_day",
    "daily limit",
    "daily quota",
    "generaterequestsperday",
)

_RETRY_DELAY_PATTERNS = (
    re.compile(
        r"retry(?:\s+(?:after|in))?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*"
        r"(?:s|sec|secs|second|seconds)\b",
        re.IGNORECASE,
    ),
    re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', re.IGNORECASE),
    re.compile(r"'retryDelay'\s*:\s*'(\d+(?:\.\d+)?)s'", re.IGNORECASE),
)


class LLMRateLimiter:
    """Thread-safe client-side sliding-window limiter for outbound LLM wire requests."""

    def __init__(
        self,
        *,
        max_requests_per_minute: int = 12,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_wait: Callable[[float], None] | None = None,
    ) -> None:
        self._limit = max_requests_per_minute
        self._window_s = window_s
        self.clock = clock
        self.sleep_fn = sleep_fn
        self.on_wait = on_wait
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    @property
    def max_requests_per_minute(self) -> int:
        """Configured per-minute wire request limit (0 disables throttling)."""
        return self._limit

    def recorded_count(self) -> int:
        """Return count of requests currently inside the active sliding window."""
        if self._limit <= 0:
            return 0
        now = self.clock()
        cutoff = now - self._window_s
        with self._lock:
            while self._timestamps and self._timestamps[0] <= cutoff + _EPSILON_S:
                self._timestamps.popleft()
            return len(self._timestamps)

    def acquire(self) -> float:
        """Wait if the per-minute window is full, then record one outbound request."""
        if self._limit <= 0:
            return 0.0

        total_slept = 0.0
        while True:
            with self._lock:
                now = self.clock()
                cutoff = now - self._window_s
                while self._timestamps and self._timestamps[0] <= cutoff + _EPSILON_S:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._limit:
                    self._timestamps.append(now)
                    return total_slept
                oldest = self._timestamps[0]
                wait_s = max(0.0, (oldest + self._window_s) - now)
                if wait_s <= _EPSILON_S:
                    self._timestamps.popleft()
                    self._timestamps.append(now)
                    return total_slept

            if self.on_wait is not None:
                self.on_wait(wait_s)
            self.sleep_fn(wait_s)
            total_slept += wait_s


def _flatten_error_text(message: str, details: Any) -> str:
    parts = [message]
    if details is not None:
        if isinstance(details, str):
            parts.append(details)
        else:
            try:
                parts.append(json.dumps(details, default=str))
            except TypeError:
                parts.append(str(details))
    return " ".join(part for part in parts if part)


def _extract_retry_info_seconds(details: Any) -> float | None:
    if isinstance(details, dict):
        if "retryDelay" in details:
            parsed = _parse_duration_seconds(details["retryDelay"])
            if parsed is not None:
                return parsed
        for val in details.values():
            nested = _extract_retry_info_seconds(val)
            if nested is not None:
                return nested
    elif isinstance(details, list):
        for item in details:
            nested = _extract_retry_info_seconds(item)
            if nested is not None:
                return nested
    return None


def _parse_duration_seconds(raw: Any) -> float | None:
    if isinstance(raw, int | float):
        return float(raw) if float(raw) > 0 else None
    if isinstance(raw, str):
        stripped = raw.strip().lower()
        if stripped.endswith("s"):
            stripped = stripped[:-1].strip()
        try:
            val = float(stripped)
            return val if val > 0 else None
        except ValueError:
            return None
    return None


def _extract_retry_after_header(headers: Any) -> float | None:
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    return _parse_duration_seconds(str(raw))


def parse_rate_limit_retry_delay(
    *,
    message: str,
    details: Any = None,
    headers: Any = None,
) -> tuple[bool, float | None]:
    """Return (is_daily_quota, capped_retry_delay_s) for an HTTP 429 error."""
    combined_text = _flatten_error_text(message, details)
    lowered = combined_text.lower()
    if any(marker in lowered for marker in _DAILY_QUOTA_MARKERS):
        return True, None

    suggested = _extract_retry_info_seconds(details)
    if suggested is None:
        suggested = _extract_retry_after_header(headers)
    if suggested is None:
        for pattern in _RETRY_DELAY_PATTERNS:
            match = pattern.search(combined_text)
            if match:
                val = float(match.group(1))
                if val > 0:
                    suggested = val
                    break

    if suggested is None:
        return False, None
    return False, min(suggested + 1.0, _MAX_RETRY_DELAY_S)


def check_rate_limit_429(
    *,
    message: str,
    details: Any = None,
    headers: Any = None,
) -> float | None:
    """Raise UpstreamLLMError immediately on daily quota 429, or return retry delay."""
    is_daily, retry_delay_s = parse_rate_limit_retry_delay(
        message=message,
        details=details,
        headers=headers,
    )
    if is_daily:
        raise UpstreamLLMError(
            f"LLM daily quota exceeded (HTTP 429): {message}",
            code="LLM_FAILURE",
        )
    return retry_delay_s
