import threading
import time
from collections import deque
from collections.abc import Callable

from app.errors import RateLimitError


class SlidingWindowRateLimiter:
    """Thread-safe per-session sliding window rate limiter with injectable clock."""

    def __init__(
        self,
        *,
        limit: int = 20,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window_s = window_s
        self.clock = clock
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = {}

    def check_and_record(self, session_id: str) -> None:
        """Record a request timestamp or raise RateLimitError if the window limit is reached."""
        now = self.clock()
        cutoff = now - self._window_s
        with self._lock:
            bucket = self._requests.setdefault(session_id, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._limit:
                raise RateLimitError(
                    (
                        f"Rate limit exceeded: maximum {self._limit} questions "
                        f"per {int(self._window_s)} seconds per session."
                    ),
                    code="RATE_LIMIT_EXCEEDED",
                )
            bucket.append(now)
