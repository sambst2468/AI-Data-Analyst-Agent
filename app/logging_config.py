import json
import logging
import sys
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any

_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_SAFE_EXTRA_FIELDS = (
    "method",
    "path",
    "status_code",
    "latency_ms",
    "attempts",
    "tokens",
    "error_code",
)


def get_request_id() -> str:
    """Return the current request ID from context."""
    return _request_id_ctx.get()


def set_request_id(request_id: str) -> Token[str]:
    """Set the current request ID in context and return the reset token."""
    return _request_id_ctx.set(request_id)


def reset_request_id(token: Token[str]) -> None:
    """Reset the request ID context variable."""
    _request_id_ctx.reset(token)


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON without sensitive payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id(),
        }
        for field in _SAFE_EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure application structured JSON logging."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    app_logger = logging.getLogger("app")
    app_logger.handlers.clear()
    app_logger.addHandler(handler)
    app_logger.setLevel(level)
    app_logger.propagate = False
