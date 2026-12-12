import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.logging_config import get_request_id

logger = logging.getLogger("app.errors")


class ErrorDetail(BaseModel):
    """Structured API error payload."""

    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """Top-level API error envelope."""

    error: ErrorDetail


class AppError(Exception):
    """Base domain exception mapped to an HTTP status code."""

    status_code: int = 400
    default_code: str = "BAD_REQUEST"

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code


class BadRequestError(AppError):
    """Raised for invalid uploaded files or data limits."""

    status_code = 400
    default_code = "BAD_REQUEST"


class UnauthorizedError(AppError):
    """Raised when API key authentication fails."""

    status_code = 401
    default_code = "UNAUTHORIZED"


class NotFoundError(AppError):
    """Raised when a resource does not exist or belongs to another session."""

    status_code = 404
    default_code = "NOT_FOUND"


class ConflictError(AppError):
    """Raised when resource state prevents the requested action."""

    status_code = 409
    default_code = "CONFLICT"


class PayloadTooLargeError(AppError):
    """Raised when uploaded file size exceeds limits."""

    status_code = 413
    default_code = "PAYLOAD_TOO_LARGE"


class UnsupportedMediaTypeError(AppError):
    """Raised when file extension or content signature is unsupported."""

    status_code = 415
    default_code = "UNSUPPORTED_MEDIA_TYPE"


class UnprocessableError(AppError):
    """Raised when request parameters are semantically invalid."""

    status_code = 422
    default_code = "UNPROCESSABLE_ENTITY"


class RateLimitError(AppError):
    """Raised when per-session rate limit is exceeded."""

    status_code = 429
    default_code = "RATE_LIMIT_EXCEEDED"


class UpstreamLLMError(AppError):
    """Raised when the LLM provider fails after retries."""

    status_code = 502
    default_code = "LLM_FAILURE"


class GatewayTimeoutError(AppError):
    """Raised when query execution or an upstream provider times out."""

    status_code = 504
    default_code = "TIMEOUT"


def build_error_response(status_code: int, code: str, message: str) -> JSONResponse:
    """Construct a JSONResponse matching the standard ErrorResponse envelope."""
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=get_request_id(),
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


async def _handle_app_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)
    return build_error_response(exc.status_code, exc.code, exc.message)


async def _handle_validation_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    first = exc.errors()[0] if exc.errors() else None
    detail = str(first.get("msg", "Invalid request")) if first else "Invalid request"
    return build_error_response(422, "VALIDATION_ERROR", detail)


async def _handle_http_exception(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    return build_error_response(exc.status_code, f"HTTP_{exc.status_code}", str(exc.detail))


async def _handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
    logger.error("Unhandled internal error", extra={"error_code": "INTERNAL_ERROR"})
    return build_error_response(500, "INTERNAL_ERROR", "An unexpected internal error occurred.")


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI application."""
    app.add_exception_handler(AppError, _handle_app_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(Exception, _handle_unexpected_error)
