import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.errors import (
    BadRequestError,
    ConflictError,
    GatewayTimeoutError,
    NotFoundError,
    PayloadTooLargeError,
    RateLimitError,
    UnauthorizedError,
    UnprocessableError,
    UnsupportedMediaTypeError,
    UpstreamLLMError,
    register_exception_handlers,
)
from app.logging_config import JsonLogFormatter, reset_request_id, set_request_id


class _SampleBody(BaseModel):
    count: int


def test_json_log_formatter_includes_request_id_and_extra_fields() -> None:
    formatter = JsonLogFormatter()
    token = set_request_id("req-123")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test event",
            args=(),
            exc_info=None,
        )
        record.method = "GET"
        record.path = "/api/v1/health"
        record.status_code = 200
        record.latency_ms = 1.5
        record.attempts = 1
        record.tokens = 42
        payload = json.loads(formatter.format(record))
    finally:
        reset_request_id(token)

    assert payload["level"] == "INFO"
    assert payload["message"] == "Test event"
    assert payload["request_id"] == "req-123"
    assert payload["method"] == "GET"
    assert payload["status_code"] == 200
    assert payload["latency_ms"] == 1.5
    assert payload["attempts"] == 1
    assert payload["tokens"] == 42


def test_error_handlers_return_standard_envelope() -> None:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/bad-request")
    async def bad_request() -> None:
        raise BadRequestError("Empty file", code="EMPTY_FILE")

    @app.get("/unauthorized")
    async def unauthorized() -> None:
        raise UnauthorizedError("Missing key")

    @app.get("/not-found")
    async def not_found() -> None:
        raise NotFoundError("Dataset missing")

    @app.get("/conflict")
    async def conflict() -> None:
        raise ConflictError("Select a sheet first", code="SHEET_NOT_SELECTED")

    @app.get("/too-large")
    async def too_large() -> None:
        raise PayloadTooLargeError("File too big")

    @app.get("/unsupported")
    async def unsupported() -> None:
        raise UnsupportedMediaTypeError("Bad type")

    @app.get("/unprocessable")
    async def unprocessable() -> None:
        raise UnprocessableError("Invalid column")

    @app.get("/rate-limit")
    async def rate_limit() -> None:
        raise RateLimitError("Too many requests")

    @app.get("/bad-gateway")
    async def bad_gateway() -> None:
        raise UpstreamLLMError("Provider failed")

    @app.get("/timeout")
    async def timeout() -> None:
        raise GatewayTimeoutError("Query timed out", code="QUERY_TIMEOUT")

    @app.post("/validate")
    async def validate(body: _SampleBody) -> dict[str, int]:
        return {"count": body.count}

    @app.get("/crash")
    async def crash() -> None:
        raise RuntimeError("secret internal failure")

    client = TestClient(app, raise_server_exceptions=False)

    expected_statuses = [
        ("/bad-request", 400, "EMPTY_FILE"),
        ("/unauthorized", 401, "UNAUTHORIZED"),
        ("/not-found", 404, "NOT_FOUND"),
        ("/conflict", 409, "SHEET_NOT_SELECTED"),
        ("/too-large", 413, "PAYLOAD_TOO_LARGE"),
        ("/unsupported", 415, "UNSUPPORTED_MEDIA_TYPE"),
        ("/unprocessable", 422, "UNPROCESSABLE_ENTITY"),
        ("/rate-limit", 429, "RATE_LIMIT_EXCEEDED"),
        ("/bad-gateway", 502, "LLM_FAILURE"),
        ("/timeout", 504, "QUERY_TIMEOUT"),
    ]
    for route, status_code, error_code in expected_statuses:
        response = client.get(route)
        assert response.status_code == status_code
        data = response.json()
        assert data["error"]["code"] == error_code
        assert "request_id" in data["error"]

    validation_response = client.post("/validate", json={"count": "not-an-int"})
    assert validation_response.status_code == 422
    assert validation_response.json()["error"]["code"] == "VALIDATION_ERROR"

    not_found_route = client.get("/does-not-exist")
    assert not_found_route.status_code == 404
    assert not_found_route.json()["error"]["code"] == "HTTP_404"

    crash_response = client.get("/crash")
    assert crash_response.status_code == 500
    assert crash_response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "secret internal failure" not in crash_response.text
    assert "Traceback" not in crash_response.text
