import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Engine

from app.api.analyze import router as analyze_router
from app.api.ask import router as ask_router
from app.api.datasets import router as datasets_router
from app.api.health import router as health_router
from app.config import Settings, get_settings
from app.errors import register_exception_handlers
from app.execution.pandas_executor import check_windows_job_support
from app.logging_config import configure_logging, reset_request_id, set_request_id
from app.storage.db import create_sqlite_engine, init_db
from app.storage.files import get_metadata_db_path

logger = logging.getLogger("app.http")

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _resolve_request_id(raw_header: str | None) -> str:
    if raw_header and _REQUEST_ID_PATTERN.fullmatch(raw_header):
        return raw_header
    return uuid.uuid4().hex


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings: Settings = application.state.settings
    if settings.enable_pandas_engine:
        check_windows_job_support()
    engine = create_sqlite_engine(get_metadata_db_path(settings.data_dir))
    init_db(engine)
    application.state.db_engine = engine
    try:
        yield
    finally:
        stored_engine: Engine | None = getattr(application.state, "db_engine", None)
        if stored_engine is not None:
            stored_engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging()

    application = FastAPI(
        title="AI Data Analyst Agent",
        version="0.1.0",
        lifespan=_lifespan,
    )
    application.state.settings = resolved_settings

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
        token = set_request_id(request_id)
        started_at = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.info(
                "HTTP request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                },
            )
            reset_request_id(token)

    register_exception_handlers(application)

    api_v1 = APIRouter(prefix="/api/v1")
    api_v1.include_router(health_router)
    api_v1.include_router(datasets_router)
    api_v1.include_router(ask_router)
    api_v1.include_router(analyze_router)
    application.include_router(api_v1)

    return application


app = create_app()
