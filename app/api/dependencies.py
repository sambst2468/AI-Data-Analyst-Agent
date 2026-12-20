import secrets
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy import Engine

from app.api.rate_limit import SlidingWindowRateLimiter
from app.config import Settings
from app.errors import UnauthorizedError, UpstreamLLMError
from app.llm.base import LLMProvider
from app.llm.fake import build_demo_fake_llm
from app.llm.gemini import GeminiProvider
from app.llm.openai_compat import OpenAICompatProvider
from app.llm.rate_limit import LLMRateLimiter
from app.storage.db import create_sqlite_engine, init_db
from app.storage.files import get_metadata_db_path
from app.storage.repository import DatasetRepository


def get_app_settings(request: Request) -> Settings:
    """Return application settings attached to app state."""
    settings: Settings = request.app.state.settings
    return settings


def get_db_engine(request: Request) -> Engine:
    """Return or lazily initialize the SQLite metadata engine on app state."""
    engine: Engine | None = getattr(request.app.state, "db_engine", None)
    if engine is None:
        settings = get_app_settings(request)
        engine = create_sqlite_engine(get_metadata_db_path(settings.data_dir))
        init_db(engine)
        request.app.state.db_engine = engine
    return engine


def get_dataset_repository(
    engine: Annotated[Engine, Depends(get_db_engine)],
) -> DatasetRepository:
    """Provide a DatasetRepository bound to the current metadata engine."""
    return DatasetRepository(engine)


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    """Return or lazily initialize the per-app sliding window rate limiter."""
    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowRateLimiter()
        request.app.state.rate_limiter = limiter
    return limiter


def get_llm_rate_limiter(
    request: Request,
    settings: Settings,
) -> LLMRateLimiter:
    """Return or lazily initialize the shared outbound LLM client-side rate limiter."""
    limiter: LLMRateLimiter | None = getattr(request.app.state, "llm_rate_limiter", None)
    if limiter is None:
        limiter = LLMRateLimiter(max_requests_per_minute=settings.llm_max_requests_per_minute)
        request.app.state.llm_rate_limiter = limiter
    return limiter


def require_session_and_api_key(
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    x_session_id: Annotated[str | None, Header(alias="X-Session-ID")] = None,
) -> str:
    """Enforce optional X-API-Key and required X-Session-ID headers."""
    if settings.api_key and (
        x_api_key is None or not secrets.compare_digest(x_api_key, settings.api_key)
    ):
        raise UnauthorizedError("Invalid or missing API key.", code="INVALID_API_KEY")

    if x_session_id is None or not x_session_id.strip() or len(x_session_id.strip()) > 128:
        raise UnauthorizedError("Missing or invalid X-Session-ID header.", code="MISSING_SESSION")

    return x_session_id.strip()


def enforce_ask_rate_limit(
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    limiter: Annotated[SlidingWindowRateLimiter, Depends(get_rate_limiter)],
) -> str:
    """Enforce per-session rate limits for /ask requests."""
    limiter.check_and_record(session_id)
    return session_id


def get_llm_provider(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> LLMProvider:
    """Return configured or overridden LLM provider instance."""
    injected: LLMProvider | None = getattr(request.app.state, "llm_provider", None)
    if injected is not None:
        return injected

    provider_name = settings.llm_provider.strip().lower()
    if provider_name == "fake":
        if not settings.test_mode:
            raise UpstreamLLMError(
                "Fake LLM provider is disabled unless TEST_MODE=true is set explicitly.",
                code="LLM_NOT_CONFIGURED",
            )
        return build_demo_fake_llm()
    if provider_name == "gemini":
        llm_limiter = get_llm_rate_limiter(request, settings)
        return GeminiProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            thinking_level=settings.llm_thinking_level,
            max_requests_per_minute=settings.llm_max_requests_per_minute,
            rate_limiter=llm_limiter,
        )
    if provider_name in {"openai_compat", "openai"}:
        llm_limiter = get_llm_rate_limiter(request, settings)
        return OpenAICompatProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            base_url=settings.llm_base_url,
            max_requests_per_minute=settings.llm_max_requests_per_minute,
            rate_limiter=llm_limiter,
        )
    raise UpstreamLLMError(
        f"Unsupported LLM provider '{settings.llm_provider}'.",
        code="LLM_NOT_CONFIGURED",
    )
