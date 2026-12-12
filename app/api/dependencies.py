import secrets
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy import Engine

from app.config import Settings
from app.errors import UnauthorizedError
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
