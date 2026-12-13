from pathlib import Path

from app.config import Settings, get_settings


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "gemini"
    assert settings.backend_url == "http://localhost:8000"
    assert settings.cors_origins == ["http://localhost:8501"]
    assert settings.data_dir == Path("./data")
    assert settings.max_upload_mb == 25
    assert settings.max_rows == 200000
    assert settings.max_columns == 200
    assert settings.query_timeout_s == 10
    assert settings.llm_timeout_s == 30
    assert settings.enable_pandas_engine is False
    assert settings.send_sample_values is True
    assert settings.retention_hours == 24


def test_settings_repr_hides_secrets() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key="super-secret-llm-key",
        api_key="super-secret-api-key",
    )
    rendered = repr(settings)
    assert "super-secret-llm-key" not in rendered
    assert "super-secret-api-key" not in rendered


def test_get_settings_returns_cached_instance() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
    get_settings.cache_clear()
