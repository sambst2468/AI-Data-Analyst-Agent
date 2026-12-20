from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "gemini"
    llm_model: str = ""
    llm_api_key: str = Field(default="", repr=False)
    llm_base_url: str = ""
    llm_thinking_level: str = "low"
    llm_max_requests_per_minute: int = Field(default=12, ge=0)
    api_key: str = Field(default="", repr=False)
    backend_url: str = "http://localhost:8000"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    data_dir: Path = Path("./data")
    max_upload_mb: int = Field(default=25, ge=1)
    max_rows: int = Field(default=200000, ge=1)
    max_columns: int = Field(default=200, ge=1)
    query_timeout_s: int = Field(default=10, ge=1)
    llm_timeout_s: int = Field(default=30, ge=1)
    enable_pandas_engine: bool = False
    send_sample_values: bool = True
    retention_hours: int = Field(default=24, ge=1)
    test_mode: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
