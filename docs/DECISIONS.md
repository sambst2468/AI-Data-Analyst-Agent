# Architecture and Build Decisions

## Phase 0

1. **Cross-platform dependency locking (`uv pip compile`)**: `pyproject.toml` holds only Phase 0 dependencies (`fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `openpyxl` for fixture generation, plus `dev` tooling). `uv` is installed inside `.venv` to generate `requirements.lock` via `uv pip compile pyproject.toml --universal --extra dev -o requirements.lock` so Windows, macOS, and Linux CI/Docker resolve compatible wheels. Additional libraries will be added phase by phase.
2. **Logging module name (`app/logging_config.py`)**: Named `logging_config.py` instead of `logging.py` to avoid shadowing Python's standard library `logging` module while keeping the flat `app/` layout from `PROJECT_SPEC.md`.
3. **Health endpoint routing**: Registered strictly at `/api/v1/health` with no authentication headers required, matching Section 11.
4. **Error normalization**: All errors—including FastAPI request validation errors (`422`), `StarletteHTTPException`, typed `AppError` subclasses, and unexpected `500` errors—are serialized as `{"error": {"code": ..., "message": ..., "request_id": ...}}` with no stack traces.
5. **Sensitive settings representation**: `llm_api_key` and `api_key` on `Settings` use `Field(default="", repr=False)` so secrets never appear in object representations or logs while remaining plain strings for header/client use.
6. **Fixtures (`tests/fixtures/`)**: `dirty.csv` uses raw CSV text so duplicate headers (`name`, ` name `) and blank lines are preserved accurately; `multi_sheet.xlsx` is generated with `openpyxl` containing `Summary` and `Orders` sheets.
