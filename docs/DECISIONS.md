# Architecture and Build Decisions

## Phase 0

1. **Cross-platform dependency locking (`uv pip compile`)**: `pyproject.toml` holds only Phase 0 dependencies (`fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `openpyxl` for fixture generation, plus `dev` tooling). `uv` is installed inside `.venv` to generate `requirements.lock` via `uv pip compile pyproject.toml --universal --extra dev -o requirements.lock` so Windows, macOS, and Linux CI/Docker resolve compatible wheels. Additional libraries will be added phase by phase.
2. **Logging module name (`app/logging_config.py`)**: Named `logging_config.py` instead of `logging.py` to avoid shadowing Python's standard library `logging` module while keeping the flat `app/` layout from `PROJECT_SPEC.md`.
3. **Health endpoint routing**: Registered strictly at `/api/v1/health` with no authentication headers required, matching Section 11.
4. **Error normalization**: All errors—including FastAPI request validation errors (`422`), `StarletteHTTPException`, typed `AppError` subclasses, and unexpected `500` errors—are serialized as `{"error": {"code": ..., "message": ..., "request_id": ...}}` with no stack traces.
5. **Sensitive settings representation**: `llm_api_key` and `api_key` on `Settings` use `Field(default="", repr=False)` so secrets never appear in object representations or logs while remaining plain strings for header/client use.
6. **Fixtures (`tests/fixtures/`)**: `dirty.csv` uses raw CSV text so duplicate headers (`name`, ` name `) and blank lines are preserved accurately; `multi_sheet.xlsx` is generated with `openpyxl` containing `Summary` and `Orders` sheets.

## Phase 1

1. **Phase 1 dependencies**: Added `python-multipart`, `pandas`, `numpy`, `duckdb`, `charset-normalizer`, and `sqlalchemy` (plus `pandas-stubs` and `types-openpyxl` in `dev`), recompiled into `requirements.lock`.
2. **Percent string normalization**: Percent strings such as `"12.5%"` are parsed as percentage-point floats (`12.5`) and logged, matching Section 10's representation of percentages (e.g. `30.0` with `"format": "percent"`).
3. **Boolean vs text preservation**: Only native Python `bool` values are typed as `boolean` during cleaning; text values like `"Yes"`/`"No"` (such as `attrition` in `hr.csv`) remain `text` so values are not altered silently.
4. **SQLite `NullPool` and lazy engine init**: SQLite uses `NullPool` so file handles close immediately after each transaction (avoiding locked temporary files on Windows tests). The engine initializes in FastAPI `lifespan` and lazily via `get_db_engine` if `TestClient` is called without a lifespan context.
5. **Missing `X-Session-ID` status code**: Dataset endpoints return `401` (`MISSING_SESSION`) when `X-Session-ID` is missing or blank, and `404` (`DATASET_NOT_FOUND`) when accessing a dataset owned by another session.

## Phase 2

1. **Phase 2 dependency**: Added `sqlglot` to `pyproject.toml` and recompiled `requirements.lock`.
2. **SQL ASCII & literal separation**: SQL keywords, identifiers, table names, and function names must be ASCII (blocking Unicode lookalikes), while single-quoted string literals may contain Unicode (such as `'München'`).
3. **Pandas worker isolation on Windows**: Uses `multiprocessing.get_context("spawn")` with `os.environ.clear()` and minimal `__builtins__`, synchronized via a start event so the parent process attaches a Win32 Job Object (`JOB_OBJECT_LIMIT_PROCESS_MEMORY` + `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) before user Pandas code runs. On POSIX, `resource.setrlimit(RLIMIT_AS)` is applied inside the worker.

## Phase 3

1. **Phase 3 dependencies**: Added `google-genai`, `plotly`, and runtime `httpx` to `pyproject.toml`, and regenerated `requirements.lock` with `uv pip compile`.
2. **Non-ASCII column headers (`café_sales`)**: `_to_snake_case` applies `unicodedata.normalize("NFKD", ...)` ASCII folding before regex replacement so `"café_sales"` cleans cleanly to `"cafe_sales"` instead of `"caf_sales"`, matching the SQL validator's ASCII identifier constraint.
3. **Pandas engine default**: Set `ENABLE_PANDAS_ENGINE=false` by default in `.env.example` and `Settings`.
4. **LLM model configuration**: `GeminiProvider` and `OpenAICompatProvider` read `model_name` strictly from `LLM_MODEL` without hardcoding fallback model IDs.
5. **Chart output format**: `build_chart` returns Plotly figure JSON (`json.loads(figure.to_json())`) or `None` for single-value metric cards and non-chartable table results.
6. **Pandas worker memory limit & timeout handshake**: Raised `_DEFAULT_MEMORY_LIMIT_MB` from `512` to `2048` (2 GiB) because Linux `RLIMIT_AS` bounds virtual address space (`VmSize` including `pandas`/`numpy`/OpenBLAS/`duckdb` mappings), where 512 MiB rejected legitimate large DataFrames (`200,000 x 20`) while `RLIMIT_DATA` does not reliably bound all `mmap` allocations; `2048 MiB` allows max-spec inputs while catching memory bombs with dedicated error code `MEMORY_LIMIT_EXCEEDED`. Added a worker `{"ready": True}` handshake so `QUERY_TIMEOUT_S` starts only after spawn, imports, and DataFrame loading finish.
