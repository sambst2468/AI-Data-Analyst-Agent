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

## Phase 4

1. **Deterministic `/ask` answer text**: `/ask` builds `response.text` strictly in Python (`build_deterministic_answer_text`) from computed rows without calling the LLM:
   - Single cell: `"<Humanized metric> is <formatted value>."`
   - Ranked/grouped table (categorical first column with grouped/ordered query or 2-col group+metric): `"<top label> has the highest <humanized metric> at <value>."`, appending `" (<part> of <total>)"` when count columns exist.
   - Otherwise: `"Returned N rows."`
   - Columns whose names contain `rate`, `pct`, `percent`, or `ratio` with values in `[0, 1]` are scaled by 100 and formatted with one decimal (`30.0%`).
2. **503 "high demand" retry budget**: `run_with_retries` allows up to 3 retries (4 attempts total) with exponential backoff on HTTP 503 errors, and 2 retries (3 attempts total) on 429 and other 5xx errors.
3. **Phase 4 dependencies & analytics**: Added `scipy` and `scikit-learn` to `pyproject.toml` and `requirements.lock`. Univariate anomalies support `iqr`, `modified_zscore` (with `1.253314 * mean_abs_dev` fallback when `MAD == 0`), and `isolation_forest` (`random_state=42`, >= 100 rows). Trends use `scipy.stats.theilslopes`, `scipy.stats.kendalltau`, and the same MAD-zero fallback on residuals.
4. **Grounded insights**: Up to 5 `InsightDraft` templates are generated via structured output, verified for valid placeholders and zero digits outside `{...}`, retried once on validation failure, and rendered deterministically (appending `"small sample"` when `n < 30`) with deterministic fallback sentences if both attempts fail.

## Phase 5

1. **Phase 5 dependencies & bundled fonts**: Added `reportlab` and `kaleido` to runtime dependencies and `pypdf` to `dev` dependencies in `pyproject.toml` and `requirements.lock`. Bundled `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, and `LICENSE` under `app/reports/fonts/` for Unicode rendering (`₹`, accented text) across Windows and Linux.
2. **PDF escaping & graceful chart fallback**: All user and LLM strings are XML-escaped (`xml.sax.saxutils.escape`) and control characters stripped before passing to ReportLab `Paragraph` so tags like `<script>` or `<b>` render literally as plain text. If Chrome/Kaleido cannot render a Plotly chart PNG, PDF generation succeeds with the result table and an explanatory note. Tables display up to 20 rows per question.
3. **Per-session `/ask` rate limit**: Implemented `SlidingWindowRateLimiter` (`20` requests per `60` seconds per `X-Session-ID`) stored on `app.state.rate_limiter` with an injectable clock so tests run deterministically without mutating process-wide state. Applies only to `POST /datasets/{id}/ask`.
4. **Retention cleanup**: `cleanup_expired_datasets` deletes expired datasets, answers, reports, and disk files older than `RETENTION_HOURS` using an injectable UTC clock (`now_fn`), running once during FastAPI lifespan startup and periodically in a managed asyncio background task cancelled cleanly on shutdown.

## Phase 6

1. **API-only Streamlit frontend (`ui/`)**: Implemented the Streamlit frontend (`ui/streamlit_app.py`, `ui/api_client.py`, `ui/components/suggestions.py`, `ui/components/views.py`) communicating strictly over HTTP via `APIClient` with per-browser-session UUID `X-Session-ID` and optional `X-API-Key`. Business logic stays solely in `app/`.
2. **Display-layer formatting & PDF pagination**: Kept raw numeric values unchanged in JSON API responses (`app/formatting.py` handles display rendering for UI tables, PDF tables, deterministic text, and Plotly charts). Added explicit `CondPageBreak` guards before all PDF section headings and labels (`120 pt` general, `140 pt` Analysis Results start, `160 pt` SQL/code block) and replaced box plots with dot plots + custom array-mode log ticks (`tickmode="array"`, `minor.ticks=""`) on univariate anomalies.

## Phase 7

1. **Explicit `TEST_MODE` guard for fake LLM**: `LLM_PROVIDER=fake` is refused by `get_llm_provider` unless `TEST_MODE=true` is explicitly enabled (`docker-compose.test.yml` sets both so CI can execute E01 without cloud credentials, while production defaults keep `test_mode=False`). `build_demo_fake_llm` derives SQL plans strictly from `<dataset>` schema metadata without hardcoding fixture names or answers.
2. **Container runtime layout, lock file, and Chromium**: `Dockerfile` copies `app/` and `ui/` with `PYTHONPATH=/app` and installs only `requirements.runtime.lock` (`uv pip compile pyproject.toml --universal -o requirements.runtime.lock`, excluding `dev` dependencies such as `pytest`, `ruff`, `mypy`, `pip-audit`, and `pypdf`) so no build backend (`setuptools`) is needed at image build time. Debian `chromium` + `fonts-dejavu-core` run under `BROWSER_PATH=/usr/bin/chromium` as non-root `appuser` (`10001`).
3. **Quota-aware evaluation harness (`evals/run_evals.py`)**: Scores `36` golden cases across `hr.csv`, `sales.csv`, and `dirty.csv` by comparing result values (order-insensitive unless ranked, numeric tolerance `0.01`, rate ratio/percent equivalence), persists progress incrementally with `--limit`, `--resume`, and `--only`, and avoids hardcoded benchmark metrics until real evaluation outputs exist in `evals/results/`.
4. **Gemini low thinking configuration (`LLM_THINKING_LEVEL=low`)**: SQL query planning needs minimal multi-step reasoning, whereas unconstrained default thinking on modern Gemini models can approach the 30s timeout. `GeminiProvider.generate_structured` reads `LLM_THINKING_LEVEL` (default `"low"`): Gemini 3+ models use `ThinkingConfig(thinking_level=ThinkingLevel.LOW)`, Gemini 2.5 models use `ThinkingConfig(thinking_budget=256)` (positive budget compatible with both Flash and Pro, since 2.5 Pro rejects budget `0`), and older models omit `thinking_config`.
5. **Eval error isolation & circuit breaker**: `evals/run_evals.py` records HTTP `429`, `5xx`, and timeout failures (`UpstreamLLMError`, `GatewayTimeoutError`, `RetryableProviderError`) as `outcome="error"` rather than `"fail"`, excludes them from the accuracy denominator, retries them on `--resume`, stops the batch after 2 consecutive provider errors to protect daily quota, and logs per-LLM-call elapsed latencies alongside `mean`, `median`, and `p95` latencies.
6. **Golden reference verification (`evals/reference.py`)**: The first real eval batch on `gemini-3.5-flash-lite` exposed that `E15` in `evals/golden.yaml` had an erroneous estimated expected value (`66777.11`), while the model returned the true pandas mean (`65307.23`, `10,841,000 / 166`). Corrected `E15` to `65307.23` and added `evals/reference.py` plus a unit test verifying every numeric/value case in `golden.yaml` directly against pandas computations on `tests/fixtures/`.
7. **Post-`AND`-bug golden coverage (`E37`–`E44`)**: After the first real eval batch hit `Disallowed SQL function 'AND'` on `E14` (because `sqlglot` models `AND`/`OR`/`XOR`/`EXISTS` as subclasses of `exp.Func`), fixed `sql_validator.py` to distinguish SQL operators/clauses from function calls and added `E37`–`E44` to `evals/golden.yaml` (backed by `evals/reference.py`) covering `AND`, `OR`, `NOT`, `BETWEEN`, `IN`, `LIKE`, `HAVING`, and window functions.
8. **E33 correction, prompt `v1.2`, and held-out evals (`E45`–`E62`)**: Full v1.1 eval (`41/44` on `gemini-3.5-flash-lite`) exposed three failures: `E30` (`SELECT count(*) - 1`), `E33` (question `"Which 2 names have the highest amount?"` asked only for names, and the model validly returned `[['Eve'], ['Carol']]`, whereas `golden.yaml` demanded amounts too), and `E35` (guessed `amount` instead of clarifying). Corrected `E33`'s expected value in `evals/golden.yaml` and `evals/reference.py` to names only (`[['Eve'], ['Carol']]`), bumped the active planner prompt to `v1.2` with general rules for `COUNT(*)` vs named-column `COUNT(column)` and clarifying vague column references (while keeping `v1.1` in `app/agent/prompts.py` for comparison), and added 18 held-out cases (`E45`–`E62`, including `tests/fixtures/injection.csv` cell-value injections) to measure generalization.
