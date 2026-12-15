# Architecture Overview

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI]
    UI -->|HTTP| API[FastAPI]
    API --> ING[Ingestion and Cleaning]
    ING --> PROF[Profiler]
    ING --> STORE[(DuckDB file per dataset)]
    API --> ORCH[Agent Orchestrator]
    ORCH --> CTX[Context Builder and Redactor]
    CTX --> LLM[LLM Provider Adapter]
    LLM --> PLAN[AnalysisPlan]
    PLAN --> VAL[SQL / Pandas Validator]
    VAL --> EXE[Sandboxed Executor]
    EXE --> STORE
    EXE --> CHART[Chart Builder]
    EXE --> FACTS[Fact Builder]
    FACTS --> INS[Insight Writer and Verifier]
    API --> STATS[Anomaly and Trend Engine]
    STATS --> FACTS
    API --> PDF[PDF Report Builder]
    API --> META[(SQLite metadata)]
```

## Question Flow (`/api/v1/datasets/{id}/ask`)

1. **Validate & load metadata**: Verify `X-API-Key` (when configured), `X-Session-ID`, and per-session `/ask` rate limits (`20` requests per `60` seconds). Ensure the dataset belongs to the caller session and has a ready DuckDB table (`409 SHEET_NOT_SELECTED` if an Excel sheet has not yet been selected).
2. **Build redacted LLM context**: Load schema metadata, summary statistics, redacted sample values (unless `SEND_SAMPLE_VALUES=false`), and the last 3 conversation turns (`app/agent/context.py` + `app/agent/redactor.py`). All dataset metadata and samples are wrapped inside `<dataset>...</dataset>` tags.
3. **Structured planning**: Request a structured `AnalysisPlan` (`query`, `anomaly`, `trend`, `summary`, `clarify`, or `unanswerable`) from the configured LLM adapter (`GeminiProvider`, `OpenAICompatProvider`, or `FakeLLM` when `TEST_MODE=true`). Retries apply exponential backoff on HTTP `429`, `503` (up to 4 attempts), and other `5xx` responses.
4. **Clarify / Unanswerable short-circuit**: If `intent` is `clarify` or `unanswerable`, return the structured message immediately without generating or executing code.
5. **Validate & repair loop**: For `intent=query`, validate the generated plan columns and validate SQL (`sqlglot` DuckDB AST allowlist) or Pandas (`ast` allowlist, only when `ENABLE_PANDAS_ENGINE=true`). Invalid JSON, schema errors, validation rejections, or execution failures share a single budget of `3` attempts (`PLAN` + up to `2` repairs). If all 3 fail, return HTTP `200` with `status: "failed"`.
6. **Sandboxed execution**:
   - **SQL**: Opens the dataset's DuckDB file with `read_only=True`, `enable_external_access=false`, memory/thread limits, and `lock_configuration=true`. Enforces `QUERY_TIMEOUT_S` (`504 QUERY_TIMEOUT`) and caps returned rows at `1,000` (`truncated=true` when exceeded).
   - **Pandas** (opt-in): Executes in a spawned child process with cleared environment variables, minimal builtins, AST validation, and OS memory/timeout enforcement.
7. **Deterministic text & charts**: Build the response `text` sentence strictly in Python from computed rows (`app/agent/orchestrator.py` + `app/formatting.py`). Build Plotly figure JSON in application code (`app/charts/builder.py`, `app/analytics/anomalies.py`, `app/analytics/trends.py`).
8. **Grounded insights**: Extract typed `FactItem` records (`app/analytics/facts.py`), ask the LLM for `InsightDraft` templates referencing fact IDs without typed digits (`{f1}`), verify placeholders and digits, retry once on violation, and fall back to deterministic sentences (`app/analytics/insights.py`).
9. **Persist answer & trace**: Store the `AnswerResponse` and `AnswerTrace` (`prompt_version`, `provider`, `model`, `attempts`, `total_latency_ms`, token counts; zero raw data rows) in SQLite.

## Storage & Retention Layout

- **SQLite (`data/metadata.db`)**: `datasets`, `answers`, and `reports` tables via SQLAlchemy 2 (`NullPool`).
- **Disk artifacts (`DATA_DIR`)**: Server-side UUID directories storing untouched raw uploads, per-dataset `.duckdb` analytical files, and generated PDF reports.
- **Retention cleanup**: Startup and periodic background sweeps remove datasets, files, answers, and reports older than `RETENTION_HOURS` (default `24`).
