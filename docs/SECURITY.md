# Security Model and Execution Isolation

## Threat Model

Uploaded CSV/XLSX datasets, filenames, and LLM-generated SQL or Pandas code are all treated as untrusted inputs. Prompt-injection payloads embedded inside spreadsheet cells, adversarial SQL statements, and dangerous Python/Pandas AST nodes are explicitly blocked or isolated.

## Upload & File Defenses (`app/ingestion/`)

- Extension allowlist (`.csv`, `.xlsx`) and magic-byte signature validation (`PK\x03\x04` for XLSX); encrypted workbooks and mismatched files are rejected (`400` / `415`).
- File size limit (`MAX_UPLOAD_MB`, `413`), row/column caps (`MAX_ROWS`, `MAX_COLUMNS`, `400`), and uncompressed ZIP bomb checks (`100 MB` limit on XLSX entries before parsing).
- Workbooks are read with `read_only=True, data_only=True` so formulas are never evaluated by the application.
- Server-side UUID paths store uploads inside `DATA_DIR` (`I14` path traversal such as `../../x.csv` cannot escape `DATA_DIR`).

## SQL Execution Isolation

1. **AST Allowlist (`app/execution/sql_validator.py`)**:
   - Parsed strictly with `sqlglot` (`duckdb` dialect).
   - Rejects multi-statement inputs (including semicolons hidden behind comments), non-ASCII identifiers/keywords outside string literals, and any statement other than a single `SELECT` or set operation (`UNION` / `INTERSECT` / `EXCEPT`).
   - Only table `data` and CTE aliases may be referenced; schema/catalog qualifiers and table-valued file/network functions (`read_csv`, `read_parquet`, `duckdb_secrets`, `getenv`, etc.) are rejected.
   - All SQL functions must match an explicit allowlist.
2. **DuckDB Runtime Controls (`app/execution/sql_executor.py`)**:
   - Opened per query with `read_only=True`, `enable_external_access=false`, `memory_limit='512MB'`, `threads=2`, and `lock_configuration=true`.
   - Interrupted via `connection.interrupt()` on query timeout (`QUERY_TIMEOUT_S`).
   - Output is capped at `1,000` rows (`truncated=true` when exceeded).

## Pandas Execution Isolation

1. **AST Allowlist (`app/execution/pandas_validator.py`)**:
   - **AST filtering is defense in depth, not a hard sandbox.** Do not expose this application publicly with `ENABLE_PANDAS_ENGINE=true` without container or VM isolation.
   - `ENABLE_PANDAS_ENGINE` defaults to `false`.
   - Rejects imports, function/class definitions, loops, `try`/`with`/`global`/`lambda`, comprehensions, private or dunder names/attributes (`_*`, `*__*`), non-ASCII identifiers, `eval`, `exec`, `open`, `getattr`, `globals`, `query`, `pipe`, all `read_*` methods, and file-writing `to_*` methods.
   - Restricts string arguments to `apply`, `agg`, `aggregate`, `transform`, and `map` to a safe allowlist of aggregation names.
2. **Process & Resource Isolation (`app/execution/pandas_executor.py`, `app/execution/worker.py`)**:
   - Executes inside a separate spawned Python process (`multiprocessing.get_context("spawn")`) with `os.environ.clear()` and minimal `__builtins__`.
   - Uses a two-stage readiness handshake (`{"ready": True}` after imports, memory limit setup, and DataFrame load) so the `QUERY_TIMEOUT_S` execution timer measures only user code execution and kills the worker via `process.kill()` on timeout (`QUERY_TIMEOUT`).
   - Memory-limit violations (Python `MemoryError` / NumPy array allocation failures or OS worker termination via `EOFError`) return a dedicated `400 MEMORY_LIMIT_EXCEEDED` error.
   - **OS Memory Limits**:
     - **Linux / POSIX**: enforces `RLIMIT_AS` inside the worker via `resource.setrlimit` with a default of `2048 MiB` (`2 GiB`). `RLIMIT_AS` caps total virtual address space (`VmSize`), which includes shared libraries (`pandas`, `numpy`, `duckdb`), OpenBLAS thread arenas, and Python pools—not just resident RSS. A `512 MiB` `RLIMIT_AS` limit is too tight on Linux for legitimate `200,000 x 20` DataFrames once libraries are mapped, whereas `2048 MiB` accommodates max-spec datasets while still blocking multi-GB allocations (`RLIMIT_DATA` alone does not reliably bound all `mmap` regions across glibc/OpenBLAS/DuckDB).
     - **Windows**: Python's `resource` module is unavailable on Windows; instead, the parent attaches the spawned worker to a Win32 Job Object (`CreateJobObjectW` + `SetInformationJobObject` with `JOB_OBJECT_LIMIT_PROCESS_MEMORY` and `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) before signaling execution. Win32 Job Object `ProcessMemoryLimit` caps committed virtual memory (not cgroup RSS) and logs a warning once if Job Object assignment is unavailable in a restricted nested environment.
   - Docker on Linux is the recommended deployment model (`non-root` UID `10001` `appuser`, `no-new-privileges:true`, container resource limits).

## Containerized Chromium Rendering (Kaleido)

- PDF chart export spawns a subprocess (`render_plotly_chart_png`) invoking Kaleido/Choreographer against system Chromium (`BROWSER_PATH=/usr/bin/chromium`) inside the container.
- The container runs as unprivileged `appuser` (`UID 10001`). By default (`enable_sandbox=False`), Choreographer launches Chromium headless with `--no-sandbox`, `--disable-dev-shm-usage`, `--disable-gpu`, and a temporary `--user-data-dir`, because unprivileged containers do not grant `CAP_SYS_ADMIN` or Chromium SUID setuid sandboxing.
- Only JSON chart specs constructed by application code (`app/charts/builder.py`, `app/analytics/anomalies.py`, `app/analytics/trends.py`) are passed to Chromium, never user-authored HTML or arbitrary URLs.

## Privacy Notice & PII Handling

- **Third-Party LLM Notice**: When `/ask` runs with a cloud provider (`LLM_PROVIDER=gemini` or `openai_compat`), schema metadata, column statistics, recent conversation turns, redacted sample values (`SEND_SAMPLE_VALUES=true`), and capped aggregated query results (max 20 rows in repair/phrasing prompts) are sent to the configured third-party LLM endpoint. **Free API tiers may have different data retention or model-training terms; upload only synthetic or non-sensitive data when using free tiers.**
- **PII Redaction (`app/agent/redactor.py`)**: Columns whose names or values match PII patterns (names, emails, phone numbers, addresses, SSNs, IDs) are masked before sample values or result rows are placed in LLM prompts. Setting `SEND_SAMPLE_VALUES=false` omits sample values completely.
- **Test Provider Guard**: `LLM_PROVIDER=fake` is refused at runtime (`502 LLM_NOT_CONFIGURED`) unless `TEST_MODE=true` is explicitly set.

## UI, Output, and Operational Hardening

- **No Unsafe HTML / XML Escaping**: Streamlit renders user and LLM text strictly as plain text. ReportLab PDF paragraphs escape all user/LLM text (`xml.sax.saxutils.escape`) and strip control characters so `<script>` or malformed XML never break builds.
- **CSV Formula Prefixing**: Any CSV export helpers prefix cells starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with `'`.
- **Logging & Auth**: Logs emit structured JSON (`request_id`, latency, attempts, token counts) and never log API keys, file contents, or raw rows. `API_KEY` comparison uses `secrets.compare_digest`; `CORS_ORIGINS` restricts cross-origin access; `/ask` enforces a 20-requests-per-minute per-session rate limit; `RETENTION_HOURS` cleans up stale files and SQLite rows automatically.

## Dependency Audit & Temporary Exception (`CVE-2026-137940`)

- **Advisory**: `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`) in `pillow 13.0.0` (`ImageMath` `DIV_I` / `MOD_I` missing `INT32_MIN` and `-1` overflow guard leading to SIGFPE on crafted mode-`I` TIFFs). As of `2026-12-24`, `pillow 13.0.0` is the current latest release on PyPI and `pip-audit` reports no fixed version (`fix_versions: []`).
- **Why this app is not affected**: `ImageMath` does not appear anywhere in `app/`, `ui/`, `scripts/`, or the installed `reportlab`, `pypdf`, `streamlit`, `plotly`, `kaleido`, `openpyxl`, or `choreographer` packages. In `app/reports/generator.py`, ReportLab `Image` only receives PNG bytes rendered internally from Plotly/Kaleido chart specs. Uploaded CSVs use `csv.reader`, and uploaded XLSX files are opened with `openpyxl.load_workbook(..., read_only=True, data_only=True)`, where `read_worksheets` skips worksheet images before `find_images` runs (note: if an uploaded `.xlsx` contains a `chartsheet` drawing image, `openpyxl` could invoke `PIL.Image.open`, not `PIL.ImageMath`).
- **CI handling & removal condition**: `.github/workflows/ci.yml` passes `--ignore-vuln CVE-2026-137940` to `pip-audit` on `requirements.lock` and `requirements.runtime.lock` as of `2026-12-24`. Remove `--ignore-vuln CVE-2026-137940` when `pillow >= 13.1.0` is on PyPI (or once an upstream release with a fix is published) and regenerate both lock files.
