# Security Model and Execution Isolation

## Threat Model

Uploaded CSV/XLSX datasets and LLM-generated SQL or Pandas code are treated as untrusted inputs.

## SQL Execution Isolation

1. **AST Allowlist (`app/execution/sql_validator.py`)**:
   - Parsed strictly with `sqlglot` (`duckdb` dialect).
   - Rejects multi-statement inputs (including semicolons hidden behind comments), non-ASCII identifiers/keywords outside string literals, and any statement other than a single `SELECT` or set operation (`UNION` / `INTERSECT` / `EXCEPT`).
   - Only table `data` and CTE aliases may be referenced; schema/catalog qualifiers and table-valued file/network functions (`read_csv`, `read_parquet`, `duckdb_secrets`, `getenv`, etc.) are rejected.
   - All SQL functions must match an explicit allowlist.
2. **DuckDB Runtime Controls (`app/execution/sql_executor.py`)**:
   - Opened per query with `read_only=True`, `enable_external_access=false`, `memory_limit='512MB'`, `threads=2`, and `lock_configuration=true`.
   - Interrupted via `connection.interrupt()` on query timeout (`QUERY_TIMEOUT_S`).
   - Output is capped at 1,000 rows (`truncated=true` when exceeded).

## Pandas Execution Isolation

1. **AST Allowlist (`app/execution/pandas_validator.py`)**:
   - **AST filtering is defense in depth, not a hard sandbox.** Do not expose this application publicly with `ENABLE_PANDAS_ENGINE=true` without container or VM isolation.
   - Rejects imports, function/class definitions, loops, `try`/`with`/`global`/`lambda`, comprehensions, private or dunder names/attributes (`_*`, `*__*`), non-ASCII identifiers, `eval`, `exec`, `open`, `getattr`, `globals`, `query`, `pipe`, all `read_*` methods, and file-writing `to_*` methods.
   - Restricts string arguments to `apply`, `agg`, `aggregate`, `transform`, and `map` to a safe allowlist of aggregation names.
2. **Process & Resource Isolation (`app/execution/pandas_executor.py`, `app/execution/worker.py`)**:
   - Executes inside a separate spawned Python process (`multiprocessing.get_context("spawn")`) with `os.environ.clear()` and minimal `__builtins__`.
   - Uses a two-stage readiness handshake (`{"ready": True}` after imports, memory limit setup, and DataFrame load) so the `QUERY_TIMEOUT_S` execution timer measures only user code execution and kills the worker via `process.kill()` on timeout (`QUERY_TIMEOUT`).
   - Memory-limit violations (Python `MemoryError` / NumPy array allocation failures or OS worker termination via `EOFError`) return a dedicated `400 MEMORY_LIMIT_EXCEEDED` error.
   - **OS Memory Limits**:
     - **Linux / POSIX**: enforces `RLIMIT_AS` inside the worker via `resource.setrlimit` with a default of `2048 MiB` (`2 GiB`). `RLIMIT_AS` caps total virtual address space (`VmSize`), which includes shared libraries (`pandas`, `numpy`, `duckdb`), OpenBLAS thread arenas, and Python pools—not just resident RSS. A `512 MiB` `RLIMIT_AS` limit is too tight on Linux for legitimate `200,000 x 20` DataFrames once libraries are mapped, whereas `2048 MiB` accommodates max-spec datasets while still blocking multi-GB allocations (and `RLIMIT_DATA` alone does not reliably bound all `mmap` regions across glibc/OpenBLAS/DuckDB).
     - **Windows**: Python's `resource` module is unavailable on Windows; instead, the parent attaches the spawned worker to a Win32 Job Object (`CreateJobObjectW` + `SetInformationJobObject` with `JOB_OBJECT_LIMIT_PROCESS_MEMORY` and `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) before signaling execution. Note that Win32 Job Object `ProcessMemoryLimit` caps committed virtual memory (not cgroup RSS) and logs a warning once if Job Object assignment is unavailable in a restricted nested environment. Docker on Linux remains the recommended production isolation boundary (`--read-only`, non-root user, memory/CPU cgroup limits).
