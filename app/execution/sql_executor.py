import math
import threading
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from app.errors import BadRequestError, GatewayTimeoutError
from app.execution.models import ExecutionResult
from app.execution.sql_validator import validate_sql

_DEFAULT_MAX_OUTPUT_ROWS = 1000


def _to_json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return _to_json_safe(value.item())
    return value


def open_restricted_duckdb_connection(
    duckdb_path: Path,
    memory_limit: str = "512MB",
    threads: int = 2,
) -> duckdb.DuckDBPyConnection:
    """Open a read-only DuckDB connection with external access disabled and config locked."""
    connection = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        connection.execute("SET enable_external_access = false")
        connection.execute(f"SET memory_limit = '{memory_limit}'")
        connection.execute(f"SET threads = {threads}")
        connection.execute("SET lock_configuration = true")
        return connection
    except Exception:
        connection.close()
        raise


def execute_sql(
    duckdb_path: Path,
    sql: str,
    timeout_s: int | float = 10,
    max_rows: int = _DEFAULT_MAX_OUTPUT_ROWS,
    allowed_columns: set[str] | None = None,
) -> ExecutionResult:
    """Validate and execute a SELECT query against a dataset's DuckDB file."""
    validated_sql = validate_sql(sql, allowed_columns=allowed_columns)
    connection = open_restricted_duckdb_connection(duckdb_path)

    timed_out = threading.Event()

    def _interrupt_query() -> None:
        timed_out.set()
        connection.interrupt()

    timer = threading.Timer(timeout_s, _interrupt_query)
    timer.daemon = True
    timer.start()
    try:
        cursor = connection.execute(validated_sql)
        description = cursor.description or []
        columns = [str(col[0]) for col in description]
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        capped_rows = fetched[:max_rows]
        rows = [[_to_json_safe(cell) for cell in row] for row in capped_rows]
        return ExecutionResult(
            columns=columns,
            rows=rows,
            truncated=truncated,
            row_count=len(rows),
        )
    except duckdb.InterruptException as exc:
        raise GatewayTimeoutError(
            f"Query exceeded {timeout_s}s timeout.",
            code="QUERY_TIMEOUT",
        ) from exc
    except duckdb.Error as exc:
        if timed_out.is_set():
            raise GatewayTimeoutError(
                f"Query exceeded {timeout_s}s timeout.",
                code="QUERY_TIMEOUT",
            ) from exc
        raise BadRequestError(
            f"SQL execution failed: {exc}",
            code="SQL_EXECUTION_ERROR",
        ) from exc
    finally:
        timer.cancel()
        connection.close()
