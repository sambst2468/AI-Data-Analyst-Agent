import contextlib
import math
import multiprocessing as mp
import os
import pickle
import sys
from datetime import date, datetime
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event
from typing import Any

import duckdb
import numpy as np
import pandas as pd

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


def _is_child_process() -> bool:
    return mp.current_process().name != "MainProcess"


def _apply_posix_memory_limit(memory_limit_mb: int) -> None:
    if sys.platform == "win32":
        return
    try:
        import resource

        limit_bytes = memory_limit_mb * 1024 * 1024
        _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        target_soft = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (target_soft, hard))
    except (ImportError, AttributeError, ValueError, OSError):
        pass


def _to_json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _to_json_safe(value.item())
    if pd.isna(value):
        return None
    return value


def _normalize_result(result: Any, max_rows: int) -> tuple[list[str], list[list[Any]], bool]:
    if isinstance(result, pd.Series):
        series_name = str(result.name) if result.name is not None else "value"
        if isinstance(result.index, pd.RangeIndex) and result.index.name is None:
            frame = result.to_frame(name=series_name)
        else:
            frame = result.to_frame(name=series_name).reset_index()
        return _dataframe_to_payload(frame, max_rows)

    if isinstance(result, pd.DataFrame):
        has_named_or_key_index = (
            isinstance(result.index, pd.MultiIndex)
            or result.index.name is not None
            or not pd.api.types.is_integer_dtype(result.index.dtype)
        )
        frame = result.reset_index() if has_named_or_key_index else result
        return _dataframe_to_payload(frame, max_rows)

    if isinstance(result, np.ndarray):
        return _normalize_result(result.tolist(), max_rows)

    if isinstance(result, dict):
        columns = [str(k) for k in result]
        row = [_to_json_safe(v) for v in result.values()]
        return columns, [row], False

    if isinstance(result, (list, tuple)):
        truncated = len(result) > max_rows
        capped = list(result[:max_rows])
        rows = [[_to_json_safe(item)] for item in capped]
        return ["value"], rows, truncated

    return ["result"], [[_to_json_safe(result)]], False


def _dataframe_to_payload(
    frame: pd.DataFrame,
    max_rows: int,
) -> tuple[list[str], list[list[Any]], bool]:
    truncated = len(frame) > max_rows
    capped = frame.iloc[:max_rows]
    columns = [str(col) for col in capped.columns]
    rows = [
        [_to_json_safe(cell) for cell in row] for row in capped.itertuples(index=False, name=None)
    ]
    return columns, rows, truncated


def run_pandas_worker(
    code: str,
    df_bytes: bytes | None,
    duckdb_path_str: str | None,
    max_rows: int,
    memory_limit_mb: int,
    start_event: Event,
    conn: Connection,
) -> None:
    """Execute validated Pandas code in an isolated spawned worker process."""
    if not _is_child_process():
        raise RuntimeError("run_pandas_worker must execute inside a spawned child process.")

    try:
        os.environ.clear()
        start_event.wait(timeout=5.0)
        _apply_posix_memory_limit(memory_limit_mb)

        if duckdb_path_str is not None:
            db_conn = duckdb.connect(duckdb_path_str, read_only=True)
            try:
                dataframe = db_conn.execute("SELECT * FROM data").df()
            finally:
                db_conn.close()
        elif df_bytes is not None:
            dataframe = pickle.loads(df_bytes)
        else:
            raise ValueError("No input DataFrame provided.")

        compiled = compile(code, "<pandas_sandbox>", "exec")
        conn.send({"ready": True})

        exec_globals: dict[str, Any] = {
            "__builtins__": _SAFE_BUILTINS,
            "pd": pd,
            "np": np,
        }
        exec_locals: dict[str, Any] = {"df": dataframe.copy()}
        exec(compiled, exec_globals, exec_locals)

        result = exec_locals.get("result")
        columns, rows, truncated = _normalize_result(result, max_rows)
        conn.send(
            {
                "ok": True,
                "columns": columns,
                "rows": rows,
                "truncated": truncated,
            }
        )
    except MemoryError as exc:
        with contextlib.suppress(OSError):
            conn.send(
                {
                    "ok": False,
                    "error_code": "MEMORY_LIMIT_EXCEEDED",
                    "error": (
                        f"Pandas execution exceeded memory limit ({memory_limit_mb} MB): {exc}"
                    ),
                }
            )
    except Exception as exc:
        with contextlib.suppress(OSError):
            conn.send(
                {
                    "ok": False,
                    "error_code": "PANDAS_EXECUTION_ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    finally:
        conn.close()
