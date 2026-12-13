import ctypes
import logging
import multiprocessing as mp
import pickle
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any

import pandas as pd

from app.errors import BadRequestError, GatewayTimeoutError
from app.execution.models import ExecutionResult
from app.execution.pandas_validator import validate_pandas
from app.execution.worker import run_pandas_worker

logger = logging.getLogger("app.execution")

_DEFAULT_MAX_OUTPUT_ROWS = 1000
_DEFAULT_MEMORY_LIMIT_MB = 2048
_STARTUP_TIMEOUT_S = 30.0
_job_limit_warned = False

_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS = 9
_PROCESS_ALL_ACCESS = 0x1F0FFF


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JobObjectBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobObjectBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _get_kernel32() -> Any | None:
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    return getattr(windll, "kernel32", None)


def _warn_job_limit_once(message: str) -> None:
    global _job_limit_warned
    if not _job_limit_warned:
        logger.warning(message)
        _job_limit_warned = True


def check_windows_job_support(memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB) -> bool:
    """Verify Windows Job Object memory limits can be configured, warning once if unavailable."""
    if sys.platform != "win32":
        return True
    kernel32 = _get_kernel32()
    if kernel32 is None:
        _warn_job_limit_once("Windows kernel32 unavailable; Pandas memory limit inactive.")
        return False
    job_handle: int = kernel32.CreateJobObjectW(None, None)
    if not job_handle:
        _warn_job_limit_once("Windows Job Object creation failed; Pandas memory limit inactive.")
        return False

    info = _JobObjectExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = (
        _JOB_OBJECT_LIMIT_PROCESS_MEMORY | _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    )
    info.ProcessMemoryLimit = memory_limit_mb * 1024 * 1024
    set_ok = bool(
        kernel32.SetInformationJobObject(
            job_handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
    )
    kernel32.CloseHandle(job_handle)
    if not set_ok:
        _warn_job_limit_once("Windows Job Object limits failed; Pandas memory limit inactive.")
    return set_ok


def _attach_windows_job_limit(pid: int | None, memory_limit_mb: int) -> int | None:
    if sys.platform != "win32" or pid is None:
        return None
    kernel32 = _get_kernel32()
    if kernel32 is None:
        _warn_job_limit_once("Windows kernel32 unavailable; Pandas memory limit inactive.")
        return None
    job_handle: int = kernel32.CreateJobObjectW(None, None)
    if not job_handle:
        _warn_job_limit_once("Windows Job Object creation failed; Pandas memory limit inactive.")
        return None

    info = _JobObjectExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = (
        _JOB_OBJECT_LIMIT_PROCESS_MEMORY | _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    )
    info.ProcessMemoryLimit = memory_limit_mb * 1024 * 1024

    set_ok = kernel32.SetInformationJobObject(
        job_handle,
        _JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    proc_handle: int = kernel32.OpenProcess(_PROCESS_ALL_ACCESS, False, pid)
    if not set_ok or not proc_handle:
        if proc_handle:
            kernel32.CloseHandle(proc_handle)
        kernel32.CloseHandle(job_handle)
        _warn_job_limit_once(
            "Windows Job Object configuration failed; Pandas memory limit inactive."
        )
        return None

    assign_ok = kernel32.AssignProcessToJobObject(job_handle, proc_handle)
    kernel32.CloseHandle(proc_handle)
    if not assign_ok:
        kernel32.CloseHandle(job_handle)
        _warn_job_limit_once("Windows Job Object assignment failed; Pandas memory limit inactive.")
        return None
    return job_handle


def _close_windows_job(job_handle: int | None) -> None:
    if sys.platform == "win32" and job_handle:
        kernel32 = _get_kernel32()
        if kernel32 is not None:
            kernel32.CloseHandle(job_handle)


def execute_pandas(
    code: str,
    *,
    df: pd.DataFrame | None = None,
    duckdb_path: Path | None = None,
    timeout_s: int | float = 10,
    max_rows: int = _DEFAULT_MAX_OUTPUT_ROWS,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
    enabled: bool = True,
    allowed_columns: set[str] | None = None,
) -> ExecutionResult:
    """Validate and execute Pandas code inside a spawned, resource-limited worker process."""
    if not enabled:
        raise BadRequestError(
            "Pandas execution engine is disabled.",
            code="PANDAS_DISABLED",
        )

    if df is None and duckdb_path is None:
        raise BadRequestError("No dataset provided for Pandas execution.", code="MISSING_DATASET")

    validated_code = validate_pandas(code, allowed_columns=allowed_columns)
    df_bytes = pickle.dumps(df) if duckdb_path is None and df is not None else None
    duckdb_path_str = str(duckdb_path) if duckdb_path is not None else None

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    start_event = ctx.Event()
    process = ctx.Process(
        target=run_pandas_worker,
        args=(
            validated_code,
            df_bytes,
            duckdb_path_str,
            max_rows,
            memory_limit_mb,
            start_event,
            child_conn,
        ),
    )

    job_handle: int | None = None
    try:
        process.start()
        child_conn.close()
        job_handle = _attach_windows_job_limit(process.pid, memory_limit_mb)
        start_event.set()

        startup_wait_s = max(float(timeout_s), _STARTUP_TIMEOUT_S)
        if not parent_conn.poll(startup_wait_s):
            process.kill()
            process.join(timeout=2.0)
            raise GatewayTimeoutError(
                f"Pandas worker startup exceeded {startup_wait_s}s timeout.",
                code="QUERY_TIMEOUT",
            )

        try:
            ready_msg: dict[str, Any] = parent_conn.recv()
        except EOFError as exc:
            process.join(timeout=2.0)
            raise BadRequestError(
                "Pandas worker terminated due to memory limit during startup.",
                code="MEMORY_LIMIT_EXCEEDED",
            ) from exc

        if not ready_msg.get("ready"):
            process.join(timeout=2.0)
            error_code = str(ready_msg.get("error_code") or "PANDAS_EXECUTION_ERROR")
            raise BadRequestError(
                str(ready_msg.get("error") or "Pandas worker failed during startup."),
                code=error_code,
            )

        if not parent_conn.poll(timeout_s):
            process.kill()
            process.join(timeout=2.0)
            raise GatewayTimeoutError(
                f"Pandas execution exceeded {timeout_s}s timeout.",
                code="QUERY_TIMEOUT",
            )

        try:
            payload: dict[str, Any] = parent_conn.recv()
        except EOFError as exc:
            process.join(timeout=2.0)
            raise BadRequestError(
                "Pandas worker terminated due to memory limit.",
                code="MEMORY_LIMIT_EXCEEDED",
            ) from exc

        process.join(timeout=2.0)
        if not payload.get("ok"):
            error_code = str(payload.get("error_code") or "PANDAS_EXECUTION_ERROR")
            raise BadRequestError(
                f"Pandas execution failed: {payload.get('error', 'unknown error')}",
                code=error_code,
            )

        rows: list[list[Any]] = payload["rows"]
        return ExecutionResult(
            columns=payload["columns"],
            rows=rows,
            truncated=bool(payload["truncated"]),
            row_count=len(rows),
        )
    finally:
        parent_conn.close()
        if process.is_alive():
            process.kill()
            process.join(timeout=2.0)
        _close_windows_job(job_handle)
