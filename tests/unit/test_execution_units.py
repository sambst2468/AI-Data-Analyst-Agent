from datetime import date, datetime
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from app.errors import BadRequestError
from app.execution.models import CodeValidationError
from app.execution.pandas_executor import execute_pandas
from app.execution.pandas_validator import validate_pandas
from app.execution.sql_validator import validate_sql
from app.execution.worker import _normalize_result, _to_json_safe, run_pandas_worker


class _DummyEvent:
    def wait(self, timeout: float | None = None) -> bool:
        return True


class _DummyConn:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    def send(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    def close(self) -> None:
        self.closed = True


def test_worker_normalization_and_json_safety() -> None:
    assert _to_json_safe(None) is None
    assert _to_json_safe(float("nan")) is None
    assert _to_json_safe(float("inf")) is None
    assert _to_json_safe(date(2024, 1, 1)) == "2024-01-01"
    assert _to_json_safe(datetime(2024, 1, 1, 12, 0)) == "2024-01-01T12:00:00"
    assert _to_json_safe(np.int64(7)) == 7

    series_plain = pd.Series([1, 2, 3], name="counts")
    assert _normalize_result(series_plain, max_rows=10) == (["counts"], [[1], [2], [3]], False)

    series_named_idx = pd.Series([10, 20], index=pd.Index(["Sales", "HR"], name="dept"), name="n")
    assert _normalize_result(series_named_idx, max_rows=10) == (
        ["dept", "n"],
        [["Sales", 10], ["HR", 20]],
        False,
    )

    df_str_idx = pd.DataFrame({"n": [1, 2]}, index=pd.Index(["Sales", "HR"]))
    assert _normalize_result(df_str_idx, max_rows=10) == (
        ["index", "n"],
        [["Sales", 1], ["HR", 2]],
        False,
    )

    assert _normalize_result(np.array([4, 5]), max_rows=1) == (["value"], [[4]], True)
    assert _normalize_result({"a": 1, "b": 2}, max_rows=10) == (["a", "b"], [[1, 2]], False)
    assert _normalize_result(42, max_rows=10) == (["result"], [[42]], False)


def test_worker_direct_execution_paths(tmp_path: Path) -> None:
    import os
    import pickle

    conn = _DummyConn()
    df_bytes = pickle.dumps(pd.DataFrame({"dept": ["Sales", "HR"], "val": [10, 20]}))
    os.environ["WORKER_SECRET_TEST"] = "hidden"
    try:
        run_pandas_worker(
            "result = df['val'].sum()",
            df_bytes,
            None,
            1000,
            512,
            cast(Event, _DummyEvent()),
            cast(Connection, conn),
        )
        assert conn.closed is True
        assert conn.sent == [
            {"ok": True, "columns": ["result"], "rows": [[30]], "truncated": False}
        ]
        assert "WORKER_SECRET_TEST" not in os.environ

        err_conn = _DummyConn()
        run_pandas_worker(
            "result = 1 / 0",
            df_bytes,
            None,
            1000,
            512,
            cast(Event, _DummyEvent()),
            cast(Connection, err_conn),
        )
        assert err_conn.closed is True
        assert err_conn.sent[0]["ok"] is False
        assert "ZeroDivisionError" in err_conn.sent[0]["error"]

        missing_conn = _DummyConn()
        run_pandas_worker(
            "result = 1",
            None,
            None,
            1000,
            512,
            cast(Event, _DummyEvent()),
            cast(Connection, missing_conn),
        )
        assert missing_conn.sent[0]["ok"] is False
    finally:
        os.environ.pop("WORKER_SECRET_TEST", None)


def test_pandas_validator_and_executor_edge_cases() -> None:
    for bad in (
        "",
        "x\x00 = 1",
        "def bad(:",
        "x = 1",
        "df = 1\nresult = df",
        "result = missing_var",
        "result = df.agg()",
        "result = df.agg(123)",
        "result = df.agg({'salary': 'eval'})",
        "result = df.groupby('d').agg(x=('salary', 'exec'))",
        "result = df.apply('mean', axis=0)",
        "result = pd.DataFrame(*args)",
        "result = pd.DataFrame(**kwargs)",
        "result = pd.secret_tool()",
        "result = np.secret_tool()",
        "result = df.secret_method()",
        "result = [df.copy][0]()",
        "result = [x for x in range(5)]",
        "# comment only",
        "result = df.groupby('d').agg({123: 'mean'})",
        "result = df.groupby('d').agg(x=('salary', 'mean', 'extra'))",
        "result = format(df)",
        "result = (df if True else df)()",
        "a, b = 1, 2\nresult = a",
        "result = df['salary'].to_clipboard()",
        "result = df.groupby('d').agg(x=('salary', 'mean')).to_clipboard()",
    ):
        with pytest.raises(CodeValidationError):
            validate_pandas(bad)

    assert validate_pandas("result = df.salary.mean()", allowed_columns={"salary"})
    assert validate_pandas("result = df.groupby('d').agg(cnt=('id', 'count'))")
    assert validate_pandas("result = df.groupby('d').agg({'salary': ['mean', 'median']})")

    with pytest.raises(BadRequestError):
        execute_pandas("result = 1")

    with pytest.raises(BadRequestError) as zero_div_exc:
        execute_pandas("result = 1 / 0", df=pd.DataFrame({"a": [1]}))
    assert zero_div_exc.value.code == "PANDAS_EXECUTION_ERROR"


def test_sql_validator_edge_cases() -> None:
    for bad in (
        "",
        "SELECT\x00 1",
        ";",
        "-- comment only",
        "SELECT 'unterminated",
        "SELECT * INTO new_tbl FROM data",
        "SELECT UNNEST([1, 2]) FROM data",
        "WITH \u0441te AS (SELECT 1) SELECT * FROM \u0441te",
        "SELECT 1; SELECT 2",
    ):
        with pytest.raises(CodeValidationError):
            validate_sql(bad)

    with pytest.raises(CodeValidationError):
        validate_sql("SELECT d.id FROM other d", allowed_columns={"id"})

    with pytest.raises(CodeValidationError):
        validate_sql("SELECT unknown_fn(1) FROM data")


def test_windows_job_limit_failure_logs_warning_once_and_eof_handled(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import ctypes
    import logging

    from app.execution import pandas_executor

    class _FakeKernel32:
        def __init__(self, create_ok: int = 1, set_ok: int = 1, assign_ok: int = 1) -> None:
            self.create_ok = create_ok
            self.set_ok = set_ok
            self.assign_ok = assign_ok

        def CreateJobObjectW(self, _sec: Any, _name: Any) -> int:
            return self.create_ok

        def SetInformationJobObject(self, _j: int, _c: int, _i: Any, _s: int) -> int:
            return self.set_ok

        def OpenProcess(self, _acc: int, _inh: bool, _pid: int) -> int:
            return 77

        def AssignProcessToJobObject(self, _j: int, _p: int) -> int:
            return self.assign_ok

        def CloseHandle(self, _h: int) -> int:
            return 1

    monkeypatch.setattr(pandas_executor, "_job_limit_warned", False)
    fake_k32 = _FakeKernel32(create_ok=0)
    monkeypatch.setattr(ctypes.windll, "kernel32", fake_k32)

    with caplog.at_level(logging.WARNING, logger="app.execution"):
        assert pandas_executor.check_windows_job_support() is False
        assert pandas_executor._attach_windows_job_limit(1234, 512) is None
        assert len(caplog.records) == 1

    monkeypatch.setattr(pandas_executor, "_job_limit_warned", False)
    monkeypatch.setattr(ctypes.windll, "kernel32", _FakeKernel32(create_ok=10, set_ok=0))
    assert pandas_executor.check_windows_job_support() is False
    assert pandas_executor._attach_windows_job_limit(1234, 512) is None

    monkeypatch.setattr(pandas_executor, "_job_limit_warned", False)
    monkeypatch.setattr(
        ctypes.windll, "kernel32", _FakeKernel32(create_ok=10, set_ok=1, assign_ok=0)
    )
    assert pandas_executor._attach_windows_job_limit(1234, 512) is None
    assert pandas_executor._attach_windows_job_limit(None, 512) is None


def test_pandas_executor_handles_worker_eof_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.execution import pandas_executor

    class _EofConn:
        def poll(self, _timeout: float) -> bool:
            return True

        def recv(self) -> dict[str, Any]:
            raise EOFError

        def close(self) -> None:
            pass

    class _ChildConn:
        def close(self) -> None:
            pass

    class _FakeProcess:
        pid = 9999

        def start(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            pass

        def is_alive(self) -> bool:
            return False

        def kill(self) -> None:
            pass

    class _FakeEvent:
        def set(self) -> None:
            pass

    class _FakeCtx:
        def Pipe(self, duplex: bool = False) -> tuple[_EofConn, _ChildConn]:
            return _EofConn(), _ChildConn()

        def Event(self) -> _FakeEvent:
            return _FakeEvent()

        def Process(self, target: Any, args: Any) -> _FakeProcess:
            return _FakeProcess()

    monkeypatch.setattr(pandas_executor.mp, "get_context", lambda _mode: _FakeCtx())
    monkeypatch.setattr(pandas_executor, "_attach_windows_job_limit", lambda _p, _m: None)

    with pytest.raises(BadRequestError) as exc_info:
        execute_pandas("result = df", df=pd.DataFrame({"a": [1]}))
    assert exc_info.value.code == "PANDAS_EXECUTION_ERROR"
