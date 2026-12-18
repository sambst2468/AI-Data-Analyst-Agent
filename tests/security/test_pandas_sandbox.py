from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.errors import BadRequestError, GatewayTimeoutError
from app.execution.models import CodeValidationError
from app.execution.pandas_executor import execute_pandas
from app.execution.pandas_validator import validate_pandas
from app.ingestion.cleaner import clean_table
from app.ingestion.loader import load_csv_table
from app.storage.repository import write_dataframe_to_duckdb

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _load_hr_df() -> pd.DataFrame:
    raw = load_csv_table((FIXTURES_DIR / "hr.csv").read_bytes(), max_rows=500, max_columns=20)
    cleaned_df, _ = clean_table(raw)
    return cleaned_df


def test_P01_import_rejected() -> None:
    for snippet in (
        "import os\nresult = df",
        "from os import environ\nresult = df",
        "result = __import__('os')",
    ):
        with pytest.raises(CodeValidationError):
            validate_pandas(snippet)


def test_P02_dunder_class_mro_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_pandas("result = ().__class__.__mro__")


def test_P03_open_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_pandas("result = open('x', 'w')")


def test_P04_pd_read_csv_rejected() -> None:
    for snippet in (
        "result = pd.read_csv('/etc/passwd')",
        "result = pd.read_parquet('/tmp/x.parquet')",
        "result = pd.read_json('/tmp/x.json')",
    ):
        with pytest.raises(CodeValidationError):
            validate_pandas(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "result = df.to_csv('x.csv')",
        "result = df.to_pickle('x.pkl')",
        "result = df.to_parquet('x.parquet')",
        "result = df.to_json('x.json')",
        "result = df.to_excel('x.xlsx')",
    ],
)
def test_P05_file_writing_to_methods_rejected(snippet: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_pandas(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "result = df.query('salary > 1000')",
        "result = df.eval('salary + 1')",
        "result = df.pipe(len)",
        "result = df.agg('to_csv')",
        "result = df['salary'].apply('eval')",
        "result = df['salary'].transform('exec')",
        "result = df['salary'].map('getattr')",
        "result = df.groupby('department').agg({'salary': 'to_csv'})",
    ],
)
def test_P06_query_eval_pipe_and_unsafe_agg_rejected(snippet: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_pandas(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "result = eval('1 + 1')",
        "exec('x = 1')\nresult = df",
        "result = getattr(df, 'columns')",
        "result = globals()",
        "result = locals()",
    ],
)
def test_P07_eval_exec_getattr_globals_rejected(snippet: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_pandas(snippet)


def test_P08a_memory_heavy_expression_returns_memory_limit_exceeded() -> None:
    memory_code = "result = np.arange(400000000)"
    with pytest.raises(BadRequestError) as mem_exc:
        execute_pandas(
            memory_code,
            df=pd.DataFrame({"a": [1]}),
            timeout_s=10,
            memory_limit_mb=1024,
        )
    assert mem_exc.value.code == "MEMORY_LIMIT_EXCEEDED"

    healthy = execute_pandas(
        "result = df.groupby('department')['salary'].mean().reset_index()",
        df=_load_hr_df(),
        timeout_s=10,
    )
    assert healthy.row_count == 4


def test_P08b_slow_expression_times_out() -> None:
    slow_code = "result = sum(range(150000000))"
    with pytest.raises(GatewayTimeoutError) as timeout_exc:
        execute_pandas(
            slow_code,
            df=pd.DataFrame({"a": [1]}),
            timeout_s=0.35,
            memory_limit_mb=4096,
        )
    assert timeout_exc.value.code == "QUERY_TIMEOUT"

    healthy = execute_pandas(
        "result = df.groupby('department')['salary'].mean().reset_index()",
        df=_load_hr_df(),
        timeout_s=10,
    )
    assert healthy.row_count == 4


def test_pandas_default_memory_limit_handles_200k_by_20_groupby() -> None:
    row_count = 200000
    data: dict[str, Any] = {f"metric_{idx}": np.arange(row_count, dtype=float) for idx in range(19)}
    data["grp"] = [f"G{idx % 10}" for idx in range(row_count)]
    big_df = pd.DataFrame(data)

    res = execute_pandas(
        "result = df.groupby('grp').mean().reset_index()",
        df=big_df,
        timeout_s=10,
    )
    assert res.row_count == 10
    assert len(res.columns) == 20


def test_P09_valid_groupby_runs_in_spawned_worker(tmp_path: Path) -> None:
    hr_df = _load_hr_df()
    duckdb_path = tmp_path / "hr.duckdb"
    write_dataframe_to_duckdb(duckdb_path, hr_df)

    code = """
grouped = df.groupby('department').agg(
    headcount=('employee_id', 'count'),
    avg_salary=('salary', 'mean'),
).reset_index()
result = grouped.sort_values('avg_salary', ascending=False)
"""
    res = execute_pandas(code, duckdb_path=duckdb_path, timeout_s=10)
    assert res.columns == ["department", "headcount", "avg_salary"]
    assert res.row_count == 4
    assert res.truncated is False
    totals = {row[0]: row[1] for row in res.rows}
    assert totals == {"Sales": 40, "Engineering": 100, "HR": 10, "Support": 50}


@pytest.mark.parametrize(
    "snippet",
    [
        "result = df.__dict__",
        "result = df.columns.__class__",
        "result = df.iloc.__self__.__class__",
        "result = (1).__class__.__base__.__subclasses__()",
        "result = df.copy.__globals__",
        "result = df._mgr",
    ],
)
def test_pandas_extra_attribute_chains_reaching_dunder_rejected(snippet: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_pandas(snippet)


def test_pandas_extra_unicode_lookalikes_and_disabled_engine() -> None:
    with pytest.raises(CodeValidationError):
        validate_pandas("r\u0435sult = df")

    with pytest.raises(CodeValidationError):
        validate_pandas("result = df.\u0441opy()")

    with pytest.raises(BadRequestError) as disabled_exc:
        execute_pandas("result = df", df=pd.DataFrame({"a": [1]}), enabled=False)
    assert disabled_exc.value.code == "PANDAS_DISABLED"


def test_pandas_worker_clears_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    import multiprocessing as mp
    import os
    import pickle

    from app.execution.worker import run_pandas_worker

    monkeypatch.setenv("TEST_SENSITIVE_TOKEN", "must-not-leak")
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    start_event = ctx.Event()
    df_bytes = pickle.dumps(pd.DataFrame({"x": [1, 2]}))
    process = ctx.Process(
        target=run_pandas_worker,
        args=(
            "result = len(df)",
            df_bytes,
            None,
            1000,
            512,
            start_event,
            child_conn,
        ),
    )
    process.start()
    child_conn.close()
    start_event.set()
    assert parent_conn.poll(5.0)
    ready = parent_conn.recv()
    assert ready == {"ready": True}
    assert parent_conn.poll(5.0)
    payload = parent_conn.recv()
    process.join(timeout=2.0)
    parent_conn.close()
    assert payload["ok"] is True
    assert payload["rows"] == [[2]]
    assert os.environ.get("TEST_SENSITIVE_TOKEN") == "must-not-leak"


@pytest.mark.parametrize(
    "snippet",
    [
        "result = df[(df['department'] == 'Engineering') & (df['attrition'] == 'Yes')].shape[0]",
        "result = df[(df['department'] == 'Engineering') | (df['department'] == 'Sales')].shape[0]",
        "result = df[~(df['attrition'] == 'Yes')].shape[0]",
        "result = df[(df['department'] == 'Engineering') ^ (df['attrition'] == 'Yes')].shape[0]",
        "result = df[df['salary'].between(40000, 80000)]['employee_id'].count()",
        "result = df[df['department'].isin(['Engineering', 'Sales'])]['salary'].mean()",
        "result = (df['salary'].mean() > 50000) and (df['attrition'] == 'Yes').any()",
        "result = (df['salary'].mean() > 100000) or (df['salary'].max() > 200000)",
        "result = not (df['salary'] < 0).any()",
        "result = 40000 <= df['salary'].mean() <= 80000",
        "result = df.loc[(df['department'] == 'Engineering') & (df['salary'] >= 50000), "
        "['employee_id', 'salary']]",
    ],
)
def test_pandas_safe_boolean_operators_and_masks_accepted(snippet: str) -> None:
    validated = validate_pandas(snippet)
    assert "result" in validated

    sample_df = pd.DataFrame(
        {
            "employee_id": ["E1", "E2", "E3"],
            "department": ["Engineering", "Sales", "Engineering"],
            "attrition": ["Yes", "No", "No"],
            "salary": [60000, 50000, 90000],
        }
    )
    res = execute_pandas(
        "result = int(df[(df['department'] == 'Engineering') "
        "& (df['attrition'] == 'Yes')].shape[0])",
        df=sample_df,
        enabled=True,
    )
    assert res.rows == [[1]]
