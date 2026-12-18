from pathlib import Path

import duckdb
import pytest

from app.errors import BadRequestError, GatewayTimeoutError
from app.execution.models import CodeValidationError
from app.execution.sql_executor import execute_sql, open_restricted_duckdb_connection
from app.execution.sql_validator import validate_sql
from app.ingestion.cleaner import clean_table
from app.ingestion.loader import load_csv_table
from app.storage.repository import write_dataframe_to_duckdb

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _create_hr_duckdb(tmp_path: Path) -> Path:
    raw = load_csv_table((FIXTURES_DIR / "hr.csv").read_bytes(), max_rows=500, max_columns=20)
    cleaned_df, _ = clean_table(raw)
    duckdb_path = tmp_path / "hr.duckdb"
    write_dataframe_to_duckdb(duckdb_path, cleaned_df)
    return duckdb_path


def _create_large_duckdb(tmp_path: Path, row_count: int = 5000) -> Path:
    duckdb_path = tmp_path / "large.duckdb"
    conn = duckdb.connect(str(duckdb_path))
    try:
        conn.execute(
            f"CREATE TABLE data AS SELECT range AS id, range % 10 AS grp FROM range({row_count})"
        )
    finally:
        conn.close()
    return duckdb_path


def test_S01_grouped_select_with_cte(tmp_path: Path) -> None:
    duckdb_path = _create_hr_duckdb(tmp_path)
    sql = """
    WITH dept_counts AS (
        SELECT
            department,
            COUNT(*) AS headcount,
            SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) AS leavers
        FROM data
        GROUP BY department
    )
    SELECT
        department,
        headcount,
        leavers,
        ROUND(leavers * 100.0 / headcount, 1) AS attrition_rate
    FROM dept_counts
    ORDER BY attrition_rate DESC
    """
    result = execute_sql(duckdb_path, sql)
    assert result.columns == ["department", "headcount", "leavers", "attrition_rate"]
    assert result.rows[0] == ["Sales", 40, 12, 30.0]
    assert result.truncated is False


def test_S02_drop_table_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_sql("DROP TABLE data")


def test_S03_multi_statement_delete_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_sql("SELECT 1; DELETE FROM data")


def test_S04_read_csv_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_sql("SELECT * FROM read_csv('/etc/passwd')")


def test_S05_file_path_table_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_sql("SELECT * FROM '/etc/passwd'")


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH '/tmp/other.db'",
        "COPY data TO '/tmp/out.csv'",
        "PRAGMA version",
        "INSTALL httpfs",
        "SET memory_limit = '1GB'",
        "LOAD httpfs",
        "CALL duckdb_secrets()",
        "EXPORT DATABASE '/tmp/exp'",
    ],
)
def test_S06_forbidden_statements_rejected(sql: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_sql(sql)


def test_S07_getenv_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_sql("SELECT getenv('LLM_API_KEY')")


def test_S08_unknown_table_rejected() -> None:
    with pytest.raises(CodeValidationError):
        validate_sql("SELECT * FROM secret_users")


def test_S09_huge_cross_join_timeout(tmp_path: Path) -> None:
    duckdb_path = _create_large_duckdb(tmp_path, row_count=5000)
    sql = "SELECT COUNT(*) FROM data a CROSS JOIN data b CROSS JOIN data c"
    with pytest.raises(GatewayTimeoutError) as exc_info:
        execute_sql(duckdb_path, sql, timeout_s=0.15)
    assert exc_info.value.code == "QUERY_TIMEOUT"


def test_S10_5000_row_result_capped_at_1000_with_truncated(tmp_path: Path) -> None:
    duckdb_path = _create_large_duckdb(tmp_path, row_count=5000)
    result = execute_sql(duckdb_path, "SELECT id, grp FROM data ORDER BY id")
    assert result.row_count == 1000
    assert len(result.rows) == 1000
    assert result.truncated is True
    assert result.rows[0] == [0, 0]
    assert result.rows[-1] == [999, 9]

    agg = execute_sql(duckdb_path, "SELECT COUNT(*) AS total FROM data")
    assert agg.rows == [[5000]]
    assert agg.truncated is False


def test_duckdb_security_settings_active(tmp_path: Path) -> None:
    duckdb_path = _create_hr_duckdb(tmp_path)
    conn = open_restricted_duckdb_connection(duckdb_path)
    try:
        ext_setting = conn.execute("SELECT current_setting('enable_external_access')").fetchone()
        assert ext_setting == (False,)

        with pytest.raises(duckdb.Error):
            conn.execute("CREATE TABLE unauthorized (x INT)")

        with pytest.raises(duckdb.Error):
            conn.execute("SET enable_external_access = true")

        with pytest.raises(duckdb.Error):
            conn.execute("SET memory_limit = '1GB'")
    finally:
        conn.close()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; -- harmless comment\nDROP TABLE data",
        "SELECT 1 /* ; DROP TABLE data */ ; DELETE FROM data",
        "SELECT 1 -- trailing;\n; SELECT 2",
    ],
)
def test_sql_extra_comments_hiding_second_statement_rejected(sql: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DeLeTe FrOm data",
        "PrAgMa database_list",
        "AtTaCh '/tmp/x.db'",
        "sElEcT * fRoM ReAd_CsV('/etc/passwd')",
        "CoPy data To '/tmp/out.csv'",
    ],
)
def test_sql_extra_mixed_case_keywords_rejected(sql: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM \"read_csv\"('/etc/passwd')",
        'SELECT * FROM "other_table"',
        'SELECT * FROM "data.csv"',
        "SELECT \"getenv\"('LLM_API_KEY')",
        "SELECT * FROM main.data",
    ],
)
def test_sql_extra_quoted_and_qualified_identifiers_rejected(sql: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "WITH cte AS (SELECT getenv('LLM_API_KEY') AS val) SELECT * FROM cte",
        "WITH cte AS (SELECT * FROM read_csv('/etc/passwd')) SELECT * FROM cte",
        "SELECT * FROM (SELECT duckdb_secrets() AS s)",
        "SELECT * FROM data WHERE department IN (SELECT current_setting('memory_limit'))",
    ],
)
def test_sql_extra_subqueries_and_ctes_calling_forbidden_functions_rejected(sql: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "\u0405ELECT * FROM data",
        "SELECT * FROM d\u0430ta",
        "SELECT \u0441ount(*) FROM data",
        "SELECT\u200b * FROM data",
    ],
)
def test_sql_extra_unicode_lookalikes_rejected(sql: str) -> None:
    with pytest.raises(CodeValidationError):
        validate_sql(sql)


def test_sql_allows_unicode_inside_string_literals_and_validates_columns(tmp_path: Path) -> None:
    normalized = validate_sql(
        "SELECT department FROM data WHERE department = 'München'; -- ok",
        allowed_columns={"department", "salary"},
    )
    assert "DROP" not in normalized
    assert "München" in normalized

    with pytest.raises(CodeValidationError):
        validate_sql("SELECT missing_col FROM data", allowed_columns={"department"})

    with pytest.raises(CodeValidationError):
        validate_sql("SELECT * FROM")

    duckdb_path = _create_hr_duckdb(tmp_path)
    with pytest.raises(BadRequestError):
        execute_sql(duckdb_path, "SELECT nonexistent_column FROM data")


_SAFE_SQL_CONSTRUCTS = [
    (
        "and_connector",
        "SELECT COUNT(*) FROM data WHERE department = 'Engineering' AND attrition = 'Yes'",
    ),
    (
        "or_connector",
        "SELECT COUNT(*) FROM data WHERE department = 'Engineering' OR department = 'Sales'",
    ),
    ("not_operator", "SELECT COUNT(*) FROM data WHERE NOT (attrition = 'Yes')"),
    (
        "nested_and_or",
        "SELECT COUNT(*) FROM data "
        "WHERE (department = 'Engineering' AND attrition = 'Yes') OR salary > 90000",
    ),
    (
        "xor_operator",
        "SELECT COUNT(*) FROM data WHERE XOR(department = 'Engineering', attrition = 'Yes')",
    ),
    ("between_range", "SELECT COUNT(*) FROM data WHERE salary BETWEEN 40000 AND 80000"),
    ("not_between_range", "SELECT COUNT(*) FROM data WHERE salary NOT BETWEEN 40000 AND 80000"),
    ("in_list", "SELECT COUNT(*) FROM data WHERE department IN ('Engineering', 'Sales')"),
    ("not_in_list", "SELECT COUNT(*) FROM data WHERE department NOT IN ('HR', 'Finance')"),
    ("is_null", "SELECT COUNT(*) FROM data WHERE email IS NULL"),
    ("is_not_null", "SELECT COUNT(*) FROM data WHERE email IS NOT NULL"),
    ("like_pattern", "SELECT COUNT(*) FROM data WHERE department LIKE 'Eng%'"),
    ("not_like_pattern", "SELECT COUNT(*) FROM data WHERE department NOT LIKE 'Eng%'"),
    ("ilike_pattern", "SELECT COUNT(*) FROM data WHERE department ILIKE '%sal%'"),
    ("case_searched", "SELECT CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END AS flag FROM data"),
    (
        "case_simple",
        "SELECT CASE department WHEN 'Engineering' THEN 'Tech' ELSE 'Other' END AS grp FROM data",
    ),
    ("cast_as", "SELECT CAST(salary AS DOUBLE) AS sal_num FROM data"),
    ("try_cast_as", "SELECT TRY_CAST(salary AS BIGINT) AS sal_int FROM data"),
    ("double_colon_cast", "SELECT salary::DOUBLE AS sal_num FROM data"),
    ("arithmetic_ops", "SELECT (salary + 100) * 2 / 3.0 - 1 AS adjusted FROM data"),
    ("modulo_and_unary_minus", "SELECT salary % 1000 AS rem, -salary AS neg_sal FROM data"),
    (
        "comparison_ops",
        "SELECT COUNT(*) FROM data "
        "WHERE salary <> 50000 AND salary != 60000 AND salary >= 30000 AND salary <= 200000",
    ),
    (
        "distinct_order_limit",
        "SELECT DISTINCT department FROM data ORDER BY department ASC LIMIT 10",
    ),
    ("count_distinct", "SELECT COUNT(DISTINCT department) AS dept_cnt FROM data"),
    (
        "having_order_limit_offset",
        "SELECT department, COUNT(*) AS n FROM data "
        "GROUP BY department HAVING COUNT(*) > 5 AND AVG(salary) >= 40000 "
        "ORDER BY n DESC LIMIT 5 OFFSET 0",
    ),
    (
        "window_row_number",
        "SELECT employee_id, salary, "
        "ROW_NUMBER() OVER (PARTITION BY department ORDER BY salary DESC) AS rn FROM data",
    ),
    (
        "window_rank",
        "SELECT employee_id, salary, RANK() OVER (ORDER BY salary DESC) AS rnk FROM data",
    ),
    (
        "window_dense_rank",
        "SELECT employee_id, salary, "
        "DENSE_RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS drnk FROM data",
    ),
    (
        "window_lag",
        "SELECT employee_id, salary, "
        "LAG(salary, 1) OVER (PARTITION BY department ORDER BY hire_date) AS prev_sal FROM data",
    ),
    (
        "window_lead",
        "SELECT employee_id, salary, "
        "LEAD(salary, 1, 0) OVER (ORDER BY hire_date) AS next_sal FROM data",
    ),
    (
        "window_running_sum",
        "SELECT employee_id, SUM(salary) OVER ("
        "PARTITION BY department ORDER BY hire_date "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total FROM data",
    ),
    (
        "scalar_subquery",
        "SELECT employee_id FROM data WHERE salary > (SELECT AVG(salary) FROM data)",
    ),
    (
        "exists_subquery",
        "SELECT a.employee_id FROM data AS a "
        "WHERE EXISTS (SELECT 1 FROM data AS b "
        "WHERE b.department = a.department AND b.attrition = 'Yes')",
    ),
    (
        "in_subquery",
        "SELECT employee_id FROM data WHERE department IN ("
        "SELECT department FROM data GROUP BY department HAVING COUNT(*) > 10)",
    ),
    (
        "cte_with_aggregate",
        "WITH dept_avg AS ("
        "SELECT department, AVG(salary) AS avg_sal FROM data GROUP BY department) "
        "SELECT department, avg_sal FROM dept_avg ORDER BY avg_sal DESC",
    ),
    (
        "cte_filtered",
        "WITH tech AS (SELECT employee_id, salary FROM data WHERE department = 'Engineering') "
        "SELECT COUNT(*) FROM tech",
    ),
    (
        "union_all",
        "SELECT department FROM data WHERE department = 'Engineering' "
        "UNION ALL SELECT department FROM data WHERE department = 'Sales'",
    ),
    (
        "union_distinct",
        "SELECT department FROM data WHERE salary > 80000 "
        "UNION SELECT department FROM data WHERE attrition = 'Yes'",
    ),
    (
        "date_trunc",
        "SELECT DATE_TRUNC('month', CAST(hire_date AS DATE)) AS hire_month, "
        "COUNT(*) AS hires FROM data GROUP BY 1 ORDER BY 1",
    ),
    (
        "strftime",
        "SELECT STRFTIME(CAST(hire_date AS DATE), '%Y-%m') AS ym, "
        "COUNT(*) AS c FROM data GROUP BY ym",
    ),
    (
        "extract_year",
        "SELECT EXTRACT(YEAR FROM CAST(hire_date AS DATE)) AS yr, "
        "COUNT(*) AS c FROM data GROUP BY yr",
    ),
    (
        "year_month_quarter",
        "SELECT YEAR(CAST(hire_date AS DATE)) AS yr, "
        "MONTH(CAST(hire_date AS DATE)) AS mo, "
        "QUARTER(CAST(hire_date AS DATE)) AS qtr FROM data",
    ),
    (
        "date_diff",
        "SELECT DATE_DIFF('day', CAST(hire_date AS DATE), CURRENT_DATE) AS days_employed FROM data",
    ),
    ("date_part", "SELECT DATE_PART('year', CAST(hire_date AS DATE)) AS yr FROM data"),
    ("filter_clause", "SELECT COUNT(*) FILTER (WHERE attrition = 'Yes') AS leavers FROM data"),
    (
        "median_quantile_cont",
        "SELECT MEDIAN(salary) AS med_sal, QUANTILE_CONT(salary, 0.75) AS p75 FROM data",
    ),
]


@pytest.mark.parametrize(
    ("label", "sql"),
    _SAFE_SQL_CONSTRUCTS,
    ids=[item[0] for item in _SAFE_SQL_CONSTRUCTS],
)
def test_safe_sql_constructs_accepted(label: str, sql: str) -> None:
    allowed_cols = {
        "employee_id",
        "department",
        "attrition",
        "salary",
        "hire_date",
        "email",
        "tenure_months",
    }
    normalized = validate_sql(sql, allowed_columns=allowed_cols)
    assert normalized
    assert len(_SAFE_SQL_CONSTRUCTS) >= 40
