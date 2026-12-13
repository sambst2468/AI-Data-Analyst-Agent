import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from app.errors import BadRequestError, UnsupportedMediaTypeError
from app.ingestion.cleaner import clean_table
from app.ingestion.loader import (
    RawTable,
    decode_csv_bytes,
    detect_csv_delimiter,
    load_csv_table,
    validate_upload_file,
)
from app.ingestion.profiler import profile_dataframe
from app.storage.files import ensure_within_dir, sanitize_original_name, validate_dataset_id

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def test_storage_path_safety_rejects_escape(tmp_path: Path) -> None:
    with pytest.raises(BadRequestError):
        ensure_within_dir(tmp_path, tmp_path / ".." / "escape.csv")

    with pytest.raises(BadRequestError):
        validate_dataset_id("../bad")

    assert sanitize_original_name("../../folder\\secret.csv") == "secret.csv"
    assert sanitize_original_name(None) == "uploaded_file"


def test_unsupported_extension_and_binary_csv_rejected() -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload_file("legacy.xls", b"data", max_upload_mb=25)

    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload_file("binary.csv", b"PK\x03\x04binary", max_upload_mb=25)


def test_encrypted_and_corrupt_xlsx_rejected() -> None:
    with pytest.raises(BadRequestError) as exc_info:
        validate_upload_file(
            "secret.xlsx",
            b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1encrypted",
            max_upload_mb=25,
        )
    assert exc_info.value.code == "ENCRYPTED_WORKBOOK"

    fake_zip = BytesIO()
    with zipfile.ZipFile(fake_zip, "w") as archive:
        archive.writestr("hello.txt", "not a workbook")
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload_file("not_excel.xlsx", fake_zip.getvalue(), max_upload_mb=25)


def test_csv_delimiter_detection_tab_and_pipe() -> None:
    assert detect_csv_delimiter("a\tb\tc\n1\t2\t3\n") == "\t"
    assert detect_csv_delimiter("a|b|c\n1|2|3\n") == "|"
    assert decode_csv_bytes("\ufeffa,b\n1,2\n".encode()) == "a,b\n1,2\n"


def test_sales_csv_parses_dates_and_profiles_date_range() -> None:
    sales_bytes = (FIXTURES_DIR / "sales.csv").read_bytes()
    raw = load_csv_table(sales_bytes, max_rows=100, max_columns=20)
    cleaned_df, meta = clean_table(raw)
    profile = profile_dataframe(cleaned_df, meta.column_map)

    cols = {col.name: col for col in profile.columns}
    assert cols["date"].inferred_type == "datetime"
    assert cols["date"].date_range is not None
    assert cols["date"].date_range["min"].startswith("2024-01-01")
    assert cols["date"].date_range["max"].startswith("2025-12-01")
    assert cols["revenue"].inferred_type == "integer"
    assert cols["revenue"].min == 1000.0
    assert cols["revenue"].max == 5000.0


def test_cleaner_drops_empty_column_and_normalizes_camel_case() -> None:
    raw = RawTable(
        headers=["EmployeeID", "   ", "First Name"],
        rows=[
            ["1", None, "  Alice  "],
            ["2", "", "  Bob  "],
        ],
    )
    cleaned_df, meta = clean_table(raw)
    assert list(cleaned_df.columns) == ["employee_id", "first_name"]
    assert meta.column_map == {"employee_id": "EmployeeID", "first_name": "First Name"}
    assert any(step.action == "drop_empty_columns" for step in meta.steps)


def test_xlsx_size_limit_and_invalid_sheet_errors(tmp_path: Path) -> None:
    from openpyxl import Workbook

    from app.ingestion.loader import inspect_xlsx_sheets, load_xlsx_sheet

    workbook = Workbook()
    ws = workbook.active
    assert ws is not None
    ws.title = "Main"
    ws.append(["a", "b"])
    ws.append(["1", "2"])
    buf = BytesIO()
    workbook.save(buf)
    xlsx_bytes = buf.getvalue()

    previews = inspect_xlsx_sheets(xlsx_bytes)
    assert "Main" in previews

    with pytest.raises(BadRequestError) as missing_sheet:
        load_xlsx_sheet(xlsx_bytes, "NonExistent", max_rows=100, max_columns=20)
    assert missing_sheet.value.code == "SHEET_NOT_FOUND"

    with pytest.raises(BadRequestError) as invalid_xlsx:
        load_xlsx_sheet(b"not-zip", "Main", max_rows=100, max_columns=20)
    assert invalid_xlsx.value.code == "INVALID_XLSX"

    with pytest.raises(BadRequestError) as invalid_inspect:
        inspect_xlsx_sheets(b"not-zip")
    assert invalid_inspect.value.code == "INVALID_XLSX"


def test_non_ascii_header_cafe_sales_flows_through_cleaning_to_sql(tmp_path: Path) -> None:
    from app.execution.sql_executor import execute_sql
    from app.storage.repository import write_dataframe_to_duckdb

    raw = RawTable(
        headers=["café_sales", "region"],
        rows=[["150.50", "North"], ["200.00", "South"]],
    )
    cleaned_df, meta = clean_table(raw)
    assert list(cleaned_df.columns) == ["cafe_sales", "region"]
    assert meta.column_map == {"cafe_sales": "café_sales", "region": "region"}

    duckdb_path = tmp_path / "cafe.duckdb"
    write_dataframe_to_duckdb(duckdb_path, cleaned_df)
    result = execute_sql(
        duckdb_path,
        "SELECT SUM(cafe_sales) AS total_sales FROM data",
        allowed_columns=set(cleaned_df.columns),
    )
    assert result.rows == [[350.5]]
