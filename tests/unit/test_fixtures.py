import csv
from pathlib import Path

from openpyxl import load_workbook

from scripts.make_fixtures import generate_all_fixtures


def test_make_fixtures_is_deterministic_and_accurate(tmp_path: Path) -> None:
    generate_all_fixtures(tmp_path)

    with (tmp_path / "hr.csv").open(encoding="utf-8") as handle:
        hr_rows = list(csv.DictReader(handle))

    assert len(hr_rows) == 200
    assert hr_rows[0]["employee_id"] == "E001"
    assert hr_rows[-1]["employee_id"] == "E200"

    by_dept: dict[str, list[dict[str, str]]] = {}
    for row in hr_rows:
        by_dept.setdefault(row["department"], []).append(row)

    assert len(by_dept["Sales"]) == 40
    assert sum(1 for r in by_dept["Sales"] if r["attrition"] == "Yes") == 12
    assert len(by_dept["Engineering"]) == 100
    assert sum(1 for r in by_dept["Engineering"] if r["attrition"] == "Yes") == 15
    assert len(by_dept["HR"]) == 10
    assert sum(1 for r in by_dept["HR"] if r["attrition"] == "Yes") == 2
    assert len(by_dept["Support"]) == 50
    assert sum(1 for r in by_dept["Support"] if r["attrition"] == "Yes") == 5

    salaries = [int(r["salary"]) for r in hr_rows]
    assert sum(salaries) / len(salaries) == 66085
    assert hr_rows[6]["salary"] == "500000"
    assert hr_rows[98]["salary"] == "500000"
    assert hr_rows[149]["salary"] == "500000"

    with (tmp_path / "sales.csv").open(encoding="utf-8") as handle:
        sales_rows = list(csv.DictReader(handle))

    assert len(sales_rows) == 24
    assert sales_rows[0] == {"date": "2024-01-01", "revenue": "1000"}
    assert sales_rows[17] == {"date": "2025-06-01", "revenue": "5000"}
    assert sales_rows[23] == {"date": "2025-12-01", "revenue": "2150"}

    assert (tmp_path / "empty.csv").stat().st_size == 0
    assert (tmp_path / "header_only.csv").read_text(encoding="utf-8").splitlines() == [
        "id,name,value"
    ]
    assert (tmp_path / "fake.xlsx").read_text(encoding="utf-8").startswith("This is plain text")

    workbook = load_workbook(tmp_path / "multi_sheet.xlsx", read_only=True)
    assert workbook.sheetnames == ["Summary", "Orders"]
    workbook.close()

    with (tmp_path / "semicolon_cp1252.csv").open(encoding="cp1252", newline="") as handle:
        cp_rows = list(csv.reader(handle, delimiter=";"))
    assert cp_rows[1][0] == "München"
    assert "€1200" in cp_rows[1][2]

    expected_files = {
        "hr.csv",
        "sales.csv",
        "dirty.csv",
        "semicolon_cp1252.csv",
        "multi_sheet.xlsx",
        "empty.csv",
        "header_only.csv",
        "fake.xlsx",
        "injection.csv",
        "pii.csv",
    }
    assert expected_files.issubset({path.name for path in tmp_path.iterdir()})
