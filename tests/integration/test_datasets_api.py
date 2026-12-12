import zipfile
from io import BytesIO
from pathlib import Path

import duckdb
from fastapi.testclient import TestClient
from openpyxl import Workbook
from sqlalchemy import select

from app.config import Settings
from app.main import create_app
from app.storage.db import AnswerRecord, DatasetRecord, ReportRecord, make_session_factory

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _make_client(
    tmp_path: Path,
    *,
    api_key: str = "test-api-key",
    max_upload_mb: int = 25,
    max_rows: int = 200000,
    max_columns: int = 200,
) -> TestClient:
    settings = Settings(
        _env_file=None,
        api_key=api_key,
        data_dir=tmp_path / "data",
        max_upload_mb=max_upload_mb,
        max_rows=max_rows,
        max_columns=max_columns,
    )
    return TestClient(create_app(settings=settings))


def _headers(session_id: str = "sess-a", api_key: str = "test-api-key") -> dict[str, str]:
    return {"X-API-Key": api_key, "X-Session-ID": session_id}


def test_I01_load_hr_csv(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        hr_bytes = (FIXTURES_DIR / "hr.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["state"] == "ready"
        assert payload["rows"] == 200
        assert payload["cols"] == 4
        assert len(payload["preview"]) == 20

        dataset_id = payload["dataset_id"]
        detail = client.get(f"/api/v1/datasets/{dataset_id}", headers=_headers())
        assert detail.status_code == 200
        assert detail.json()["rows"] == 200

        duckdb_path = tmp_path / "data" / "duckdb" / f"{dataset_id}.duckdb"
        conn = duckdb.connect(str(duckdb_path), read_only=True)
        try:
            count = conn.execute("SELECT COUNT(*) FROM data").fetchone()
            assert count == (200,)
        finally:
            conn.close()

        raw_path = tmp_path / "data" / "uploads" / f"{dataset_id}.csv"
        assert raw_path.read_bytes() == hr_bytes


def test_I02_semicolon_cp1252_csv(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "semicolon_cp1252.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("semicolon_cp1252.csv", content, "text/csv")},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["rows"] == 3
        assert payload["cols"] == 4
        first_row = payload["preview"][0]
        assert first_row["city"] == "München"
        assert first_row["owner"] == "José García"
        assert first_row["revenue_label"] == 1200
        assert first_row["notes"] == "Café launch"


def test_I03_multi_sheet_xlsx(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "multi_sheet.xlsx").read_bytes()
        upload_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={
                "file": (
                    "multi_sheet.xlsx",
                    content,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert upload_resp.status_code == 200
        upload_data = upload_resp.json()
        assert upload_data["state"] == "awaiting_sheet"
        assert upload_data["sheets"] == ["Summary", "Orders"]
        assert upload_data["rows"] is None
        assert upload_data["cols"] is None
        assert upload_data["profile"] is None
        assert "Orders" in upload_data["sheet_previews"]
        assert upload_data["sheet_previews"]["Orders"]["rows"][0][3] == "₹450"

        dataset_id = upload_data["dataset_id"]
        sheet_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/sheet",
            headers=_headers(),
            json={"sheet": "Orders"},
        )
        assert sheet_resp.status_code == 200
        sheet_data = sheet_resp.json()
        assert sheet_data["state"] == "ready"
        assert sheet_data["sheet"] == "Orders"
        assert sheet_data["rows"] == 3
        assert sheet_data["cols"] == 4
        assert sheet_data["preview"][0]["currency_note"] == 450

        switch_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/sheet",
            headers=_headers(),
            json={"sheet": "Summary"},
        )
        assert switch_resp.status_code == 200
        assert switch_resp.json()["sheet"] == "Summary"
        assert switch_resp.json()["rows"] == 2
        assert switch_resp.json()["cols"] == 3


def test_I04_empty_csv(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "empty.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("empty.csv", content, "text/csv")},
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "EMPTY_FILE"


def test_I05_header_only_csv(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "header_only.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("header_only.csv", content, "text/csv")},
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "NO_DATA_ROWS"


def test_I06_fake_xlsx(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "fake.xlsx").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("fake.xlsx", content, "application/octet-stream")},
        )
        assert response.status_code == 415
        assert response.json()["error"]["code"] == "INVALID_FILE_SIGNATURE"


def test_I07_file_over_size_limit(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_upload_mb=1) as client:
        oversized = b"a,b\n" + (b"1,2\n" * 300000)
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("big.csv", oversized, "text/csv")},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_I08_too_many_rows_or_columns(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_rows=5, max_columns=10) as client:
        hr_bytes = (FIXTURES_DIR / "hr.csv").read_bytes()
        row_limit_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        assert row_limit_resp.status_code == 400
        assert row_limit_resp.json()["error"]["code"] == "TOO_MANY_ROWS"

    with _make_client(tmp_path, max_rows=500, max_columns=2) as client:
        hr_bytes = (FIXTURES_DIR / "hr.csv").read_bytes()
        col_limit_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        assert col_limit_resp.status_code == 400
        assert col_limit_resp.json()["error"]["code"] == "TOO_MANY_COLUMNS"


def test_I09_duplicate_headers(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "dirty.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("dirty.csv", content, "text/csv")},
        )
        assert response.status_code == 200
        payload = response.json()
        col_names = [col["name"] for col in payload["profile"]["columns"]]
        assert col_names[:2] == ["name", "name_2"]
        actions = [step["action"] for step in payload["cleaning_log"]]
        assert "normalize_headers" in actions


def test_I10_currency_and_percent_strings(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "dirty.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("dirty.csv", content, "text/csv")},
        )
        assert response.status_code == 200
        payload = response.json()
        cols_by_name = {col["name"]: col for col in payload["profile"]["columns"]}
        assert cols_by_name["amount"]["inferred_type"] == "float"
        assert cols_by_name["rate"]["inferred_type"] == "float"
        assert cols_by_name["units"]["inferred_type"] == "integer"
        assert payload["preview"][0]["amount"] == 1250.5
        assert payload["preview"][0]["rate"] == 12.5
        assert payload["preview"][0]["units"] == 1200
        logged_numeric_cols = {
            step["column"] for step in payload["cleaning_log"] if step["action"] == "parse_numeric"
        }
        assert {"amount", "rate", "units"}.issubset(logged_numeric_cols)


def test_I11_leading_zero_codes(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "dirty.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("dirty.csv", content, "text/csv")},
        )
        assert response.status_code == 200
        payload = response.json()
        cols_by_name = {col["name"]: col for col in payload["profile"]["columns"]}
        assert cols_by_name["code"]["inferred_type"] == "text"
        assert payload["preview"][0]["code"] == "00123"


def test_I12_ambiguous_dates(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "dirty.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("dirty.csv", content, "text/csv")},
        )
        assert response.status_code == 200
        payload = response.json()
        cols_by_name = {col["name"]: col for col in payload["profile"]["columns"]}
        assert cols_by_name["event_date"]["inferred_type"] == "text"
        assert any("ambiguous" in warning.lower() for warning in payload["warnings"])


def test_I13_duplicate_rows(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "dirty.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("dirty.csv", content, "text/csv")},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["rows"] == 7
        assert payload["profile"]["duplicate_rows"] == 1
        assert any("duplicate" in warning.lower() for warning in payload["warnings"])


def test_I14_path_traversal_filename(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        hr_bytes = (FIXTURES_DIR / "hr.csv").read_bytes()
        response = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("../../x.csv", hr_bytes, "text/csv")},
        )
        assert response.status_code == 200
        dataset_id = response.json()["dataset_id"]
        assert not (tmp_path / "x.csv").exists()
        assert not (tmp_path.parent / "x.csv").exists()
        assert (tmp_path / "data" / "uploads" / f"{dataset_id}.csv").exists()


def test_auth_401_missing_or_wrong_api_key_and_session(tmp_path: Path) -> None:
    with _make_client(tmp_path, api_key="secret-123") as client:
        hr_bytes = (FIXTURES_DIR / "hr.csv").read_bytes()

        missing_key = client.post(
            "/api/v1/datasets",
            headers={"X-Session-ID": "sess-a"},
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        assert missing_key.status_code == 401
        assert missing_key.json()["error"]["code"] == "INVALID_API_KEY"

        wrong_key = client.get(
            "/api/v1/datasets/abc123",
            headers=_headers(api_key="wrong-key"),
        )
        assert wrong_key.status_code == 401
        assert wrong_key.json()["error"]["code"] == "INVALID_API_KEY"

        missing_session = client.post(
            "/api/v1/datasets",
            headers={"X-API-Key": "secret-123"},
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        assert missing_session.status_code == 401
        assert missing_session.json()["error"]["code"] == "MISSING_SESSION"


def test_cross_session_access_returns_404(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "multi_sheet.xlsx").read_bytes()
        upload = client.post(
            "/api/v1/datasets",
            headers=_headers(session_id="session-a"),
            files={"file": ("multi_sheet.xlsx", content, "application/octet-stream")},
        )
        assert upload.status_code == 200
        dataset_id = upload.json()["dataset_id"]

        get_other = client.get(
            f"/api/v1/datasets/{dataset_id}",
            headers=_headers(session_id="session-b"),
        )
        assert get_other.status_code == 404

        sheet_other = client.post(
            f"/api/v1/datasets/{dataset_id}/sheet",
            headers=_headers(session_id="session-b"),
            json={"sheet": "Summary"},
        )
        assert sheet_other.status_code == 404

        delete_other = client.delete(
            f"/api/v1/datasets/{dataset_id}",
            headers=_headers(session_id="session-b"),
        )
        assert delete_other.status_code == 404

        delete_owner = client.delete(
            f"/api/v1/datasets/{dataset_id}",
            headers=_headers(session_id="session-a"),
        )
        assert delete_owner.status_code == 200
        assert delete_owner.json() == {"deleted": True, "dataset_id": dataset_id}
        assert not (tmp_path / "data" / "uploads" / f"{dataset_id}.xlsx").exists()

        after_delete = client.get(
            f"/api/v1/datasets/{dataset_id}",
            headers=_headers(session_id="session-a"),
        )
        assert after_delete.status_code == 404


def test_single_sheet_xlsx_processes_immediately(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Metrics"
    sheet.append(["item", "price"])
    sheet.append(["Widget", 100])
    sheet.append(["Gadget", 250])
    xlsx_path = tmp_path / "single.xlsx"
    workbook.save(xlsx_path)

    with _make_client(tmp_path) as client:
        resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("single.xlsx", xlsx_path.read_bytes(), "application/octet-stream")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["state"] == "ready"
        assert data["sheet"] == "Metrics"
        assert data["rows"] == 2
        assert data["cols"] == 2


def test_delete_dataset_removes_files_duckdb_db_rows_and_second_delete_returns_404(
    tmp_path: Path,
) -> None:
    with _make_client(tmp_path) as client:
        hr_bytes = (FIXTURES_DIR / "hr.csv").read_bytes()
        upload_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        assert upload_resp.status_code == 200
        dataset_id = upload_resp.json()["dataset_id"]

        raw_path = tmp_path / "data" / "uploads" / f"{dataset_id}.csv"
        duckdb_path = tmp_path / "data" / "duckdb" / f"{dataset_id}.duckdb"
        reports_dir = tmp_path / "data" / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_file = reports_dir / f"{dataset_id}.pdf"
        report_file.write_bytes(b"%PDF-1.4 dummy")

        session_factory = make_session_factory(client.app.state.db_engine)
        with session_factory() as db_session:
            db_session.add(
                AnswerRecord(
                    id="ans-1",
                    dataset_id=dataset_id,
                    conversation_id="conv-1",
                    question="How many rows?",
                    response_json="{}",
                    trace_json="{}",
                )
            )
            db_session.add(
                ReportRecord(
                    id="rep-1",
                    dataset_id=dataset_id,
                    path=str(report_file),
                )
            )
            db_session.commit()

        assert raw_path.exists()
        assert duckdb_path.exists()
        assert report_file.exists()

        first_delete = client.delete(f"/api/v1/datasets/{dataset_id}", headers=_headers())
        assert first_delete.status_code == 200
        assert first_delete.json() == {"deleted": True, "dataset_id": dataset_id}

        assert not raw_path.exists()
        assert not duckdb_path.exists()
        assert not report_file.exists()

        with session_factory() as db_session:
            assert (
                db_session.scalar(select(DatasetRecord).where(DatasetRecord.id == dataset_id))
                is None
            )
            assert (
                db_session.scalars(
                    select(AnswerRecord).where(AnswerRecord.dataset_id == dataset_id)
                ).all()
                == []
            )
            assert (
                db_session.scalars(
                    select(ReportRecord).where(ReportRecord.dataset_id == dataset_id)
                ).all()
                == []
            )

        second_delete = client.delete(f"/api/v1/datasets/{dataset_id}", headers=_headers())
        assert second_delete.status_code == 404
        assert second_delete.json()["error"]["code"] == "DATASET_NOT_FOUND"


def test_selecting_different_sheet_deletes_old_answers_and_reports(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        content = (FIXTURES_DIR / "multi_sheet.xlsx").read_bytes()
        upload_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("multi_sheet.xlsx", content, "application/octet-stream")},
        )
        assert upload_resp.status_code == 200
        dataset_id = upload_resp.json()["dataset_id"]

        first_sheet = client.post(
            f"/api/v1/datasets/{dataset_id}/sheet",
            headers=_headers(),
            json={"sheet": "Orders"},
        )
        assert first_sheet.status_code == 200

        reports_dir = tmp_path / "data" / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        old_report_file = reports_dir / "old_report.pdf"
        old_report_file.write_bytes(b"%PDF-1.4 old")

        session_factory = make_session_factory(client.app.state.db_engine)
        with session_factory() as db_session:
            db_session.add(
                AnswerRecord(
                    id="ans-old",
                    dataset_id=dataset_id,
                    conversation_id="conv-old",
                    question="Total orders?",
                    response_json="{}",
                    trace_json="{}",
                )
            )
            db_session.add(
                ReportRecord(
                    id="rep-old",
                    dataset_id=dataset_id,
                    path=str(old_report_file),
                )
            )
            db_session.commit()

        second_sheet = client.post(
            f"/api/v1/datasets/{dataset_id}/sheet",
            headers=_headers(),
            json={"sheet": "Summary"},
        )
        assert second_sheet.status_code == 200
        assert second_sheet.json()["sheet"] == "Summary"

        assert not old_report_file.exists()
        with session_factory() as db_session:
            assert (
                db_session.scalars(
                    select(AnswerRecord).where(AnswerRecord.dataset_id == dataset_id)
                ).all()
                == []
            )
            assert (
                db_session.scalars(
                    select(ReportRecord).where(ReportRecord.dataset_id == dataset_id)
                ).all()
                == []
            )


def test_loader_security_branches_encrypted_corrupt_oversized_and_signature_mismatch(
    tmp_path: Path,
) -> None:
    with _make_client(tmp_path) as client:
        encrypted_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={
                "file": (
                    "encrypted.xlsx",
                    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1encrypted-payload",
                    "application/octet-stream",
                )
            },
        )
        assert encrypted_resp.status_code == 400
        assert encrypted_resp.json()["error"]["code"] == "ENCRYPTED_WORKBOOK"

        corrupt_zip_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={
                "file": (
                    "corrupt.xlsx",
                    b"PK\x03\x04corrupted-zip-body",
                    "application/octet-stream",
                )
            },
        )
        assert corrupt_zip_resp.status_code == 415
        assert corrupt_zip_resp.json()["error"]["code"] == "INVALID_FILE_SIGNATURE"

        non_xlsx_zip = BytesIO()
        with zipfile.ZipFile(non_xlsx_zip, "w") as archive:
            archive.writestr("readme.txt", "plain archive")
        mismatch_xlsx_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={
                "file": (
                    "wrong.xlsx",
                    non_xlsx_zip.getvalue(),
                    "application/octet-stream",
                )
            },
        )
        assert mismatch_xlsx_resp.status_code == 415
        assert mismatch_xlsx_resp.json()["error"]["code"] == "INVALID_FILE_SIGNATURE"

        csv_binary_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={
                "file": (
                    "spoofed.csv",
                    b"%PDF-1.4 binary payload",
                    "text/csv",
                )
            },
        )
        assert csv_binary_resp.status_code == 415
        assert csv_binary_resp.json()["error"]["code"] == "INVALID_FILE_SIGNATURE"

        oversized_xlsx = BytesIO()
        with zipfile.ZipFile(oversized_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("xl/workbook.xml", "<workbook/>")
            archive.writestr("xl/media/huge.bin", b"0" * (101 * 1024 * 1024))
        oversized_resp = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={
                "file": (
                    "zipbomb.xlsx",
                    oversized_xlsx.getvalue(),
                    "application/octet-stream",
                )
            },
        )
        assert oversized_resp.status_code == 400
        assert oversized_resp.json()["error"]["code"] == "XLSX_SIZE_LIMIT"
