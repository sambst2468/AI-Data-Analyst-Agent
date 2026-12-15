import io
import re
import shutil
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.api.rate_limit import SlidingWindowRateLimiter
from app.config import Settings
from app.llm.fake import FakeLLM
from app.main import create_app
from app.reports.generator import build_pdf_report
from app.schemas.analytics import InsightDraft, InsightList
from app.schemas.answer import AnswerHistoryItem, AnswerResponse
from app.schemas.dataset import CleaningMetadata, CleaningStep, ColumnProfile, DatasetProfile
from app.schemas.plan import AnalysisPlan, ChartSpec
from app.storage.db import create_sqlite_engine
from app.storage.files import (
    get_duckdb_path,
    get_metadata_db_path,
    get_raw_upload_path,
    get_report_path,
)
from app.storage.repository import DatasetRepository
from app.storage.retention import cleanup_expired_datasets

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _headers(session_id: str = "sess-a", api_key: str = "test-key") -> dict[str, str]:
    headers = {"X-Session-ID": session_id}
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def _build_app(
    tmp_path: Path,
    fake_llm: FakeLLM | None = None,
    *,
    retention_hours: int = 24,
) -> Any:
    settings = Settings(
        _env_file=None,
        api_key="test-key",
        data_dir=tmp_path / "data",
        llm_provider="fake",
        llm_model="fake-model",
        retention_hours=retention_hours,
    )
    application = create_app(settings=settings)
    if fake_llm is not None:
        application.state.llm_provider = fake_llm
    return application


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def test_R01_upload_ask_report_download(tmp_path: Path) -> None:
    question = "Which department has the highest attrition rate?"
    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(
                intent="query",
                engine="sql",
                code=(
                    "SELECT department, "
                    "COUNT(*) AS headcount, "
                    "SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) AS leavers, "
                    "ROUND(AVG(CASE WHEN attrition = 'Yes' THEN 1.0 ELSE 0.0 END), 4) "
                    "AS attrition_rate "
                    "FROM data GROUP BY department ORDER BY attrition_rate DESC"
                ),
                chart=ChartSpec(
                    type="bar",
                    x="department",
                    y="attrition_rate",
                    title="Attrition Rate by Department",
                ),
                assumptions=["Attrition rate = leavers / headcount"],
            )
        ],
        insight_responses=[
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="{f1_label} leads at {f1}.",
                        fact_ids=["f1"],
                    )
                ]
            )
        ],
    )
    app = _build_app(tmp_path, fake_llm)
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        assert up.status_code == 200
        dataset_id = up.json()["dataset_id"]

        ask_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": question},
        )
        assert ask_resp.status_code == 200
        ask_data = ask_resp.json()
        assert ask_data["status"] == "ok"
        assert "30.0%" in ask_data["text"]

        rep_resp = client.post(
            "/api/v1/reports",
            headers=_headers(),
            json={
                "dataset_id": dataset_id,
                "answer_ids": [ask_data["answer_id"]],
                "title": "HR Attrition Report",
            },
        )
        assert rep_resp.status_code == 200
        rep_body = rep_resp.json()
        assert rep_body["answer_count"] == 1
        assert rep_body["download_url"] == f"/api/v1/reports/{rep_body['report_id']}"

        dl_resp = client.get(rep_body["download_url"], headers=_headers())
        assert dl_resp.status_code == 200
        assert dl_resp.headers["content-type"].startswith("application/pdf")
        assert dl_resp.content.startswith(b"%PDF-")

        extracted = _extract_pdf_text(dl_resp.content)
        assert "HR Attrition Report" in extracted
        assert question in extracted
        assert "30.0%" in extracted
        assert "Dataset Summary" in extracted
        assert "Data Quality Notes" in extracted
        assert "Limitations" in extracted


def test_R02_report_with_rupee_long_names_and_script_markup(tmp_path: Path) -> None:
    long_dept = "Department_" + ("ExtremelyLongDivisionLabel_" * 5) + "End"
    csv_lines = ["department_name,amount_inr,notes"]
    for i in range(1, 26):
        dept = long_dept if i == 1 else f"Team_{i}"
        note = "<script>alert(1)</script> & <b>bold</b>" if i == 1 else f"Note_{i}"
        amount = 999999 if i == 1 else 500000 + i
        csv_lines.append(f'"{dept}",₹{amount},"{note}"')
    csv_bytes = ("\n".join(csv_lines) + "\n").encode("utf-8")

    question = "Show teams with ₹ revenue and <script>alert(1)</script> & <b>markup</b>"
    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(
                intent="query",
                engine="sql",
                code="SELECT department_name, amount_inr, notes FROM data ORDER BY amount_inr DESC",
                chart=ChartSpec(
                    type="bar",
                    x="department_name",
                    y="amount_inr",
                    title="Revenue ₹ by <script>Team</script>",
                ),
                assumptions=["Values include ₹ symbol & <b>markup</b> text"],
            ),
            AnalysisPlan(
                intent="query",
                engine="sql",
                code="SELECT department_name, amount_inr FROM data LIMIT 5",
                chart=ChartSpec(
                    type="bar",
                    x="department_name",
                    y="amount_inr",
                    title="Fallback Chart Test",
                ),
            ),
        ],
        insight_responses=[
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="Top observation references {f1_label} at {f1}.",
                        fact_ids=["f1"],
                    )
                ]
            ),
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="Top observation references {f1_label} at {f1}.",
                        fact_ids=["f1"],
                    )
                ]
            ),
        ],
    )
    app = _build_app(tmp_path, fake_llm)
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("unicode_xss.csv", csv_bytes, "text/csv")},
        )
        assert up.status_code == 200
        dataset_id = up.json()["dataset_id"]

        ask_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": question},
        )
        assert ask_resp.status_code == 200
        answer_id = ask_resp.json()["answer_id"]

        rep_resp = client.post(
            "/api/v1/reports",
            headers=_headers(),
            json={
                "dataset_id": dataset_id,
                "answer_ids": [answer_id],
                "title": "Unicode ₹ & <script>Safety</script> Report",
            },
        )
        assert rep_resp.status_code == 200
        dl_resp = client.get(rep_resp.json()["download_url"], headers=_headers())
        assert dl_resp.status_code == 200
        extracted = _extract_pdf_text(dl_resp.content)
        assert "₹" in extracted
        assert "<script>alert(1)</script>" in extracted
        assert "<b>bold</b>" in extracted
        assert "<script>Safety</script>" in extracted
        assert "Showing first 20 of 25 rows." in extracted
        assert "ExtremelyLongDivisionLabel_" in extracted

        ask2 = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Show top 5 amounts"},
        )
        assert ask2.status_code == 200

        def _broken_chrome(_chart: dict[str, Any]) -> bytes:
            raise RuntimeError("Chrome executable not found")

        app.state.chart_renderer = _broken_chrome
        fallback_rep = client.post(
            "/api/v1/reports",
            headers=_headers(),
            json={
                "dataset_id": dataset_id,
                "answer_ids": [ask2.json()["answer_id"]],
                "title": "No Chrome Fallback Report",
            },
        )
        assert fallback_rep.status_code == 200
        fallback_dl = client.get(fallback_rep.json()["download_url"], headers=_headers())
        assert fallback_dl.status_code == 200
        fallback_text = _extract_pdf_text(fallback_dl.content)
        assert "Chart unavailable" in fallback_text
        assert "999,999" in fallback_text


def test_R03_session_b_reads_session_a_dataset_and_report_returns_404(tmp_path: Path) -> None:
    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(
                intent="query",
                engine="sql",
                code="SELECT COUNT(*) AS total_rows FROM data",
            )
        ],
        insight_responses=[InsightList(insights=[])],
    )
    app = _build_app(tmp_path, fake_llm)
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=_headers("session-a"),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        dataset_id = up.json()["dataset_id"]

        ask_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers("session-a"),
            json={"question": "How many employees?"},
        )
        assert ask_resp.status_code == 200
        answer_id = ask_resp.json()["answer_id"]

        rep = client.post(
            "/api/v1/reports",
            headers=_headers("session-a"),
            json={
                "dataset_id": dataset_id,
                "answer_ids": [answer_id],
                "title": "Session A Private Report",
            },
        )
        assert rep.status_code == 200
        report_id = rep.json()["report_id"]

        assert (
            client.get(f"/api/v1/datasets/{dataset_id}", headers=_headers("session-b")).status_code
            == 404
        )
        assert (
            client.get(
                f"/api/v1/datasets/{dataset_id}/answers",
                headers=_headers("session-b"),
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/v1/datasets/{dataset_id}/ask",
                headers=_headers("session-b"),
                json={"question": "How many employees?"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/v1/reports",
                headers=_headers("session-b"),
                json={
                    "dataset_id": dataset_id,
                    "answer_ids": [answer_id],
                    "title": "Cross session attempt",
                },
            ).status_code
            == 404
        )
        assert (
            client.get(f"/api/v1/reports/{report_id}", headers=_headers("session-b")).status_code
            == 404
        )


def test_R04_missing_or_wrong_api_key_returns_401(tmp_path: Path) -> None:
    app = _build_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200

        for req_headers in (
            {"X-Session-ID": "sess-a"},
            {"X-API-Key": "wrong-key", "X-Session-ID": "sess-a"},
        ):
            assert (
                client.post(
                    "/api/v1/datasets",
                    headers=req_headers,
                    files={"file": ("hr.csv", b"a,b\n1,2\n", "text/csv")},
                ).status_code
                == 401
            )
            assert (
                client.post(
                    "/api/v1/reports",
                    headers=req_headers,
                    json={"dataset_id": "abc", "answer_ids": ["1"], "title": "T"},
                ).status_code
                == 401
            )
            assert client.get("/api/v1/reports/missing", headers=req_headers).status_code == 401


def test_R05_21st_question_within_minute_returns_429(tmp_path: Path) -> None:
    plans = [
        AnalysisPlan(intent="query", engine="sql", code="SELECT COUNT(*) AS row_count FROM data")
        for _ in range(25)
    ]
    insights = [InsightList(insights=[]) for _ in range(25)]
    fake_llm = FakeLLM(structured_responses=plans, insight_responses=insights)

    app = _build_app(tmp_path, fake_llm)
    current_clock = [1000.0]
    app.state.rate_limiter = SlidingWindowRateLimiter(
        limit=20,
        window_s=60.0,
        clock=lambda: current_clock[0],
    )

    with TestClient(app) as client:
        up_a = client.post(
            "/api/v1/datasets",
            headers=_headers("session-a"),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        ds_a = up_a.json()["dataset_id"]

        up_b = client.post(
            "/api/v1/datasets",
            headers=_headers("session-b"),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        ds_b = up_b.json()["dataset_id"]

        for _ in range(20):
            resp = client.post(
                f"/api/v1/datasets/{ds_a}/ask",
                headers=_headers("session-a"),
                json={"question": "How many rows?"},
            )
            assert resp.status_code == 200

        current_clock[0] = 1059.0
        blocked = client.post(
            f"/api/v1/datasets/{ds_a}/ask",
            headers=_headers("session-a"),
            json={"question": "21st question"},
        )
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"

        assert (
            client.get(f"/api/v1/datasets/{ds_a}", headers=_headers("session-a")).status_code == 200
        )
        assert (
            client.post(
                f"/api/v1/datasets/{ds_a}/anomalies",
                headers=_headers("session-a"),
                json={"method": "iqr"},
            ).status_code
            == 200
        )

        other_session = client.post(
            f"/api/v1/datasets/{ds_b}/ask",
            headers=_headers("session-b"),
            json={"question": "Session B question"},
        )
        assert other_session.status_code == 200

        current_clock[0] = 1061.0
        recovered = client.post(
            f"/api/v1/datasets/{ds_a}/ask",
            headers=_headers("session-a"),
            json={"question": "Allowed after window expires"},
        )
        assert recovered.status_code == 200


def test_R06_delete_dataset_removes_files_and_rows(tmp_path: Path) -> None:
    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(intent="query", engine="sql", code="SELECT COUNT(*) AS n FROM data")
        ],
        insight_responses=[InsightList(insights=[])],
    )
    app = _build_app(tmp_path, fake_llm)
    data_dir = tmp_path / "data"
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        dataset_id = up.json()["dataset_id"]

        ask_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Row count?"},
        )
        answer_id = ask_resp.json()["answer_id"]
        rep_resp = client.post(
            "/api/v1/reports",
            headers=_headers(),
            json={
                "dataset_id": dataset_id,
                "answer_ids": [answer_id],
                "title": "To Delete",
            },
        )
        report_id = rep_resp.json()["report_id"]

        upload_path = get_raw_upload_path(data_dir, dataset_id, ".csv")
        duckdb_path = get_duckdb_path(data_dir, dataset_id)
        report_path = get_report_path(data_dir, report_id)
        assert upload_path.exists()
        assert duckdb_path.exists()
        assert report_path.exists()

        deleted = client.delete(f"/api/v1/datasets/{dataset_id}", headers=_headers())
        assert deleted.status_code == 200
        assert not upload_path.exists()
        assert not duckdb_path.exists()
        assert not report_path.exists()
        assert client.get(f"/api/v1/reports/{report_id}", headers=_headers()).status_code == 404
        assert (
            client.delete(f"/api/v1/datasets/{dataset_id}", headers=_headers()).status_code == 404
        )

    with sqlite3.connect(get_metadata_db_path(data_dir)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 0


def test_R07_expired_data_cleanup(tmp_path: Path) -> None:
    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(intent="query", engine="sql", code="SELECT COUNT(*) AS n FROM data")
        ],
        insight_responses=[InsightList(insights=[])],
    )
    app1 = _build_app(tmp_path, fake_llm, retention_hours=24)
    data_dir = tmp_path / "data"

    with TestClient(app1) as client1:
        up_expired = client1.post(
            "/api/v1/datasets",
            headers=_headers("sess-a"),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        expired_id = up_expired.json()["dataset_id"]
        ask_resp = client1.post(
            f"/api/v1/datasets/{expired_id}/ask",
            headers=_headers("sess-a"),
            json={"question": "How many?"},
        )
        rep_resp = client1.post(
            "/api/v1/reports",
            headers=_headers("sess-a"),
            json={
                "dataset_id": expired_id,
                "answer_ids": [ask_resp.json()["answer_id"]],
                "title": "Expired Report",
            },
        )
        expired_report_id = rep_resp.json()["report_id"]

    expired_upload = get_raw_upload_path(data_dir, expired_id, ".csv")
    expired_duckdb = get_duckdb_path(data_dir, expired_id)
    expired_pdf = get_report_path(data_dir, expired_report_id)
    assert expired_upload.exists()
    assert expired_duckdb.exists()
    assert expired_pdf.exists()

    future_now = datetime.now(UTC) + timedelta(hours=25)
    app2 = _build_app(tmp_path, retention_hours=24)
    app2.state.retention_clock = lambda: future_now
    with TestClient(app2) as client2:
        assert (
            client2.get(f"/api/v1/datasets/{expired_id}", headers=_headers("sess-a")).status_code
            == 404
        )
        assert (
            client2.get(
                f"/api/v1/reports/{expired_report_id}", headers=_headers("sess-a")
            ).status_code
            == 404
        )

        up_fresh = client2.post(
            "/api/v1/datasets",
            headers=_headers("sess-a"),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        fresh_id = up_fresh.json()["dataset_id"]

    assert not expired_upload.exists()
    assert not expired_duckdb.exists()
    assert not expired_pdf.exists()

    periodic_clock = [datetime.now(UTC)]
    app3 = _build_app(tmp_path, retention_hours=24)
    app3.state.retention_clock = lambda: periodic_clock[0]
    app3.state.retention_interval_s = 0.05
    with TestClient(app3) as client3:
        assert (
            client3.get(f"/api/v1/datasets/{fresh_id}", headers=_headers("sess-a")).status_code
            == 200
        )
        periodic_clock[0] = datetime.now(UTC) + timedelta(hours=25)
        expired_status = 200
        for _ in range(20):
            time.sleep(0.05)
            expired_status = client3.get(
                f"/api/v1/datasets/{fresh_id}", headers=_headers("sess-a")
            ).status_code
            if expired_status == 404:
                break
        assert expired_status == 404

    check_engine = create_sqlite_engine(get_metadata_db_path(data_dir))
    try:
        assert (
            cleanup_expired_datasets(
                DatasetRepository(check_engine),
                data_dir,
                retention_hours=24,
                now_fn=lambda: datetime.now(UTC) + timedelta(hours=30),
            )
            == 0
        )
    finally:
        check_engine.dispose()


def _find_chrome_binary() -> bool:
    for candidate in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if shutil.which(candidate):
            return True
    known_paths = (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    )
    if any(path.exists() for path in known_paths):
        return True
    try:
        from choreographer.browsers.chromium import ChromiumBrowser

        return bool(ChromiumBrowser.find_browser())
    except Exception:
        return False


def test_pdf_embeds_real_chart_image_via_kaleido(tmp_path: Path) -> None:
    if not _find_chrome_binary():
        pytest.skip("Chrome/Chromium binary not available for Kaleido chart rendering.")

    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(
                intent="query",
                engine="sql",
                code=(
                    "SELECT department, "
                    "ROUND(AVG(CASE WHEN attrition = 'Yes' THEN 1.0 ELSE 0.0 END), 4) "
                    "AS attrition_rate "
                    "FROM data GROUP BY department ORDER BY attrition_rate DESC"
                ),
                chart=ChartSpec(
                    type="bar",
                    x="department",
                    y="attrition_rate",
                    title="Attrition by Department",
                ),
            )
        ],
        insight_responses=[InsightList(insights=[])],
    )
    app = _build_app(tmp_path, fake_llm)
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        dataset_id = up.json()["dataset_id"]
        ask_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Which department has the highest attrition rate?"},
        )
        assert ask_resp.status_code == 200
        assert ask_resp.json()["chart"] is not None

        rep_resp = client.post(
            "/api/v1/reports",
            headers=_headers(),
            json={
                "dataset_id": dataset_id,
                "answer_ids": [ask_resp.json()["answer_id"]],
                "title": "Real Chart Image Verification",
            },
        )
        assert rep_resp.status_code == 200
        dl_resp = client.get(rep_resp.json()["download_url"], headers=_headers())
        assert dl_resp.status_code == 200

        reader = PdfReader(io.BytesIO(dl_resp.content))
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        total_images = sum(len(page.images) for page in reader.pages)
        assert "Chart unavailable" not in extracted
        assert total_images >= 1
        assert any(len(img.data) > 1000 for page in reader.pages for img in page.images)


def test_make_sample_report_generates_pdf(tmp_path: Path) -> None:
    from scripts.make_sample_report import make_sample_report

    out_pdf = make_sample_report(output_path=tmp_path / "sample_report.pdf")
    assert out_pdf.exists()
    pdf_bytes = out_pdf.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    extracted = _extract_pdf_text(pdf_bytes)
    assert "30.0%" in extracted
    assert "500,000" in extracted
    assert "500000.0" not in extracted
    assert "Employee Attrition" in extracted or "attrition" in extracted.lower()
    assert "39,375 to 80,375" in extracted

    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        assert f"Page {page_idx}" in page_text
        _assert_page_has_no_trailing_heading_or_label(page_text, page_idx)


def test_pdf_formats_rates_thousands_anomaly_table_and_margins(tmp_path: Path) -> None:
    from app.reports.generator import _compute_col_widths

    widths = _compute_col_widths(
        ["department_name", "attrition_rate", "salary"],
        [["VeryLongDepartmentNameHere_XYZ", "30.0%", "500,000"]],
        usable_width=480.0,
    )
    assert len(widths) == 3
    assert sum(widths) == pytest.approx(480.0)

    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(
                intent="query",
                engine="sql",
                code=(
                    "SELECT department, "
                    "ROUND(AVG(CASE WHEN attrition = 'Yes' THEN 1.0 ELSE 0.0 END), 4) "
                    "AS attrition_rate "
                    "FROM data GROUP BY department ORDER BY attrition_rate DESC"
                ),
            ),
            AnalysisPlan(intent="anomaly", columns=["salary"]),
        ],
        insight_responses=[InsightList(insights=[]), InsightList(insights=[])],
    )
    app = _build_app(tmp_path, fake_llm)
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        dataset_id = up.json()["dataset_id"]
        q1 = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition rate by department?"},
        )
        q2 = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Find unusual salaries"},
        )
        rep = client.post(
            "/api/v1/reports",
            headers=_headers(),
            json={
                "dataset_id": dataset_id,
                "answer_ids": [q1.json()["answer_id"], q2.json()["answer_id"]],
                "title": "Formatting Verification Report",
            },
        )
        dl = client.get(rep.json()["download_url"], headers=_headers())
        assert dl.status_code == 200
        pdf_reader = PdfReader(io.BytesIO(dl.content))
        full_text = " ".join((p.extract_text() or "") for p in pdf_reader.pages)
        normalized_text = " ".join(full_text.split())
        assert "Sales 30.0%" in normalized_text
        assert "0.3 " not in normalized_text
        assert (
            "3 unusual values in salary, outside the usual range of 39,375 to 80,375: "
            "E007, E099 and E150 (each 500,000)."
        ) in normalized_text
        assert "Normal IQR bounds for salary: 39,375 to 80,375" in normalized_text
        assert "The normal salary lower bound is 39,375." in normalized_text
        assert "E007 7 500,000" in normalized_text
        assert "Unusual value (" not in normalized_text
        for idx, page in enumerate(pdf_reader.pages, start=1):
            assert f"Page {idx}" in (page.extract_text() or "")


_FORBIDDEN_TRAILING_EXACT = {
    "Dataset Summary",
    "Data Quality Notes",
    "Analysis Results",
    "Limitations",
    "Assumptions:",
    "Insights:",
    "Query (SQL):",
    "Query (PANDAS):",
    "Query (QUERY):",
}
_FORBIDDEN_TRAILING_PREFIXES = (
    "Query (",
    "Normal IQR bounds",
    "Normal IQR range",
)


def _page_non_footer_lines(page_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in page_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or re.fullmatch(r"Page \d+", stripped):
            continue
        lines.append(stripped)
    return lines


def _assert_page_has_no_trailing_heading_or_label(page_text: str, page_number: int) -> None:
    lines = _page_non_footer_lines(page_text)
    assert lines, f"Page {page_number} has no body lines"
    last_line = lines[-1]
    assert last_line not in _FORBIDDEN_TRAILING_EXACT, (
        f"Page {page_number} ends with stranded label/heading: {last_line!r}"
    )
    assert not any(last_line.startswith(prefix) for prefix in _FORBIDDEN_TRAILING_PREFIXES), (
        f"Page {page_number} ends with stranded label prefix: {last_line!r}"
    )
    assert not re.fullmatch(r"Q\d+:.*", last_line), (
        f"Page {page_number} ends with stranded question heading: {last_line!r}"
    )


def _sample_profile_and_cleaning() -> tuple[DatasetProfile, CleaningMetadata]:
    profile = DatasetProfile(
        rows=500,
        cols=3,
        duplicate_rows=0,
        columns=[
            ColumnProfile(
                name="department",
                original_name="department",
                inferred_type="text",
                null_count=0,
                unique_count=4,
            ),
            ColumnProfile(
                name="salary",
                original_name="salary",
                inferred_type="integer",
                null_count=0,
                unique_count=450,
            ),
            ColumnProfile(
                name="attrition_rate",
                original_name="attrition_rate",
                inferred_type="float",
                null_count=0,
                unique_count=4,
            ),
        ],
    )
    cleaning = CleaningMetadata(
        steps=[
            CleaningStep(
                action="normalized_header",
                column="department",
                details="Normalized header whitespace and casing.",
            ),
            CleaningStep(
                action="parsed_currency",
                column="salary",
                details="Parsed integer salary values.",
            ),
        ],
        warnings=["Sample note covering long dataset cleaning description."],
    )
    return profile, cleaning


def test_pdf_layout_no_orphaned_headings_or_labels_on_multipage_report(tmp_path: Path) -> None:
    profile, cleaning = _sample_profile_and_cleaning()
    long_code = "\n".join(
        [
            "SELECT",
            "    department,",
            "    COUNT(*) AS headcount,",
            "    AVG(salary) AS average_salary,",
            "    ROUND(AVG(attrition_rate), 4) AS attrition_rate",
            "FROM data",
            "WHERE salary > 0",
        ]
        + [f"    AND salary != {100000 + offset}" for offset in range(25)]
        + ["GROUP BY department", "ORDER BY attrition_rate DESC"]
    )
    long_rows = [
        [f"Dept_{idx:02d}", 50000 + idx * 1000, 0.05 + (idx % 4) * 0.05] for idx in range(20)
    ]
    answers: list[AnswerHistoryItem] = []
    for q_idx in range(1, 5):
        answers.append(
            AnswerHistoryItem(
                answer_id=f"ans-{q_idx}",
                conversation_id="conv-layout",
                question=f"Long multi-page analysis question number {q_idx}?",
                created_at="2026-12-15T10:00:00+00:00",
                response=AnswerResponse(
                    answer_id=f"ans-{q_idx}",
                    conversation_id="conv-layout",
                    status="ok",
                    text="\n".join(
                        f"Finding line {line_no} for question {q_idx}: Sales has 30.0% attrition."
                        for line_no in range(1, 14)
                    ),
                    engine="sql",
                    code=long_code,
                    columns=["department", "salary", "attrition_rate"],
                    rows=long_rows,
                    assumptions=[
                        f"Assumption {a_idx}: validated against cleaned rows."
                        for a_idx in range(1, 5)
                    ],
                    insights=[
                        {"type": "observation", "text": f"Insight {i_idx} for question {q_idx}."}
                        for i_idx in range(1, 5)
                    ],
                ),
            )
        )

    out_pdf = build_pdf_report(
        output_path=tmp_path / "multipage_layout.pdf",
        title="Multi-Page Layout Verification Report",
        dataset_name="hr.csv",
        sheet_name=None,
        profile=profile,
        cleaning_metadata=cleaning,
        answers=answers,
    )
    reader = PdfReader(io.BytesIO(out_pdf.read_bytes()))
    assert len(reader.pages) >= 4
    for page_idx, page in enumerate(reader.pages, start=1):
        _assert_page_has_no_trailing_heading_or_label(page.extract_text() or "", page_idx)


def test_pdf_cond_page_break_moves_label_with_content_at_page_boundary(tmp_path: Path) -> None:
    profile, cleaning = _sample_profile_and_cleaning()
    sql_query = "\n".join(
        [
            "SELECT department, COUNT(*) AS headcount,",
            "       ROUND(AVG(attrition_rate), 4) AS attrition_rate",
            "FROM data",
            "GROUP BY department",
            "ORDER BY attrition_rate DESC",
        ]
    )
    saw_query_on_page_1 = False
    saw_query_pushed_to_page_2 = False

    for line_count in range(18, 42):
        preceding_lines = "\n".join(
            f"Detailed observation line {i}: metrics match verified baseline."
            for i in range(1, line_count + 1)
        )
        answer = AnswerHistoryItem(
            answer_id=f"boundary-{line_count}",
            conversation_id="conv-boundary",
            question="Does the SQL label stay attached across a page boundary?",
            created_at="2026-12-15T10:00:00+00:00",
            response=AnswerResponse(
                answer_id=f"boundary-{line_count}",
                conversation_id="conv-boundary",
                status="ok",
                text=preceding_lines,
                engine="sql",
                code=sql_query,
                assumptions=[
                    "Attrition rate = leavers / headcount",
                    "Results filtered strictly by read-only SQL query.",
                ],
                insights=[{"type": "observation", "text": "Sales leads at 30.0%."}],
            ),
        )
        out_pdf = build_pdf_report(
            output_path=tmp_path / f"boundary_{line_count}.pdf",
            title="Boundary CondPageBreak Report",
            dataset_name="hr.csv",
            sheet_name=None,
            profile=profile,
            cleaning_metadata=cleaning,
            answers=[answer],
        )
        reader = PdfReader(io.BytesIO(out_pdf.read_bytes()))
        for page_idx, page in enumerate(reader.pages, start=1):
            _assert_page_has_no_trailing_heading_or_label(page.extract_text() or "", page_idx)

        page1_lines = _page_non_footer_lines(reader.pages[0].extract_text() or "")
        if "Query (SQL):" in page1_lines:
            saw_query_on_page_1 = True
        elif len(reader.pages) >= 2:
            page2_lines = _page_non_footer_lines(reader.pages[1].extract_text() or "")
            if "Query (SQL):" in page2_lines:
                assert any("SELECT department" in line for line in page2_lines)
                saw_query_pushed_to_page_2 = True

    assert saw_query_on_page_1
    assert saw_query_pushed_to_page_2
