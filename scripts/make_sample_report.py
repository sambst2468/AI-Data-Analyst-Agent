import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.analytics import InsightDraft, InsightList
from app.schemas.plan import AnalysisPlan, ChartSpec

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_FIXTURES_DIR = _PROJECT_ROOT / "tests" / "fixtures"
_DEFAULT_OUTPUT = _PROJECT_ROOT / "data" / "sample_report.pdf"


def make_sample_report(output_path: Path | None = None) -> Path:
    """Upload hr.csv and sales.csv in-process with FakeLLM and write a sample PDF report."""
    target = output_path or _DEFAULT_OUTPUT
    target.parent.mkdir(parents=True, exist_ok=True)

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
                    title="Employee Attrition Rate by Department",
                ),
                assumptions=["Attrition rate = leavers / headcount"],
            ),
            AnalysisPlan(intent="anomaly", columns=["salary"]),
            AnalysisPlan(intent="trend", date_column="date", value_column="revenue"),
        ],
        insight_responses=[
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="The {f1_label} is {f1}, the highest among all departments.",
                        fact_ids=["f1"],
                    )
                ]
            ),
            InsightList(
                insights=[
                    InsightDraft(
                        type="risk",
                        template="Detected {f1} {f1_label}, with flagged records {f4}.",
                        fact_ids=["f1", "f4"],
                    )
                ]
            ),
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template=(
                            "Across {f1} {f1_label}, typical {f2_label} is {f2}, "
                            "with an unusual spike in {f5}."
                        ),
                        fact_ids=["f1", "f2", "f5"],
                    )
                ]
            ),
        ],
    )

    headers = {"X-API-Key": "sample-key", "X-Session-ID": "sample-report-session"}
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            _env_file=None,
            api_key="sample-key",
            data_dir=Path(tmp_dir),
            llm_provider="fake",
            llm_model="fake-model",
        )
        app = create_app(settings=settings)
        app.state.llm_provider = fake_llm
        with TestClient(app) as client:
            hr_up = client.post(
                "/api/v1/datasets",
                headers=headers,
                files={"file": ("hr.csv", (_FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
            )
            hr_id = hr_up.json()["dataset_id"]

            sales_up = client.post(
                "/api/v1/datasets",
                headers=headers,
                files={
                    "file": ("sales.csv", (_FIXTURES_DIR / "sales.csv").read_bytes(), "text/csv")
                },
            )
            sales_id = sales_up.json()["dataset_id"]

            hr_q1 = client.post(
                f"/api/v1/datasets/{hr_id}/ask",
                headers=headers,
                json={"question": "Which department has the highest attrition rate?"},
            )
            hr_q2 = client.post(
                f"/api/v1/datasets/{hr_id}/ask",
                headers=headers,
                json={"question": "Are there any unusual salaries?"},
            )
            sales_q1 = client.post(
                f"/api/v1/datasets/{sales_id}/ask",
                headers=headers,
                json={"question": "Is revenue trending up?"},
            )

            if not (hr_q1.status_code == hr_q2.status_code == sales_q1.status_code == 200):
                raise RuntimeError("Sample question execution failed.")

            rep_resp = client.post(
                "/api/v1/reports",
                headers=headers,
                json={
                    "dataset_id": hr_id,
                    "answer_ids": [hr_q1.json()["answer_id"], hr_q2.json()["answer_id"]],
                    "title": "Sample HR Workforce & Compensation Report (₹ & %)",
                },
            )
            rep_resp.raise_for_status()
            dl_resp = client.get(rep_resp.json()["download_url"], headers=headers)
            dl_resp.raise_for_status()
            target.write_bytes(dl_resp.content)

    print(f"Sample PDF written to: {target}")
    print(f"Sales trend check status: {sales_q1.json()['status']} - {sales_q1.json()['text']}")
    return target


if __name__ == "__main__":
    make_sample_report()
    sys.exit(0)
