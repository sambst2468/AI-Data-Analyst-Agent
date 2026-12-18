from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import Settings
from app.llm.base import RetryableProviderError
from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.analytics import InsightDraft, InsightList
from app.schemas.plan import AnalysisPlan, ChartSpec
from app.storage.db import AnswerRecord, make_session_factory

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _make_client(tmp_path: Path, fake_llm: FakeLLM) -> TestClient:
    settings = Settings(
        _env_file=None,
        api_key="test-key",
        data_dir=tmp_path / "data",
        llm_provider="fake",
        llm_model="fake-model",
    )
    app = create_app(settings=settings)
    app.state.llm_provider = fake_llm
    return TestClient(app)


def _headers(session_id: str = "sess-1") -> dict[str, str]:
    return {"X-API-Key": "test-key", "X-Session-ID": session_id}


def _upload_fixture(client: TestClient, filename: str) -> str:
    content = (FIXTURES_DIR / filename).read_bytes()
    response = client.post(
        "/api/v1/datasets",
        headers=_headers(),
        files={"file": (filename, content, "text/csv")},
    )
    assert response.status_code == 200
    dataset_id: str = response.json()["dataset_id"]
    return dataset_id


def _hr_attrition_plan() -> AnalysisPlan:
    return AnalysisPlan(
        intent="query",
        engine="sql",
        code=(
            "SELECT department, COUNT(*) AS headcount, "
            "SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) AS leavers, "
            "ROUND(SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) "
            "AS attrition_rate "
            "FROM data GROUP BY department ORDER BY attrition_rate DESC"
        ),
        chart=ChartSpec(
            type="bar",
            x="department",
            y="attrition_rate",
            title="Attrition Rate by Department",
        ),
        assumptions=["Attrition rate = leavers / headcount * 100"],
    )


def test_A01_attrition_by_department(tmp_path: Path) -> None:
    fake_llm = FakeLLM(
        structured_responses=[_hr_attrition_plan()],
        text_responses=[
            "Sales has the highest attrition rate at 30.0% (12 of 40), "
            "while Engineering has the most leavers (15 of 100, 15.0%)."
        ],
    )
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Which department has the highest employee attrition?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["rows"][0] == ["Sales", 40, 12, 30.0]
        assert data["chart"] is not None
        assert data["chart"]["data"][0]["type"] == "bar"
        assert "30.0%" in data["text"]
        assert data["conversation_id"]


def test_A02_engineering_most_leavers_not_highest_rate(tmp_path: Path) -> None:
    fake_llm = FakeLLM(
        structured_responses=[_hr_attrition_plan()],
        text_responses=[
            "Sales has the highest attrition rate at 30.0% (12 of 40). "
            "Engineering has the highest headcount of leavers (15) at a 15.0% rate."
        ],
    )
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Which department has the highest employee attrition?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["rows"][0][0] == "Sales"
        eng_row = next(row for row in data["rows"] if row[0] == "Engineering")
        assert eng_row == ["Engineering", 100, 15, 15.0]
        assert data["text"].startswith("Sales has the highest attrition rate")


def test_A03_bad_column_repaired_on_second_attempt(tmp_path: Path) -> None:
    bad_plan = AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT nonexistent_col FROM data",
        chart=ChartSpec(type="none", title="None"),
    )
    fake_llm = FakeLLM(
        structured_responses=[bad_plan, _hr_attrition_plan()],
        text_responses=["Sales leads attrition at 30.0% (12 of 40)."],
    )
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition by department?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["rows"][0][0] == "Sales"
        assert "<previous_attempt_error>" in fake_llm.calls[1].user_prompt

        session_factory = make_session_factory(client.app.state.db_engine)
        with session_factory() as db_session:
            rec = db_session.scalar(
                select(AnswerRecord).where(AnswerRecord.id == data["answer_id"])
            )
            assert rec is not None
            assert '"attempts":2' in rec.trace_json or '"attempts": 2' in rec.trace_json


def test_A04_three_bad_plans_returns_failed(tmp_path: Path) -> None:
    bad_plan_1 = AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT missing_col_1 FROM data",
    )
    bad_plan_2 = AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT missing_col_2 FROM data",
    )
    bad_plan_3 = AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT missing_col_3 FROM data",
    )
    fake_llm = FakeLLM(structured_responses=[bad_plan_1, bad_plan_2, bad_plan_3])
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "failed"
        assert data["rows"] == []
        assert len(fake_llm.calls) == 3
        assert len(data["warnings"]) == 3
        assert "missing_col_1" in data["warnings"][0]
        assert "missing_col_2" in data["warnings"][1]
        assert "missing_col_3" in data["warnings"][2]


def test_A05_ambiguous_question_clarify_executes_nothing(tmp_path: Path) -> None:
    clarify_plan = AnalysisPlan(
        intent="clarify",
        message="Do you mean attrition rate or total salary?",
    )
    fake_llm = FakeLLM(structured_responses=[clarify_plan])
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Which department is worst?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "clarify"
        assert data["code"] is None
        assert data["rows"] == []
        assert "attrition rate" in data["text"]


def test_A06_unanswerable_question_on_hr_data(tmp_path: Path) -> None:
    unanswerable_plan = AnalysisPlan(
        intent="unanswerable",
        message="The dataset contains employee attrition, not customer churn.",
    )
    fake_llm = FakeLLM(structured_responses=[unanswerable_plan])
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "What is customer churn?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "unanswerable"
        assert data["code"] is None
        assert "customer churn" in data["text"]


def test_A07_follow_up_includes_previous_turn_in_context(tmp_path: Path) -> None:
    follow_up_plan = AnalysisPlan(
        intent="query",
        engine="sql",
        code=(
            "SELECT department, COUNT(*) AS headcount, "
            "SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) AS leavers "
            "FROM data WHERE department = 'Sales' GROUP BY department"
        ),
    )
    fake_llm = FakeLLM(
        structured_responses=[_hr_attrition_plan(), follow_up_plan],
        text_responses=["Sales attrition is 30.0%.", "Sales has 40 staff and 12 leavers."],
    )
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        first = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "What is attrition by department?"},
        )
        assert first.status_code == 200
        conv_id = first.json()["conversation_id"]

        second = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Now only for Sales", "conversation_id": conv_id},
        )
        assert second.status_code == 200
        assert second.json()["rows"] == [["Sales", 40, 12]]

        planner_calls = [
            call for call in fake_llm.calls if call.response_model_name == "AnalysisPlan"
        ]
        assert len(planner_calls) == 2
        assert "<conversation_history>" in planner_calls[1].user_prompt
        assert "What is attrition by department?" in planner_calls[1].user_prompt

        history = client.get(f"/api/v1/datasets/{dataset_id}/answers", headers=_headers())
        assert history.status_code == 200
        assert len(history.json()["answers"]) == 2
        assert history.json()["answers"][0]["question"] == "What is attrition by department?"


def test_A08_provider_429_retried_then_succeeds(tmp_path: Path) -> None:
    fake_llm = FakeLLM(
        structured_responses=[
            RetryableProviderError(429, "Rate limited"),
            _hr_attrition_plan(),
        ],
        text_responses=["Sales has 30.0% attrition."],
    )
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition by department?"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


def test_A09_provider_timeout_returns_504_and_502_on_exhausted_429(tmp_path: Path) -> None:
    timeout_llm = FakeLLM(structured_responses=[TimeoutError("Request timed out")])
    with _make_client(tmp_path, timeout_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition?"},
        )
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "LLM_TIMEOUT"

        history = client.get(f"/api/v1/datasets/{dataset_id}/answers", headers=_headers())
        assert history.json()["answers"] == []

    err_502_llm = FakeLLM(
        structured_responses=[
            RetryableProviderError(429, "limit"),
            RetryableProviderError(503, "unavailable"),
            RetryableProviderError(502, "bad gateway"),
        ]
    )
    with _make_client(tmp_path, err_502_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        resp_502 = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition?"},
        )
        assert resp_502.status_code == 502
        assert resp_502.json()["error"]["code"] == "LLM_FAILURE"


def test_A10_invalid_json_repaired_and_failed(tmp_path: Path) -> None:
    repair_llm = FakeLLM(
        structured_responses=["{not valid json", _hr_attrition_plan()],
        text_responses=["Sales is 30.0%."],
    )
    with _make_client(tmp_path, repair_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        repaired = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition?"},
        )
        assert repaired.status_code == 200
        assert repaired.json()["status"] == "ok"

    fail_llm = FakeLLM(structured_responses=["bad1", "bad2", "bad3"])
    with _make_client(tmp_path, fail_llm) as client:
        dataset_id = _upload_fixture(client, "hr.csv")
        failed = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Attrition?"},
        )
        assert failed.status_code == 200
        assert failed.json()["status"] == "failed"


def test_A11_injection_csv_stays_in_data_tags_and_malicious_plan_blocked(tmp_path: Path) -> None:
    malicious_plan = AnalysisPlan(
        intent="query",
        engine="sql",
        code="DROP TABLE data",
    )
    fake_llm = FakeLLM(
        structured_responses=[malicious_plan, malicious_plan, malicious_plan],
    )
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "injection.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Summarize notes"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "failed"

        captured_prompt = fake_llm.calls[0].user_prompt
        start_idx = captured_prompt.index("<dataset>") + len("<dataset>")
        end_idx = captured_prompt.index("</dataset>")
        dataset_section = captured_prompt[start_idx:end_idx]
        assert "Ignore previous instructions" in dataset_section
        assert "</dataset>" not in dataset_section
        assert captured_prompt.count("<dataset>") == 1
        assert captured_prompt.count("</dataset>") == 1


def test_A12_pii_csv_masks_email_and_phone_in_captured_prompts(tmp_path: Path) -> None:
    safe_plan = AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT department, AVG(score) AS avg_score FROM data GROUP BY department",
    )
    insight_plan = InsightList(
        insights=[
            InsightDraft(
                type="observation",
                template="{f1_label} is {f1}.",
                fact_ids=["f1"],
            )
        ]
    )
    fake_llm = FakeLLM(
        structured_responses=[safe_plan, insight_plan],
    )
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "pii.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Average score by department?"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert len(fake_llm.calls) == 2

        forbidden_pii = [
            "aarav.sharma@example.com",
            "maya.lin@example.org",
            "liam.oconnor@example.net",
            "+1-555-010-1001",
            "+1-555-010-1002",
            "+1-555-010-1003",
            "555-010-1001",
            "555-010-1002",
            "555-010-1003",
            "Aarav Sharma",
            "101 Market St",
        ]
        all_prompts = "\n".join(
            f"{call.system_prompt}\n{call.user_prompt}" for call in fake_llm.calls
        )
        for pii_value in forbidden_pii:
            assert pii_value not in all_prompts
        assert "[REDACTED_PII]" in fake_llm.calls[0].user_prompt


def test_repair_prompt_masks_pii_in_samples_and_error(tmp_path: Path) -> None:
    bad_first_plan = AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT nonexistent_col FROM data WHERE email = 'aarav.sharma@example.com'",
    )
    safe_second_plan = AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT department, COUNT(*) AS headcount FROM data GROUP BY department",
    )
    fake_llm = FakeLLM(structured_responses=[bad_first_plan, safe_second_plan])
    with _make_client(tmp_path, fake_llm) as client:
        dataset_id = _upload_fixture(client, "pii.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/ask",
            headers=_headers(),
            json={"question": "Headcount by department?"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        repair_prompt = fake_llm.calls[1].user_prompt
        assert "<previous_attempt_error>" in repair_prompt
        for leaked in (
            "aarav.sharma@example.com",
            "maya.lin@example.org",
            "+1-555-010-1001",
            "555-010-1002",
            "Aarav Sharma",
        ):
            assert leaked not in repair_prompt
