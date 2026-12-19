from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.agent.orchestrator import _validate_plan_columns, build_deterministic_answer_text
from app.api.dependencies import get_db_engine, get_llm_provider
from app.config import Settings
from app.errors import UpstreamLLMError
from app.execution.models import CodeValidationError
from app.llm.base import RetryableProviderError, run_with_retries
from app.llm.fake import FakeLLM
from app.llm.gemini import GeminiProvider
from app.llm.openai_compat import OpenAICompatProvider
from app.main import create_app
from app.schemas.plan import AnalysisPlan

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _headers(session_id: str = "sess-p4") -> dict[str, str]:
    return {"X-API-Key": "test-key", "X-Session-ID": session_id}


def test_deterministic_answer_text_rules() -> None:
    assert (
        build_deterministic_answer_text(["average_salary"], [[66085]])
        == "Average salary is 66,085."
    )
    assert (
        build_deterministic_answer_text(["attrition_rate"], [[0.17]]) == "Attrition rate is 17.0%."
    )
    assert (
        build_deterministic_answer_text(
            ["department", "headcount", "leavers", "attrition_rate"],
            [
                ["Sales", 40, 12, 0.3],
                ["Engineering", 100, 15, 0.15],
            ],
            code=(
                "SELECT department, COUNT(*) AS headcount FROM data "
                "GROUP BY department ORDER BY attrition_rate DESC"
            ),
        )
        == "Sales has the highest attrition rate at 30.0% (12 of 40)."
    )
    assert (
        build_deterministic_answer_text(
            ["department", "avg_salary"],
            [["Engineering", 70000], ["Sales", 60000]],
            code="SELECT department, AVG(salary) AS avg_salary FROM data GROUP BY department",
        )
        == "Engineering has the highest avg salary at 70,000."
    )
    assert (
        build_deterministic_answer_text(
            ["employee_id", "department", "attrition", "salary"],
            [["E001", "Sales", "Yes", 50000], ["E002", "Sales", "No", 51000]],
            code="SELECT * FROM data",
        )
        == "Returned 2 rows."
    )
    assert build_deterministic_answer_text(["department"], []) == "Returned 0 rows."


def test_dependencies_lazy_engine_and_llm_factory(tmp_path: Path) -> None:
    app = FastAPI()
    app.state.settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="gemini",
        llm_model="gemini-test",
        llm_api_key="k",
    )

    @app.get("/probe")
    async def probe(request: Request) -> dict[str, str]:
        engine = get_db_engine(request)
        provider = get_llm_provider(request, request.app.state.settings)
        return {"engine": str(engine.url), "provider": type(provider).__name__}

    client = TestClient(app)
    resp = client.get("/probe")
    assert resp.status_code == 200
    assert resp.json()["provider"] == "GeminiProvider"
    app.state.db_engine.dispose()

    app.state.settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="openai_compat",
        llm_model="gpt-test",
        llm_api_key="k",
        llm_base_url="https://example.invalid/v1",
    )
    resp_compat = client.get("/probe")
    assert resp_compat.json()["provider"] == "OpenAICompatProvider"
    assert isinstance(
        OpenAICompatProvider(api_key="k", model_name="m", base_url="https://x"),
        OpenAICompatProvider,
    )
    assert isinstance(GeminiProvider(api_key="k", model_name="m"), GeminiProvider)

    app.state.settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="unknown_provider",
    )
    with pytest.raises(UpstreamLLMError) as exc_info:
        client.get("/probe")
    assert exc_info.value.code == "LLM_NOT_CONFIGURED"


def test_503_retries_four_times_total_with_backoff() -> None:
    sleeps: list[float] = []
    attempts = 0

    def _flaky_then_ok() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise RetryableProviderError(503, "Model experiencing high demand")
        return "ok"

    result = run_with_retries(_flaky_then_ok, base_delay_s=0.1, sleep_fn=sleeps.append)
    assert result == "ok"
    assert attempts == 4
    assert sleeps == [0.1, 0.2, 0.4]

    always_503_attempts = 0

    def _always_503() -> str:
        nonlocal always_503_attempts
        always_503_attempts += 1
        raise RetryableProviderError(503, "High demand")

    with pytest.raises(UpstreamLLMError):
        run_with_retries(_always_503, base_delay_s=0.0)
    assert always_503_attempts == 4


def test_smoke_llm_prints_one_line_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import smoke_llm

    class _FailingProvider:
        provider_name = "gemini"
        model_name = "test-model"

        def generate_structured(self, **_kwargs: Any) -> Any:
            raise UpstreamLLMError("503 UNAVAILABLE\nhigh demand", code="LLM_FAILURE")

        def generate_text(self, **_kwargs: Any) -> Any:
            return "", None

    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: _FailingProvider())
    exit_code = smoke_llm.run_smoke()
    captured = capsys.readouterr()
    assert exit_code == 1
    lines = [line for line in captured.out.strip().splitlines() if line]
    assert len(lines) == 5
    assert lines[0].startswith("[1] ERROR [LLM_FAILURE]: 503 UNAVAILABLE high demand")
    assert lines[1].startswith("[2] ERROR [LLM_FAILURE]: 503 UNAVAILABLE high demand")
    assert lines[2].startswith("[3] ERROR [LLM_FAILURE]: 503 UNAVAILABLE high demand")
    assert lines[3] == "LLM requests used: 3 (attempts: 3, repairs: 0, retries: 0)"
    assert lines[4] == "done"
    assert "Traceback" not in captured.out

    def _bad_provider(_settings: Settings) -> Any:
        raise RuntimeError("Missing API config\ndetails")

    monkeypatch.setattr(smoke_llm, "_build_provider", _bad_provider)
    init_exit_code = smoke_llm.run_smoke()
    init_out = capsys.readouterr().out
    init_lines = [line for line in init_out.strip().splitlines() if line]
    assert init_exit_code == 1
    assert init_lines == [
        "ERROR [RuntimeError]: Missing API config details",
        "LLM requests used: 0 (attempts: 0, repairs: 0, retries: 0)",
        "done",
    ]
    assert "Traceback" not in init_out


def test_smoke_llm_runs_three_questions_and_reports_insight_source(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.schemas.analytics import InsightDraft, InsightList
    from scripts import smoke_llm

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
            AnalysisPlan(intent="trend", date_column="date", value_column="revenue"),
            AnalysisPlan(intent="anomaly", columns=["salary"]),
        ],
        insight_responses=[
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="Top rate is {f1} for {f1_label}.",
                        fact_ids=["f1"],
                    )
                ]
            ),
            InsightList(insights=[]),
            InsightList(insights=[]),
            InsightList(
                insights=[
                    InsightDraft(
                        type="risk",
                        template="Found {f1} {f1_label}.",
                        fact_ids=["f1"],
                    )
                ]
            ),
        ],
    )
    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: fake_llm)
    exit_code = smoke_llm.run_smoke()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "[1] hr.csv: Which department has the highest attrition rate?" in captured.out
    assert "[2] sales.csv: Is revenue trending up?" in captured.out
    assert "Flagged periods: 2025-06" in captured.out
    assert "[3] hr.csv: Are there any unusual salaries?" in captured.out
    assert "Flagged rows: E007=500000, E099=500000, E150=500000" in captured.out
    assert "[model] (observation)" in captured.out
    assert "[fallback] (observation) The analysis covers 24 periods." in captured.out
    assert "[fallback] (observation) An unusual value occurred in 2025-06." in captured.out
    assert "[model] (risk)" in captured.out
    assert "Text:" in captured.out
    assert "Code:" in captured.out
    lines = captured.out.strip().splitlines()
    assert lines[-2] == "LLM requests used: 7 (attempts: 7, repairs: 0, retries: 0)"
    assert lines[-1] == "done"


def test_smoke_llm_only_and_no_insights_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.schemas.analytics import InsightDraft, InsightList
    from scripts import smoke_llm

    only_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(intent="trend", date_column="date", value_column="revenue"),
        ],
        insight_responses=[
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="Period count is {f1}.",
                        fact_ids=["f1"],
                    )
                ]
            ),
        ],
    )
    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: only_llm)
    exit_only = smoke_llm.main(["--only", "2"])
    out_only = capsys.readouterr().out
    assert exit_only == 0
    assert "[2] sales.csv: Is revenue trending up?" in out_only
    assert "[1]" not in out_only
    assert "[3]" not in out_only
    assert (
        "Revenue is increasing by about 50 per month over 24 months "
        "(statistically significant, p < 0.001)."
    ) in out_only
    assert "LLM requests used: 2 (attempts: 2, repairs: 0, retries: 0)" in out_only
    assert out_only.strip().splitlines()[-1] == "done"

    no_insights_llm = FakeLLM(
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
            AnalysisPlan(intent="trend", date_column="date", value_column="revenue"),
            AnalysisPlan(intent="anomaly", columns=["salary"]),
        ]
    )
    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: no_insights_llm)
    exit_no_ins = smoke_llm.main(["--no-insights"])
    out_no_ins = capsys.readouterr().out
    assert exit_no_ins == 0
    assert "Insights:" not in out_no_ins
    assert "[1] hr.csv:" in out_no_ins
    assert "[2] sales.csv:" in out_no_ins
    assert "[3] hr.csv:" in out_no_ins
    assert "LLM requests used: 3 (attempts: 3, repairs: 0, retries: 0)" in out_no_ins
    assert out_no_ins.strip().splitlines()[-1] == "done"

    combined_llm = FakeLLM(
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
        ]
    )
    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: combined_llm)
    exit_comb = smoke_llm.main(["--only", "1", "--no-insights"])
    out_comb = capsys.readouterr().out
    assert exit_comb == 0
    assert "Text: Sales has the highest attrition rate at 30.0%." in out_comb
    assert "Code: SELECT department" in out_comb
    assert "Insights:" not in out_comb
    assert "[2]" not in out_comb
    assert "LLM requests used: 1 (attempts: 1, repairs: 0, retries: 0)" in out_comb
    assert out_comb.strip().splitlines()[-1] == "done"

    bad_exit = smoke_llm.run_smoke(only=99)
    bad_out = capsys.readouterr().out
    assert bad_exit == 1
    assert bad_out.strip().splitlines() == [
        "ERROR [INVALID_OPTION]: --only must be between 1 and 3.",
        "LLM requests used: 0 (attempts: 0, repairs: 0, retries: 0)",
        "done",
    ]


def test_smoke_llm_separates_attempts_repairs_and_retries(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.agent.prompts import (
        PLANNER_PROMPT_VERSION,
        PLANNER_PROMPTS,
        PLANNER_SYSTEM_PROMPT,
        get_planner_prompt,
    )
    from scripts import smoke_llm

    assert PLANNER_PROMPT_VERSION == "v1.2"
    assert "v1.1" in PLANNER_PROMPTS
    assert "v1.2" in PLANNER_PROMPTS
    assert get_planner_prompt("v1.1")[1] != get_planner_prompt("v1.2")[1]
    assert "COUNT(*)" in PLANNER_SYSTEM_PROMPT
    assert "list the candidate columns" in PLANNER_SYSTEM_PROMPT
    assert "intent=anomaly" in PLANNER_SYSTEM_PROMPT
    assert "intent=trend" in PLANNER_SYSTEM_PROMPT
    assert "intent=summary" in PLANNER_SYSTEM_PROMPT

    repair_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(intent="query", engine="sql", code="SELECT missing_col FROM data"),
            AnalysisPlan(intent="anomaly", columns=["salary"]),
        ]
    )
    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: repair_llm)
    exit_repair = smoke_llm.main(["--only", "3", "--no-insights"])
    out_repair = capsys.readouterr().out
    assert exit_repair == 0
    assert "LLM calls: attempts=2, repairs=1, retries=0" in out_repair
    assert "LLM requests used: 2 (attempts: 2, repairs: 1, retries: 0)" in out_repair

    retry_llm = FakeLLM(
        structured_responses=[
            RetryableProviderError(503, "High demand"),
            RetryableProviderError(503, "High demand"),
            AnalysisPlan(intent="anomaly", columns=["salary"]),
        ]
    )
    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: retry_llm)
    exit_retry = smoke_llm.main(["--only", "3", "--no-insights"])
    out_retry = capsys.readouterr().out
    assert exit_retry == 0
    assert "LLM calls: attempts=1, repairs=0, retries=2" in out_retry
    assert "LLM requests used: 3 (attempts: 1, repairs: 0, retries: 2)" in out_retry

    clean_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(intent="anomaly", columns=["salary"]),
        ]
    )
    monkeypatch.setattr(smoke_llm, "_build_provider", lambda _s: clean_llm)
    exit_clean = smoke_llm.main(["--only", "3", "--no-insights"])
    out_clean = capsys.readouterr().out
    assert exit_clean == 0
    assert "LLM calls: attempts=1, repairs=0, retries=0" in out_clean
    assert "LLM requests used: 1 (attempts: 1, repairs: 0, retries: 0)" in out_clean


def test_orchestrator_uncovered_branches_sheet_pandas_truncated_and_intents(
    tmp_path: Path,
) -> None:
    with pytest.raises(CodeValidationError):
        _validate_plan_columns(
            AnalysisPlan(
                intent="anomaly",
                columns=["missing_col"],
            ),
            {"department", "salary"},
        )
    with pytest.raises(CodeValidationError):
        _validate_plan_columns(
            AnalysisPlan(
                intent="trend",
                date_column="bad_date",
                value_column="bad_val",
            ),
            {"department", "salary"},
        )

    settings = Settings(
        _env_file=None,
        api_key="test-key",
        data_dir=tmp_path / "data",
        enable_pandas_engine=False,
        llm_provider="fake",
        llm_model="fake-model",
    )
    app = create_app(settings=settings)
    fake_llm = FakeLLM(
        structured_responses=[
            AnalysisPlan(intent="query", engine="pandas", code="result = df"),
            AnalysisPlan(
                intent="query",
                engine="sql",
                code=(
                    "WITH a AS (SELECT employee_id FROM data), "
                    "b AS (SELECT employee_id FROM data) "
                    "SELECT a.employee_id FROM a CROSS JOIN b"
                ),
            ),
            AnalysisPlan(intent="summary"),
            AnalysisPlan(intent="anomaly", columns=["salary"]),
        ]
    )
    app.state.llm_provider = fake_llm

    with TestClient(app) as client:
        xlsx_bytes = (FIXTURES_DIR / "multi_sheet.xlsx").read_bytes()
        up_xlsx = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("multi_sheet.xlsx", xlsx_bytes, "application/octet-stream")},
        )
        xlsx_id = up_xlsx.json()["dataset_id"]
        not_ready = client.post(
            f"/api/v1/datasets/{xlsx_id}/ask",
            headers=_headers(),
            json={"question": "Total?"},
        )
        assert not_ready.status_code == 409
        assert not_ready.json()["error"]["code"] == "SHEET_NOT_SELECTED"

        hr_bytes = (FIXTURES_DIR / "hr.csv").read_bytes()
        up_hr = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        hr_id = up_hr.json()["dataset_id"]

        capped_resp = client.post(
            f"/api/v1/datasets/{hr_id}/ask",
            headers=_headers(),
            json={"question": "List pairs"},
        )
        assert capped_resp.status_code == 200
        assert capped_resp.json()["truncated"] is True
        assert any("1,000" in w for w in capped_resp.json()["warnings"])
        assert capped_resp.json()["text"] == "Returned 1,000 rows."

        summary_resp = client.post(
            f"/api/v1/datasets/{hr_id}/ask",
            headers=_headers(),
            json={"question": "Summarize dataset"},
        )
        assert summary_resp.status_code == 200
        assert "200 rows" in summary_resp.json()["text"]
        assert summary_resp.json()["insights"]

        anom_resp = client.post(
            f"/api/v1/datasets/{hr_id}/ask",
            headers=_headers(),
            json={"question": "Find unusual salaries"},
        )
        assert anom_resp.status_code == 200
        assert "3 unusual values in salary" in anom_resp.json()["text"]

    settings_pd = Settings(
        _env_file=None,
        api_key="test-key",
        data_dir=tmp_path / "data_pd",
        enable_pandas_engine=True,
        llm_provider="fake",
        llm_model="fake-model",
    )
    app_pd = create_app(settings=settings_pd)
    app_pd.state.llm_provider = FakeLLM(
        structured_responses=[
            AnalysisPlan(
                intent="query",
                engine="pandas",
                code=(
                    "result = df.groupby('department')['salary'].mean()"
                    ".reset_index().sort_values('salary', ascending=False)"
                ),
            ),
            AnalysisPlan(
                intent="trend",
                date_column="date",
                value_column="revenue",
            ),
        ]
    )
    with TestClient(app_pd) as client_pd:
        hr_up = client_pd.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("hr.csv", (FIXTURES_DIR / "hr.csv").read_bytes(), "text/csv")},
        )
        pd_resp = client_pd.post(
            f"/api/v1/datasets/{hr_up.json()['dataset_id']}/ask",
            headers=_headers(),
            json={"question": "Mean salary by department using pandas"},
        )
        assert pd_resp.status_code == 200
        assert pd_resp.json()["engine"] == "pandas"

        sales_up = client_pd.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("sales.csv", (FIXTURES_DIR / "sales.csv").read_bytes(), "text/csv")},
        )
        trend_resp = client_pd.post(
            f"/api/v1/datasets/{sales_up.json()['dataset_id']}/ask",
            headers=_headers(),
            json={"question": "What is the revenue trend?"},
        )
        assert trend_resp.status_code == 200
        assert "is increasing" in trend_resp.json()["text"]
