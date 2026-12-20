from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from app.api.dependencies import get_llm_provider
from app.config import Settings, get_settings
from app.errors import UpstreamLLMError
from app.llm.fake import FakeLLM
from app.llm.gemini import GeminiProvider


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "gemini"
    assert settings.backend_url == "http://localhost:8000"
    assert settings.cors_origins == ["http://localhost:8501"]
    assert settings.data_dir == Path("./data")
    assert settings.max_upload_mb == 25
    assert settings.max_rows == 200000
    assert settings.max_columns == 200
    assert settings.query_timeout_s == 10
    assert settings.llm_timeout_s == 30
    assert settings.enable_pandas_engine is False
    assert settings.send_sample_values is True
    assert settings.retention_hours == 24
    assert settings.test_mode is False
    assert settings.llm_thinking_level == "low"
    assert settings.llm_max_requests_per_minute == 12


def test_app_dependencies_share_client_side_llm_rate_limiter() -> None:
    fake_app = SimpleNamespace(state=SimpleNamespace())
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_api_key="fake-key",
        llm_max_requests_per_minute=9,
    )
    req1 = Request({"type": "http", "headers": [], "app": fake_app})
    req2 = Request({"type": "http", "headers": [], "app": fake_app})

    p1 = get_llm_provider(req1, settings)
    p2 = get_llm_provider(req2, settings)
    limiter = fake_app.state.llm_rate_limiter
    assert limiter.max_requests_per_minute == 9
    assert isinstance(p1, GeminiProvider)
    assert isinstance(p2, GeminiProvider)
    assert p1._rate_limiter is limiter
    assert p2._rate_limiter is limiter


def test_fake_provider_refused_without_explicit_test_mode() -> None:
    fake_app = SimpleNamespace(state=SimpleNamespace())
    fake_denied = Settings(_env_file=None, llm_provider="fake", test_mode=False)
    req_denied = Request({"type": "http", "headers": [], "app": fake_app})
    with pytest.raises(UpstreamLLMError, match="TEST_MODE=true"):
        get_llm_provider(req_denied, fake_denied)

    fake_allowed = Settings(_env_file=None, llm_provider="fake", test_mode=True)
    req_allowed = Request({"type": "http", "headers": [], "app": fake_app})
    provider = get_llm_provider(req_allowed, fake_allowed)
    assert isinstance(provider, FakeLLM)


def test_fake_provider_with_test_mode_runs_hr_question_and_pdf(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    fixtures_dir = Path(__file__).resolve().parent.parent / "fixtures"
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        api_key="demo-key",
        llm_provider="fake",
        test_mode=True,
    )
    app = create_app(settings)
    headers = {"X-API-Key": "demo-key", "X-Session-ID": "sess-demo-e2e"}
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=headers,
            files={"file": ("hr.csv", (fixtures_dir / "hr.csv").read_bytes(), "text/csv")},
        )
        assert up.status_code == 200
        ds_id = up.json()["dataset_id"]

        ask = client.post(
            f"/api/v1/datasets/{ds_id}/ask",
            headers=headers,
            json={"question": "Which department has the highest attrition rate?"},
        )
        assert ask.status_code == 200
        body = ask.json()
        assert body["status"] == "ok"
        assert "30.0%" in body["text"]
        assert "Sales" in body["text"]

        rep = client.post(
            "/api/v1/reports",
            headers=headers,
            json={"dataset_id": ds_id, "answer_ids": [body["answer_id"]], "title": "E01"},
        )
        assert rep.status_code == 200
        pdf = client.get(rep.json()["download_url"], headers=headers)
        assert pdf.status_code == 200
        assert pdf.content.startswith(b"%PDF-")


def test_e2e_smoke_rejects_fallback_pdf_without_chart(tmp_path: Path) -> None:
    from app.reports.generator import build_pdf_report
    from app.schemas.answer import AnswerHistoryItem, AnswerResponse
    from app.schemas.dataset import CleaningMetadata, ColumnProfile, DatasetProfile
    from app.schemas.plan import ChartSpec
    from scripts.e2e_smoke import verify_e2e_pdf

    profile = DatasetProfile(
        rows=200,
        cols=1,
        duplicate_rows=0,
        columns=[
            ColumnProfile(
                name="department",
                original_name="department",
                inferred_type="text",
                null_count=0,
                unique_count=4,
            )
        ],
    )
    chart_spec = ChartSpec(type="bar", x="department", y="rate", title="Rate").model_dump()
    answer = AnswerHistoryItem(
        answer_id="a1",
        conversation_id="c1",
        question="Which department has the highest attrition rate?",
        created_at="2026-12-15T10:00:00+00:00",
        response=AnswerResponse(
            answer_id="a1",
            conversation_id="c1",
            status="ok",
            text="Sales has the highest attrition rate at 30.0% (12 of 40).",
            chart=chart_spec,
        ),
    )

    def _failing_renderer(_chart: dict[str, object]) -> bytes:
        raise RuntimeError("chrome missing")

    fallback_pdf = build_pdf_report(
        output_path=tmp_path / "fallback.pdf",
        title="Fallback",
        dataset_name="hr.csv",
        sheet_name=None,
        profile=profile,
        cleaning_metadata=CleaningMetadata(),
        answers=[answer],
        chart_renderer=_failing_renderer,
    )
    with pytest.raises(RuntimeError, match="Chart unavailable"):
        verify_e2e_pdf(
            fallback_pdf.read_bytes(),
            question="Which department has the highest attrition rate?",
        )


def test_settings_repr_hides_secrets() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key="super-secret-llm-key",
        api_key="super-secret-api-key",
    )
    rendered = repr(settings)
    assert "super-secret-llm-key" not in rendered
    assert "super-secret-api-key" not in rendered


def test_get_settings_returns_cached_instance() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
    get_settings.cache_clear()
