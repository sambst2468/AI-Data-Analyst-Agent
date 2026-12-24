from pathlib import Path
from typing import Any

import httpx
import pytest
from google.genai import errors as genai_errors
from pydantic import ValidationError

from app.agent.context import build_planner_prompt
from app.agent.redactor import contains_pii_value, detect_pii_columns, redact_text
from app.charts.builder import build_chart
from app.config import Settings
from app.errors import GatewayTimeoutError, UpstreamLLMError
from app.llm.base import InvalidLLMOutputError
from app.llm.gemini import GeminiProvider
from app.llm.openai_compat import OpenAICompatProvider
from app.schemas.dataset import ColumnProfile, DatasetProfile
from app.schemas.plan import AnalysisPlan, ChartSpec


def test_C01_chart_types_for_every_section_8_shape() -> None:
    assert build_chart(None, ["total"], [[34]]) is None

    bar_chart = build_chart(
        None,
        ["department", "headcount"],
        [["HR", 10], ["Sales", 40], ["Support", 50], ["Engineering", 100]],
    )
    assert bar_chart is not None
    assert bar_chart["data"][0]["type"] == "bar"
    assert list(bar_chart["data"][0]["x"]) == ["Engineering", "Support", "Sales", "HR"]
    assert bar_chart["layout"]["yaxis"]["separatethousands"] is True

    rate_chart = build_chart(
        None,
        ["department", "attrition_rate"],
        [["Sales", 0.3], ["Engineering", 0.15]],
    )
    assert rate_chart is not None
    assert rate_chart["layout"]["yaxis"]["tickformat"] == ".1%"

    line_chart = build_chart(
        None,
        ["date", "revenue"],
        [["2024-02-01", 1050], ["2024-01-01", 1000], ["2024-03-01", 1100]],
    )
    assert line_chart is not None
    assert line_chart["data"][0]["type"] == "scatter"
    assert line_chart["data"][0]["mode"] == "lines+markers"

    scatter_chart = build_chart(
        None,
        ["tenure", "salary"],
        [[1, 50000], [3, 70000], [5, 90000]],
    )
    assert scatter_chart is not None
    assert scatter_chart["data"][0]["type"] == "scatter"
    assert scatter_chart["data"][0]["mode"] == "markers"

    hist_chart = build_chart(
        None,
        ["salary"],
        [[50000], [52000], [55000], [60000]],
    )
    assert hist_chart is not None
    assert hist_chart["data"][0]["type"] == "histogram"

    table_only = build_chart(
        None,
        ["dept", "note"],
        [["Sales", "high"], ["HR", "small"]],
    )
    assert table_only is None

    pie_ok = build_chart(
        ChartSpec(type="pie", x="dept", y="headcount", title="Share"),
        ["dept", "headcount"],
        [["Sales", 40], ["HR", 10]],
    )
    assert pie_ok is not None
    assert pie_ok["data"][0]["type"] == "pie"

    pie_too_many = build_chart(
        ChartSpec(type="pie", x="dept", y="headcount", title="Too Many"),
        ["dept", "headcount"],
        [[f"D{i}", i + 1] for i in range(7)],
    )
    assert pie_too_many is not None
    assert pie_too_many["data"][0]["type"] == "bar"

    many_cats = [[f"C{i}", i + 1] for i in range(25)]
    additive_bar = build_chart(None, ["category", "revenue"], many_cats)
    assert additive_bar is not None
    assert "Other" in additive_bar["data"][0]["x"]

    rate_bar = build_chart(None, ["category", "attrition_rate"], many_cats)
    assert rate_bar is not None
    assert "Other" not in rate_bar["data"][0]["x"]
    assert len(rate_bar["data"][0]["x"]) == 20


def test_C02_missing_column_in_chart_spec_falls_back_cleanly() -> None:
    spec = ChartSpec(type="bar", x="nonexistent_x", y="nonexistent_y", title="Broken Spec")
    chart = build_chart(
        spec,
        ["department", "leavers"],
        [["Sales", 12], ["HR", 2]],
    )
    assert chart is not None
    assert chart["data"][0]["type"] == "bar"
    assert list(chart["data"][0]["x"]) == ["Sales", "HR"]


def test_analysis_plan_model_validator_rules() -> None:
    with pytest.raises(ValidationError):
        AnalysisPlan(intent="query")

    with pytest.raises(ValidationError):
        AnalysisPlan(intent="trend", date_column="date")

    with pytest.raises(ValidationError):
        AnalysisPlan(intent="clarify")

    with pytest.raises(ValidationError):
        AnalysisPlan(intent="unanswerable", message="   ")


def test_redactor_and_send_sample_values_false() -> None:
    assert contains_pii_value("user@example.com") is True
    assert contains_pii_value("normal text") is False
    assert redact_text("Contact me@example.com or 555-123-4567") == (
        "Contact [REDACTED_EMAIL] or [REDACTED_PHONE]"
    )
    pii_cols = detect_pii_columns(
        ["notes", "department"],
        [{"notes": "call 555-123-4567", "department": "Sales"}],
    )
    assert pii_cols == {"notes"}

    profile = DatasetProfile(
        rows=2,
        cols=2,
        duplicate_rows=0,
        columns=[
            ColumnProfile(
                name="department",
                original_name="department",
                inferred_type="text",
                null_count=0,
                unique_count=2,
                top_values=[{"value": "Sales", "count": 1}],
            ),
            ColumnProfile(
                name="salary",
                original_name="salary",
                inferred_type="integer",
                null_count=0,
                unique_count=2,
                min=50000.0,
                max=60000.0,
                mean=55000.0,
                median=55000.0,
                std=7071.0,
            ),
        ],
    )
    prompt = build_planner_prompt(
        question="Count rows",
        profile=profile,
        preview_rows=[{"department": "Sales", "salary": 50000}],
        send_sample_values=False,
        recent_turns=[],
    )
    assert "sample_values" not in prompt
    assert "top_values" not in prompt


def test_gemini_provider_with_mocked_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.llm import gemini as gemini_mod

    class _FakeUsage:
        prompt_token_count = 12
        candidates_token_count = 8
        total_token_count = 20

    class _FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text
            self.usage_metadata = _FakeUsage()

    valid_json = AnalysisPlan(
        intent="clarify",
        message="Which column?",
    ).model_dump_json()

    class _FakeModels:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = outcomes

        def generate_content(self, **_kwargs: Any) -> _FakeResponse:
            nxt = self._outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return _FakeResponse(str(nxt))

    class _FakeClient:
        def __init__(self, outcomes: list[Any]) -> None:
            self.models = _FakeModels(outcomes)

    outcomes: list[Any] = [
        genai_errors.APIError(429, {"error": {"message": "rate limit"}}),
        valid_json,
        "Final answer",
    ]
    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **_kw: _FakeClient(outcomes))

    provider = GeminiProvider(
        api_key="fake-key",
        model_name="gemini-test-model",
        base_delay_s=0.0,
    )
    plan, usage = provider.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=AnalysisPlan,
        timeout_s=5,
    )
    assert plan.intent == "clarify"
    assert usage.total_tokens == 20

    text, _ = provider.generate_text(system_prompt="sys", user_prompt="usr", timeout_s=5)
    assert text == "Final answer"

    bad_outcomes: list[Any] = ["{not-json"]
    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **_kw: _FakeClient(bad_outcomes))
    with pytest.raises(InvalidLLMOutputError):
        provider.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=AnalysisPlan,
            timeout_s=5,
        )

    timeout_outcomes: list[Any] = [
        TimeoutError("timed out"),
        TimeoutError("timed out"),
        TimeoutError("timed out"),
    ]
    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **_kw: _FakeClient(timeout_outcomes))
    with pytest.raises(GatewayTimeoutError):
        provider.generate_text(system_prompt="sys", user_prompt="usr", timeout_s=5)

    no_model = GeminiProvider(api_key="k", model_name="", base_delay_s=0.0)
    with pytest.raises(UpstreamLLMError):
        no_model.generate_text(system_prompt="sys", user_prompt="usr", timeout_s=5)


def test_gemini_thinking_config_for_model_families(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.genai import types as genai_types

    from app.llm import gemini as gemini_mod
    from app.llm.gemini import build_thinking_config

    cfg_3 = build_thinking_config("gemini-3-flash-preview", "low")
    assert cfg_3 is not None
    assert cfg_3.thinking_level == genai_types.ThinkingLevel.LOW
    assert cfg_3.thinking_budget is None

    cfg_3_min = build_thinking_config("gemini-3-pro", "off")
    assert cfg_3_min is not None
    assert cfg_3_min.thinking_level == genai_types.ThinkingLevel.MINIMAL

    cfg_25_flash = build_thinking_config("gemini-2.5-flash", "low")
    assert cfg_25_flash is not None
    assert cfg_25_flash.thinking_budget == 256
    assert cfg_25_flash.thinking_level is None

    cfg_25_min = build_thinking_config("gemini-2.5-flash", "minimal")
    assert cfg_25_min is not None
    assert cfg_25_min.thinking_budget == 0

    cfg_25_pro_off = build_thinking_config("gemini-2.5-pro", "off")
    assert cfg_25_pro_off is not None
    assert cfg_25_pro_off.thinking_budget == 128

    assert build_thinking_config("gemini-2.0-flash", "low") is None
    assert build_thinking_config("gemini-3-flash-preview", "default") is None

    captured_configs: list[Any] = []

    class _FakeResp:
        text = AnalysisPlan(intent="summary").model_dump_json()
        usage_metadata = None

    class _CapturingModels:
        def generate_content(self, **kwargs: Any) -> _FakeResp:
            captured_configs.append(kwargs.get("config"))
            return _FakeResp()

    class _CapturingClient:
        def __init__(self) -> None:
            self.models = _CapturingModels()

    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **_kw: _CapturingClient())
    provider = GeminiProvider(
        api_key="fake-key",
        model_name="gemini-3-flash-preview",
        thinking_level="low",
        base_delay_s=0.0,
    )
    provider.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=AnalysisPlan,
        timeout_s=5,
    )
    assert len(captured_configs) == 1
    assert captured_configs[0].thinking_config.thinking_level == genai_types.ThinkingLevel.LOW


def test_openai_compat_provider_with_mocked_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.llm import openai_compat as compat_mod

    valid_json = AnalysisPlan(
        intent="unanswerable",
        message="Missing column.",
    ).model_dump_json()

    class _FakeHttpResponse:
        def __init__(self, status_code: int, body: dict[str, Any], text: str = "") -> None:
            self.status_code = status_code
            self._body = body
            self.text = text

        def json(self) -> dict[str, Any]:
            return self._body

    responses = [
        _FakeHttpResponse(429, {}, "slow down"),
        _FakeHttpResponse(
            200,
            {
                "choices": [{"message": {"content": valid_json}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        ),
        _FakeHttpResponse(
            200,
            {
                "choices": [{"message": {"content": "Summary text"}}],
                "usage": {},
            },
        ),
    ]
    monkeypatch.setattr(compat_mod.httpx, "post", lambda *_a, **_kw: responses.pop(0))

    provider = OpenAICompatProvider(
        api_key="fake-key",
        model_name="fake-compat-model",
        base_url="https://example.invalid/v1",
        base_delay_s=0.0,
    )
    plan, usage = provider.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=AnalysisPlan,
        timeout_s=5,
    )
    assert plan.intent == "unanswerable"
    assert usage.total_tokens == 15

    txt, _ = provider.generate_text(system_prompt="sys", user_prompt="usr", timeout_s=5)
    assert txt == "Summary text"

    def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr(compat_mod.httpx, "post", _raise_timeout)
    with pytest.raises(GatewayTimeoutError):
        provider.generate_text(system_prompt="sys", user_prompt="usr", timeout_s=5)

    settings = Settings(_env_file=None, llm_provider="unknown")
    assert settings.llm_provider == "unknown"


def test_gemini_hard_deadline_and_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    from app.llm import gemini as gemini_mod

    captured_http_options: list[Any] = []
    release_slow_calls = threading.Event()
    calls_made = 0

    class _FakeUsage:
        prompt_token_count = 3
        candidates_token_count = 2
        total_token_count = 5

    class _FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text
            self.usage_metadata = _FakeUsage()

    class _SlowThenOkModels:
        def generate_content(self, **_kwargs: Any) -> _FakeResponse:
            nonlocal calls_made
            calls_made += 1
            if calls_made == 1:
                release_slow_calls.wait(timeout=0.6)
            return _FakeResponse("Recovered after deadline")

    class _AlwaysSlowModels:
        def generate_content(self, **_kwargs: Any) -> _FakeResponse:
            release_slow_calls.wait(timeout=0.6)
            return _FakeResponse("Too late")

    class _ClientWrapper:
        def __init__(self, models_obj: Any) -> None:
            self.models = models_obj

    def _build_recovering_client(**kwargs: Any) -> _ClientWrapper:
        captured_http_options.append(kwargs.get("http_options"))
        return _ClientWrapper(_SlowThenOkModels())

    monkeypatch.setattr(gemini_mod.genai, "Client", _build_recovering_client)
    retries_seen: list[int] = []
    provider = GeminiProvider(
        api_key="fake-key",
        model_name="gemini-2.5-flash-lite",
        max_retries=2,
        base_delay_s=0.0,
        on_retry=lambda: retries_seen.append(1),
    )

    try:
        started = time.perf_counter()
        text, _ = provider.generate_text(
            system_prompt="sys",
            user_prompt="usr",
            timeout_s=0.05,
        )
        elapsed_retry_ok = time.perf_counter() - started
        assert text == "Recovered after deadline"
        assert calls_made == 2
        assert len(retries_seen) == 1
        assert elapsed_retry_ok < 0.35

        http_opt = captured_http_options[0]
        assert http_opt is not None
        assert http_opt.timeout == 50
        assert http_opt.retry_options is not None
        assert http_opt.retry_options.attempts == 1

        monkeypatch.setattr(
            gemini_mod.genai,
            "Client",
            lambda **_kw: _ClientWrapper(_AlwaysSlowModels()),
        )
        failing_provider = GeminiProvider(
            api_key="fake-key",
            model_name="gemini-2.5-flash-lite",
            max_retries=1,
            base_delay_s=0.0,
        )
        started_fail = time.perf_counter()
        with pytest.raises(GatewayTimeoutError) as timeout_exc:
            failing_provider.generate_text(
                system_prompt="sys",
                user_prompt="usr",
                timeout_s=0.05,
            )
        elapsed_fail = time.perf_counter() - started_fail
        assert timeout_exc.value.code == "LLM_TIMEOUT"
        assert elapsed_fail < 0.35
    finally:
        release_slow_calls.set()


def test_llm_rate_limiter_sliding_window_and_wait_notifications() -> None:
    from app.llm.rate_limit import LLMRateLimiter

    now = 0.0
    sleeps: list[float] = []
    waits: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = LLMRateLimiter(
        max_requests_per_minute=3,
        window_s=60.0,
        clock=fake_clock,
        sleep_fn=fake_sleep,
        on_wait=waits.append,
    )

    assert limiter.acquire() == 0.0
    now = 10.0
    assert limiter.acquire() == 0.0
    now = 20.0
    assert limiter.acquire() == 0.0
    assert limiter.recorded_count() == 3
    assert sleeps == []

    slept_4 = limiter.acquire()
    assert slept_4 == pytest.approx(40.0)
    assert now == pytest.approx(60.0)
    assert sleeps == [pytest.approx(40.0)]
    assert waits == [pytest.approx(40.0)]

    slept_5 = limiter.acquire()
    assert slept_5 == pytest.approx(10.0)
    assert now == pytest.approx(70.0)
    assert limiter.recorded_count() == 3


def test_gemini_rate_limiter_counts_retries_and_honors_429_delay_and_daily_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.llm import gemini as gemini_mod
    from app.llm.rate_limit import LLMRateLimiter

    now = 0.0
    sleeps: list[float] = []
    waits: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    class _FakeUsage:
        prompt_token_count = 4
        candidates_token_count = 2
        total_token_count = 6

    class _FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text
            self.usage_metadata = _FakeUsage()

    class _FakeModels:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = outcomes

        def generate_content(self, **_kwargs: Any) -> _FakeResponse:
            nxt = self._outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return _FakeResponse(str(nxt))

    class _FakeClient:
        def __init__(self, outcomes: list[Any]) -> None:
            self.models = _FakeModels(outcomes)

    outcomes: list[Any] = [
        genai_errors.APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded for GenerateRequestsPerMinute. Please retry in 55s.",
                }
            },
        ),
        "ok-after-rpm",
        genai_errors.APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Rate limit exceeded.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "120s",
                        }
                    ],
                }
            },
        ),
        "ok-after-cap",
    ]
    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **_kw: _FakeClient(outcomes))

    limiter = LLMRateLimiter(
        max_requests_per_minute=3,
        window_s=60.0,
        clock=fake_clock,
        sleep_fn=fake_sleep,
        on_wait=waits.append,
    )
    provider = GeminiProvider(
        api_key="fake-key",
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        base_delay_s=0.5,
        sleep_fn=fake_sleep,
        on_wait=waits.append,
        rate_limiter=limiter,
    )

    text1, _ = provider.generate_text(system_prompt="s", user_prompt="u", timeout_s=5)
    assert text1 == "ok-after-rpm"
    assert sleeps[0] == pytest.approx(56.0)
    assert limiter.recorded_count() == 2

    text2, _ = provider.generate_text(system_prompt="s", user_prompt="u", timeout_s=5)
    assert text2 == "ok-after-cap"
    assert sleeps[1] == pytest.approx(90.0)
    assert waits[:2] == [pytest.approx(56.0), pytest.approx(90.0)]

    daily_calls = 0

    class _DailyModels:
        def generate_content(self, **_kwargs: Any) -> _FakeResponse:
            nonlocal daily_calls
            daily_calls += 1
            raise genai_errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel.",
                    }
                },
            )

    class _DailyClient:
        def __init__(self) -> None:
            self.models = _DailyModels()

    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **_kw: _DailyClient())
    sleeps_before_daily = len(sleeps)
    daily_provider = GeminiProvider(
        api_key="fake-key",
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        base_delay_s=0.5,
        sleep_fn=fake_sleep,
        on_wait=waits.append,
        max_requests_per_minute=10,
    )
    with pytest.raises(UpstreamLLMError, match="daily quota exceeded"):
        daily_provider.generate_text(system_prompt="s", user_prompt="u", timeout_s=5)
    assert daily_calls == 1
    assert len(sleeps) == sleeps_before_daily


def test_openai_compat_rate_limit_headers_and_daily_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.llm import openai_compat as compat_mod

    sleeps: list[float] = []

    class _FakeResp:
        def __init__(
            self,
            status_code: int,
            body: dict[str, Any],
            text: str = "",
            headers: dict[str, str] | None = None,
        ) -> None:
            self.status_code = status_code
            self._body = body
            self.text = text
            self.headers = headers or {}

        def json(self) -> dict[str, Any]:
            return self._body

    responses = [
        _FakeResp(429, {}, "rate limit", headers={"Retry-After": "40"}),
        _FakeResp(200, {"choices": [{"message": {"content": "ok"}}], "usage": {}}),
        _FakeResp(429, {}, "Daily limit reached (requests per day)."),
    ]
    monkeypatch.setattr(compat_mod.httpx, "post", lambda *_a, **_kw: responses.pop(0))

    provider = OpenAICompatProvider(
        api_key="k",
        model_name="m",
        base_url="https://example.invalid/v1",
        max_retries=2,
        base_delay_s=0.5,
        sleep_fn=sleeps.append,
        max_requests_per_minute=10,
    )
    text, _ = provider.generate_text(system_prompt="s", user_prompt="u", timeout_s=5)
    assert text == "ok"
    assert sleeps == [pytest.approx(41.0)]

    with pytest.raises(UpstreamLLMError, match="daily quota exceeded"):
        provider.generate_text(system_prompt="s", user_prompt="u", timeout_s=5)
    assert len(sleeps) == 1


def test_attrition_top1_insights_behavior(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app.analytics.facts import build_facts_from_query
    from app.analytics.insights import generate_grounded_insights, verify_insight_template
    from app.ingestion.cleaner import clean_table
    from app.ingestion.loader import load_csv_table
    from app.ingestion.profiler import profile_dataframe
    from app.llm.fake import FakeLLM
    from app.main import create_app
    from app.schemas.analytics import InsightDraft, InsightList
    from app.schemas.plan import ChartSpec

    columns = ["department", "headcount", "leavers", "attrition_rate"]
    top1_rows = [["Sales", 40, 12, 30.0]]

    facts_no_overall = build_facts_from_query(columns, top1_rows, set())
    assert len(facts_no_overall) == 1
    assert facts_no_overall[0].label == "Sales attrition rate"

    no_overall_llm = FakeLLM(
        insight_responses=[
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="Sales shows typical levels at {f1}.",
                        fact_ids=["f1"],
                    )
                ]
            )
        ]
    )
    rendered_no_overall, _ = generate_grounded_insights(
        facts_no_overall,
        no_overall_llm,
        timeout_s=5,
        query_result_scope="single_row",
    )
    assert len(no_overall_llm.calls) == 0
    assert rendered_no_overall
    assert all(item.source == "fallback" for item in rendered_no_overall)
    assert rendered_no_overall[0].text == "Sales attrition rate is 30.0%."
    assert "typical levels" not in rendered_no_overall[0].text.lower()

    top2_rows = [["Sales", 40, 12, 30.0], ["HR", 10, 2, 20.0]]
    top2_facts = build_facts_from_query(
        columns,
        top2_rows,
        set(),
        code="SELECT department, headcount, leavers, attrition_rate FROM data LIMIT 2",
    )
    top2_llm = FakeLLM(insight_responses=[])
    rendered_top2, _ = generate_grounded_insights(
        top2_facts,
        top2_llm,
        timeout_s=5,
        query_result_scope="top_n",
    )
    assert len(top2_llm.calls) == 0
    assert all(item.source == "fallback" for item in rendered_top2)

    hr_bytes = (Path(__file__).resolve().parent.parent / "fixtures" / "hr.csv").read_bytes()
    raw_hr = load_csv_table(hr_bytes, max_rows=5000, max_columns=200)
    cleaned_hr, cleaning_meta = clean_table(raw_hr)
    hr_profile = profile_dataframe(cleaned_hr, cleaning_meta.column_map)
    top1_sql = (
        "SELECT department, COUNT(*) AS headcount, "
        "SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) AS leavers, "
        "ROUND(SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) "
        "AS attrition_rate FROM data GROUP BY department ORDER BY attrition_rate DESC LIMIT 1"
    )
    facts_with_overall = build_facts_from_query(
        columns,
        top1_rows,
        set(),
        profile=hr_profile,
        code=top1_sql,
    )
    assert len(facts_with_overall) == 2
    assert facts_with_overall[0].label == "Sales attrition rate"
    assert facts_with_overall[1].label == "overall attrition rate"
    assert facts_with_overall[1].value == pytest.approx(17.0)
    assert facts_with_overall[1].n == 200

    bad_typical = InsightDraft(
        type="observation",
        template="{f1_label} is at typical levels of {f1}.",
        fact_ids=["f1"],
    )
    assert (
        verify_insight_template(
            bad_typical,
            {f.id: f for f in facts_with_overall},
        )
        is not None
    )

    retry_llm = FakeLLM(
        insight_responses=[
            InsightList(insights=[bad_typical]),
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="{f1_label} ({f1}) exceeds {f2_label} ({f2}).",
                        fact_ids=["f1", "f2"],
                    )
                ]
            ),
        ]
    )
    rendered_cmp, _ = generate_grounded_insights(
        facts_with_overall,
        retry_llm,
        timeout_s=5,
        query_result_scope="single_row",
    )
    assert len(retry_llm.calls) == 2
    assert len(rendered_cmp) == 1
    assert rendered_cmp[0].source == "model"
    assert rendered_cmp[0].text == (
        "Sales attrition rate (30.0%) exceeds overall attrition rate (17.0%)."
    )

    always_bad_llm = FakeLLM(
        insight_responses=[
            InsightList(insights=[bad_typical]),
            InsightList(insights=[bad_typical]),
        ]
    )
    rendered_fallback, _ = generate_grounded_insights(
        facts_with_overall,
        always_bad_llm,
        timeout_s=5,
        query_result_scope="single_row",
    )
    assert rendered_fallback[0].source == "fallback"
    assert rendered_fallback[0].text == (
        "Sales attrition rate is 30.0% compared to overall attrition rate of 17.0%."
    )

    app_settings = Settings(
        _env_file=None,
        api_key="test-key",
        data_dir=tmp_path / "data",
        llm_provider="fake",
        llm_model="fake-model",
    )
    app = create_app(settings=app_settings)
    app.state.llm_provider = FakeLLM(
        structured_responses=[
            AnalysisPlan(
                intent="query",
                engine="sql",
                code=top1_sql,
                chart=ChartSpec(type="bar", x="department", y="attrition_rate", title="Top 1"),
            )
        ],
        insight_responses=[
            InsightList(
                insights=[
                    InsightDraft(
                        type="observation",
                        template="{f1_label} is {f1} versus {f2_label} of {f2}.",
                        fact_ids=["f1", "f2"],
                    )
                ]
            )
        ],
    )
    headers = {"X-API-Key": "test-key", "X-Session-ID": "sess-top1"}
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=headers,
            files={"file": ("hr.csv", hr_bytes, "text/csv")},
        )
        assert up.status_code == 200
        ask_resp = client.post(
            f"/api/v1/datasets/{up.json()['dataset_id']}/ask",
            headers=headers,
            json={"question": "Which department has the highest attrition rate?"},
        )
        assert ask_resp.status_code == 200
        body = ask_resp.json()
        assert body["insights"][0]["source"] == "model"
        assert "30.0%" in body["insights"][0]["text"]
        assert "17.0%" in body["insights"][0]["text"]
        assert "typical levels" not in body["insights"][0]["text"].lower()
