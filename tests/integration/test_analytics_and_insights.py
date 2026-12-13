from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.analytics.anomalies import _compute_modified_z_scores, detect_anomalies
from app.analytics.insights import (
    generate_grounded_insights,
    render_insight,
    verify_insight_template,
)
from app.analytics.trends import _compute_residual_z_scores, detect_trends
from app.config import Settings
from app.ingestion.cleaner import clean_table
from app.ingestion.loader import RawTable
from app.ingestion.profiler import profile_dataframe
from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.analytics import FactItem, InsightDraft, InsightList

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,
        api_key="test-key",
        data_dir=tmp_path / "data",
        llm_provider="fake",
        llm_model="fake-model",
    )
    return TestClient(create_app(settings=settings))


def _headers(session_id: str = "sess-p4") -> dict[str, str]:
    return {"X-API-Key": "test-key", "X-Session-ID": session_id}


def _upload_csv(client: TestClient, filename: str, session_id: str = "sess-p4") -> str:
    content = (FIXTURES_DIR / filename).read_bytes()
    resp = client.post(
        "/api/v1/datasets",
        headers=_headers(session_id),
        files={"file": (filename, content, "text/csv")},
    )
    assert resp.status_code == 200
    dataset_id: str = resp.json()["dataset_id"]
    return dataset_id


def test_N01_iqr_on_hr_salary_flags_exact_outliers(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        dataset_id = _upload_csv(client, "hr.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/anomalies",
            headers=_headers(),
            json={"columns": ["salary"], "method": "iqr"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["method"] == "iqr"
        assert len(data["results"]) == 1
        flagged = data["results"][0]["flagged"]
        flagged_ids = [item["row"]["employee_id"] for item in flagged]
        assert flagged_ids == ["E007", "E099", "E150"]
        assert [item["row_number"] for item in flagged] == [7, 99, 150]
        assert data["chart"] is not None


def test_N02_sales_csv_trend_slope_50_and_p_below_0_05(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        dataset_id = _upload_csv(client, "sales.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/trends",
            headers=_headers(),
            json={
                "date_column": "date",
                "value_column": "revenue",
                "aggregation": "auto",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["direction"] == "increasing"
        assert data["slope"] == pytest.approx(50.0, abs=1e-6)
        assert data["p_value"] < 0.05
        assert data["aggregation"] == "month"
        assert data["chart"] is not None


def test_N03_sales_csv_time_anomalies_only_2025_06_with_mad_zero_fallback(
    tmp_path: Path,
) -> None:
    with _make_client(tmp_path) as client:
        dataset_id = _upload_csv(client, "sales.csv")
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/trends",
            headers=_headers(),
            json={
                "date_column": "date",
                "value_column": "revenue",
                "aggregation": "month",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert [item["period"] for item in data["anomalies"]] == ["2025-06"]
        assert data["anomalies"][0]["value"] == 5000.0
        assert data["anomalies"][0]["z_score"] > 3.5

    residuals = np.array([0.0] * 17 + [3150.0] + [0.0] * 6, dtype=float)
    assert float(np.median(np.abs(residuals - float(np.median(residuals))))) == 0.0
    z_scores = _compute_residual_z_scores(residuals)
    expected_z = 3150.0 / (1.253314 * float(np.mean(residuals)))
    assert float(z_scores[17]) == pytest.approx(expected_z, rel=1e-5)
    assert all(float(z_scores[i]) == 0.0 for i in range(24) if i != 17)

    raw = RawTable(
        headers=["val"],
        rows=[[10] for _ in range(19)] + [[500]],
    )
    cleaned_df, meta = clean_table(raw)
    profile = profile_dataframe(cleaned_df, meta.column_map)
    mod_z = detect_anomalies(cleaned_df, profile, method="modified_zscore")
    assert mod_z.results[0].thresholds["scale_mode"] == "mean_ad_fallback"
    assert [item.row_number for item in mod_z.results[0].flagged] == [20]


def test_N04_constant_column_no_anomalies_no_division_error() -> None:
    raw = RawTable(
        headers=["constant_metric", "other_metric"],
        rows=[[42, i] for i in range(20)],
    )
    cleaned_df, meta = clean_table(raw)
    profile = profile_dataframe(cleaned_df, meta.column_map)

    iqr_res = detect_anomalies(cleaned_df, profile, columns=["constant_metric"], method="iqr")
    assert iqr_res.results == []
    assert iqr_res.skipped[0].column == "constant_metric"

    z_res = detect_anomalies(
        cleaned_df,
        profile,
        columns=["constant_metric"],
        method="modified_zscore",
    )
    assert z_res.results == []

    scores, mode = _compute_modified_z_scores(np.array([42.0] * 20))
    assert mode == "zero_dispersion"
    assert np.all(scores == 0.0)


def test_N05_fewer_than_8_periods_returns_not_enough_data(tmp_path: Path) -> None:
    csv_bytes = b"date,revenue\n" + b"\n".join(
        f"2024-0{m}-01,{1000 + 50 * m}".encode() for m in range(1, 7)
    )
    with _make_client(tmp_path) as client:
        up = client.post(
            "/api/v1/datasets",
            headers=_headers(),
            files={"file": ("short_sales.csv", csv_bytes, "text/csv")},
        )
        dataset_id = up.json()["dataset_id"]
        resp = client.post(
            f"/api/v1/datasets/{dataset_id}/trends",
            headers=_headers(),
            json={
                "date_column": "date",
                "value_column": "revenue",
                "aggregation": "month",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "not_enough_data"
        assert data["direction"] is None
        assert "not enough data" in data["text"].lower()


def test_N06_random_noise_fixed_seed_no_clear_trend() -> None:
    rng = np.random.default_rng(42)
    noise = rng.normal(loc=1000.0, scale=200.0, size=24)
    raw = RawTable(
        headers=["date", "metric"],
        rows=[
            [f"2024-{(i % 12) + 1:02d}-01" if i < 12 else f"2025-{(i % 12) + 1:02d}-01", float(v)]
            for i, v in enumerate(noise)
        ],
    )
    cleaned_df, meta = clean_table(raw)
    profile = profile_dataframe(cleaned_df, meta.column_map)
    trend = detect_trends(
        cleaned_df,
        profile,
        date_column="date",
        value_column="metric",
        aggregation="month",
    )
    assert trend.status == "ok"
    assert trend.direction == "no_clear_trend"
    assert "no clear trend" in trend.text.lower()


def test_G01_insight_containing_typed_number_rejected() -> None:
    facts = [
        FactItem(id="f1", label="Sales attrition rate", value=30.0, format="percent", n=40),
    ]
    bad_draft = InsightDraft(
        type="observation",
        template="{f1_label} is 30.0 percent.",
        fact_ids=["f1"],
    )
    err = verify_insight_template(bad_draft, {"f1": facts[0]})
    assert err is not None
    assert "digit" in err.lower()

    fake_llm = FakeLLM(
        structured_responses=[
            InsightList(insights=[bad_draft]),
            InsightList(insights=[bad_draft]),
        ]
    )
    rendered, _usage = generate_grounded_insights(facts, fake_llm, timeout_s=5)
    assert len(fake_llm.calls) == 2
    assert rendered
    assert rendered[0].text == "Sales attrition rate is 30.0%."
    assert rendered[0].source == "fallback"


def test_G02_insight_unknown_placeholder_rejected() -> None:
    facts = {
        "f1": FactItem(id="f1", label="Sales attrition rate", value=30.0, format="percent", n=40),
    }
    bad_draft = InsightDraft(
        type="risk",
        template="{f1_label} exceeds {f99}.",
        fact_ids=["f1", "f99"],
    )
    err = verify_insight_template(bad_draft, facts)
    assert err is not None
    assert "unknown placeholder" in err.lower()


def test_G03_hr_group_n_10_receives_small_sample_label(tmp_path: Path) -> None:
    hr_fact = FactItem(id="f1", label="HR attrition rate", value=20.0, format="percent", n=10)
    draft = InsightDraft(
        type="observation",
        template="{f1_label} is {f1}.",
        fact_ids=["f1"],
    )
    rendered = render_insight(draft, {"f1": hr_fact})
    assert rendered.source == "model"
    assert "small sample" in rendered.text.lower()
    assert "n=10" in rendered.text

    with _make_client(tmp_path) as client:
        dataset_id = _upload_csv(client, "hr.csv")
        settings = Settings(
            _env_file=None,
            api_key="test-key",
            data_dir=tmp_path / "data_hr",
            llm_provider="fake",
            llm_model="fake-model",
        )
        assert dataset_id
        assert settings.llm_provider == "fake"


def test_anomalies_and_trends_endpoint_validation_isolation_and_isolation_forest(
    tmp_path: Path,
) -> None:
    with _make_client(tmp_path) as client:
        hr_id = _upload_csv(client, "hr.csv", session_id="sess-a")

        iso_resp = client.post(
            f"/api/v1/datasets/{hr_id}/anomalies",
            headers=_headers("sess-a"),
            json={"method": "isolation_forest"},
        )
        assert iso_resp.status_code == 200
        assert iso_resp.json()["method"] == "isolation_forest"
        assert "IsolationForest" in iso_resp.json()["results"][0]["flagged"][0]["reason"]

        cross = client.post(
            f"/api/v1/datasets/{hr_id}/anomalies",
            headers=_headers("sess-b"),
            json={"method": "iqr"},
        )
        assert cross.status_code == 404

        bad_col = client.post(
            f"/api/v1/datasets/{hr_id}/anomalies",
            headers=_headers("sess-a"),
            json={"columns": ["missing"], "method": "iqr"},
        )
        assert bad_col.status_code == 422

        bad_trend_col = client.post(
            f"/api/v1/datasets/{hr_id}/trends",
            headers=_headers("sess-a"),
            json={"date_column": "salary", "value_column": "department", "aggregation": "auto"},
        )
        assert bad_trend_col.status_code == 422

        xlsx_bytes = (FIXTURES_DIR / "multi_sheet.xlsx").read_bytes()
        xlsx_up = client.post(
            "/api/v1/datasets",
            headers=_headers("sess-a"),
            files={"file": ("multi_sheet.xlsx", xlsx_bytes, "application/octet-stream")},
        )
        xlsx_id = xlsx_up.json()["dataset_id"]
        not_ready_anom = client.post(
            f"/api/v1/datasets/{xlsx_id}/anomalies",
            headers=_headers("sess-a"),
            json={"method": "iqr"},
        )
        assert not_ready_anom.status_code == 409
        not_ready_trend = client.post(
            f"/api/v1/datasets/{xlsx_id}/trends",
            headers=_headers("sess-a"),
            json={"date_column": "d", "value_column": "v", "aggregation": "auto"},
        )
        assert not_ready_trend.status_code == 409

    daily_df = pd.DataFrame(
        {
            "dt": pd.date_range("2024-01-10", periods=90, freq="D"),
            "val": np.arange(90, dtype=float) * 10.0,
        }
    )
    daily_prof = profile_dataframe(daily_df, {"dt": "dt", "val": "val"})
    daily_trend = detect_trends(
        daily_df,
        daily_prof,
        date_column="dt",
        value_column="val",
        aggregation="auto",
    )
    assert daily_trend.aggregation == "week"
    assert daily_trend.direction == "increasing"
    assert len(daily_trend.partial_periods) >= 1
