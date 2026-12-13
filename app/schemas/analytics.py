from typing import Any, Literal

from pydantic import BaseModel, Field


class AnomaliesRequest(BaseModel):
    """Request body for POST /api/v1/datasets/{id}/anomalies."""

    columns: list[str] | None = None
    method: Literal["iqr", "modified_zscore", "isolation_forest"] = "iqr"


class FlaggedAnomaly(BaseModel):
    """Single unusual row flagged by anomaly detection."""

    row_number: int
    value: Any
    reason: str
    row: dict[str, Any]


class ColumnAnomalyResult(BaseModel):
    """Anomaly detection result for a single column or multivariate group."""

    column: str
    thresholds: dict[str, float | str]
    count: int
    flagged: list[FlaggedAnomaly] = Field(default_factory=list)


class SkippedColumn(BaseModel):
    """Column excluded from anomaly detection with explanation."""

    column: str
    reason: str


class AnomaliesResponse(BaseModel):
    """Response body for POST /api/v1/datasets/{id}/anomalies."""

    method: Literal["iqr", "modified_zscore", "isolation_forest"]
    results: list[ColumnAnomalyResult] = Field(default_factory=list)
    skipped: list[SkippedColumn] = Field(default_factory=list)
    chart: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class TrendsRequest(BaseModel):
    """Request body for POST /api/v1/datasets/{id}/trends."""

    date_column: str = Field(min_length=1)
    value_column: str = Field(min_length=1)
    aggregation: Literal["auto", "day", "week", "month"] = "auto"


class TrendPoint(BaseModel):
    """Aggregated period point and fitted trend line value."""

    period: str
    value: float
    trend_value: float | None = None


class TimeAnomaly(BaseModel):
    """Unusual residual point detected along a time series."""

    period: str
    value: float
    expected: float
    residual: float
    z_score: float
    reason: str


class TrendsResponse(BaseModel):
    """Response body for POST /api/v1/datasets/{id}/trends."""

    status: Literal["ok", "not_enough_data"]
    direction: Literal["increasing", "decreasing", "no_clear_trend"] | None = None
    slope: float | None = None
    p_value: float | None = None
    aggregation: Literal["day", "week", "month"]
    points: list[TrendPoint] = Field(default_factory=list)
    partial_periods: list[str] = Field(default_factory=list)
    anomalies: list[TimeAnomaly] = Field(default_factory=list)
    chart: dict[str, Any] | None = None
    text: str
    warnings: list[str] = Field(default_factory=list)


class FactItem(BaseModel):
    """Grounded numerical or textual fact extracted from computed outputs."""

    id: str
    label: str
    value: float | int | str
    format: Literal["number", "percent", "currency", "integer", "text", "p_value"] = "number"
    n: int | None = None


class InsightDraft(BaseModel):
    """Templated insight produced by the LLM before verification and rendering."""

    type: Literal["observation", "risk", "suggested_next_step"]
    template: str
    fact_ids: list[str] = Field(default_factory=list)


class InsightList(BaseModel):
    """Structured container of up to 5 insight templates."""

    insights: list[InsightDraft] = Field(default_factory=list, max_length=5)


class RenderedInsight(BaseModel):
    """Verified and code-rendered insight returned to the user."""

    type: Literal["observation", "risk", "suggested_next_step"]
    text: str
    fact_ids: list[str] = Field(default_factory=list)
    source: Literal["model", "fallback"] = "model"
