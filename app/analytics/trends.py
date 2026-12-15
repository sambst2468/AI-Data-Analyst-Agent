import calendar
import json
import math
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import kendalltau, theilslopes

from app.errors import UnprocessableError
from app.schemas.analytics import TimeAnomaly, TrendPoint, TrendsResponse
from app.schemas.dataset import DatasetProfile

_MIN_TREND_PERIODS = 8
_MODIFIED_Z_THRESHOLD = 3.5
_MAD_FALLBACK_SCALE = 1.253314


def _resolve_aggregation(
    dates: pd.Series,
    requested: Literal["auto", "day", "week", "month"],
) -> Literal["day", "week", "month"]:
    if requested != "auto":
        return requested
    unique_dates = dates.drop_duplicates().sort_values()
    if len(unique_dates) < 2:
        return "day"
    median_gap_days = float(unique_dates.diff().dropna().dt.days.median())
    span_days = int((unique_dates.iloc[-1] - unique_dates.iloc[0]).days)
    if median_gap_days >= 25.0 or span_days > 180:
        return "month"
    if median_gap_days >= 6.0 or span_days > 45:
        return "week"
    return "day"


def _period_key(ts: pd.Timestamp, aggregation: Literal["day", "week", "month"]) -> str:
    if aggregation == "month":
        return ts.strftime("%Y-%m")
    if aggregation == "week":
        week_start = ts - pd.Timedelta(days=int(ts.weekday()))
        return week_start.strftime("%Y-%m-%d")
    return ts.strftime("%Y-%m-%d")


def _detect_partial_periods(
    dates: pd.Series,
    period_labels: list[str],
    aggregation: Literal["day", "week", "month"],
) -> list[str]:
    if len(period_labels) < 2 or aggregation == "day":
        return []
    counts = dates.groupby(period_labels).size()
    if int(counts.max()) <= 1:
        return []

    partials: list[str] = []
    first_period = period_labels[0]
    last_period = period_labels[-1]
    first_dt = pd.Timestamp(dates.iloc[0])
    last_dt = pd.Timestamp(dates.iloc[-1])

    if aggregation == "month":
        if first_dt.day > 1:
            partials.append(first_period)
        days_in_last = calendar.monthrange(last_dt.year, last_dt.month)[1]
        if last_dt.day < days_in_last and last_period not in partials:
            partials.append(last_period)
    elif aggregation == "week":
        if first_dt.weekday() > 0:
            partials.append(first_period)
        if last_dt.weekday() < 6 and last_period not in partials:
            partials.append(last_period)

    return partials


def _compute_residual_z_scores(residuals: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    median_r = float(np.median(residuals))
    abs_dev = np.abs(residuals - median_r)
    mad = float(np.median(abs_dev))
    if mad > 0.0:
        return 0.6745 * abs_dev / mad
    mean_abs_dev = float(np.mean(abs_dev))
    if mean_abs_dev > 0.0:
        return abs_dev / (_MAD_FALLBACK_SCALE * mean_abs_dev)
    return np.zeros_like(residuals, dtype=float)


def _build_trend_chart(
    points: list[TrendPoint],
    anomalies: list[TimeAnomaly],
    value_column: str,
    aggregation: str,
) -> dict[str, Any]:
    periods = [pt.period for pt in points]
    values = [pt.value for pt in points]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=periods, y=values, mode="lines+markers", name=value_column))
    if any(pt.trend_value is not None for pt in points):
        figure.add_trace(
            go.Scatter(
                x=periods,
                y=[pt.trend_value for pt in points],
                mode="lines",
                name="Trend line",
                line={"dash": "dash"},
            )
        )
    if anomalies:
        figure.add_trace(
            go.Scatter(
                x=[item.period for item in anomalies],
                y=[item.value for item in anomalies],
                mode="markers+text",
                name="Unusual values",
                text=[item.period for item in anomalies],
                textposition="top center",
                textfont={"color": "#991b1b", "size": 10},
                marker={"size": 11, "color": "#dc2626", "symbol": "circle"},
                cliponaxis=False,
            )
        )
    figure.update_layout(
        title=f"{value_column} trend ({aggregation})",
        xaxis_title=f"Period ({aggregation})",
        yaxis={
            "title": value_column,
            "separatethousands": True,
            "exponentformat": "none",
        },
        template="plotly_white",
    )
    payload: dict[str, Any] = json.loads(figure.to_json())
    return payload


def detect_trends(
    dataframe: pd.DataFrame,
    profile: DatasetProfile,
    *,
    date_column: str,
    value_column: str,
    aggregation: Literal["auto", "day", "week", "month"] = "auto",
) -> TrendsResponse:
    """Detect deterministic trend direction, slope, significance, and residual anomalies."""
    available = set(dataframe.columns)
    if date_column not in available:
        raise UnprocessableError(
            f"Unknown date column '{date_column}'.",
            code="UNKNOWN_COLUMN",
        )
    if value_column not in available:
        raise UnprocessableError(
            f"Unknown value column '{value_column}'.",
            code="UNKNOWN_COLUMN",
        )

    profile_by_name = {col.name: col for col in profile.columns}
    val_prof = profile_by_name.get(value_column)
    if val_prof is None or val_prof.inferred_type not in {"integer", "float"}:
        raise UnprocessableError(
            f"Value column '{value_column}' must be numeric.",
            code="INVALID_COLUMN_TYPE",
        )

    raw_dates = dataframe[date_column]
    if pd.api.types.is_datetime64_any_dtype(raw_dates):
        parsed_dates = raw_dates
    else:
        parsed_dates = pd.to_datetime(raw_dates, format="mixed", errors="coerce")
        if int(parsed_dates.notna().sum()) == 0:
            raise UnprocessableError(
                f"Date column '{date_column}' cannot be parsed as dates.",
                code="INVALID_COLUMN_TYPE",
            )

    working = pd.DataFrame(
        {
            "_dt": parsed_dates,
            "_val": pd.to_numeric(dataframe[value_column], errors="coerce"),
        }
    ).dropna()

    if working.empty:
        chosen_agg: Literal["day", "week", "month"] = (
            "month" if aggregation == "auto" else aggregation
        )
        return TrendsResponse(
            status="not_enough_data",
            direction=None,
            aggregation=chosen_agg,
            text="Not enough data: no valid date and numeric rows found.",
        )

    working = working.sort_values("_dt").reset_index(drop=True)
    chosen_agg = _resolve_aggregation(working["_dt"], aggregation)
    period_labels = [_period_key(pd.Timestamp(ts), chosen_agg) for ts in working["_dt"]]
    working["_period"] = period_labels

    partial_periods = _detect_partial_periods(working["_dt"], period_labels, chosen_agg)

    aggregated = working.groupby("_period", sort=True)["_val"].sum().reset_index()
    periods = [str(item) for item in aggregated["_period"].tolist()]
    values = [float(item) for item in aggregated["_val"].tolist()]

    warnings: list[str] = []
    if partial_periods:
        warnings.append(f"Partial boundary period(s) flagged: {', '.join(partial_periods)}.")

    if len(periods) < _MIN_TREND_PERIODS:
        points = [TrendPoint(period=p, value=v) for p, v in zip(periods, values, strict=True)]
        return TrendsResponse(
            status="not_enough_data",
            direction=None,
            slope=None,
            p_value=None,
            aggregation=chosen_agg,
            points=points,
            partial_periods=partial_periods,
            anomalies=[],
            chart=_build_trend_chart(points, [], value_column, chosen_agg),
            text=(
                f"Not enough data: {len(periods)} {chosen_agg} period(s) found; "
                f"at least {_MIN_TREND_PERIODS} periods are required."
            ),
            warnings=warnings,
        )

    x = np.arange(len(values), dtype=float)
    y = np.array(values, dtype=float)

    ts_res = theilslopes(y, x)
    slope = round(float(ts_res.slope), 6)
    intercept = float(ts_res.intercept)

    kt_res = kendalltau(x, y)
    raw_p = float(kt_res.pvalue)
    p_value = 1.0 if math.isnan(raw_p) else raw_p

    if p_value < 0.05 and slope > 0:
        direction: Literal["increasing", "decreasing", "no_clear_trend"] = "increasing"
    elif p_value < 0.05 and slope < 0:
        direction = "decreasing"
    else:
        direction = "no_clear_trend"

    expected_vals = intercept + float(ts_res.slope) * x
    residuals = y - expected_vals
    z_scores = _compute_residual_z_scores(residuals)

    anomalies: list[TimeAnomaly] = []
    for period, actual, expected, residual, z_val in zip(
        periods,
        values,
        expected_vals.tolist(),
        residuals.tolist(),
        z_scores.tolist(),
        strict=True,
    ):
        if float(z_val) > _MODIFIED_Z_THRESHOLD:
            anomalies.append(
                TimeAnomaly(
                    period=period,
                    value=round(actual, 4),
                    expected=round(float(expected), 4),
                    residual=round(float(residual), 4),
                    z_score=round(float(z_val), 4),
                    reason=(
                        f"Unusual residual ({residual:+.2f}) with modified z-score "
                        f"{z_val:.2f} > {_MODIFIED_Z_THRESHOLD}."
                    ),
                )
            )

    min_two_cycles = {"day": 14, "week": 104, "month": 24}[chosen_agg]
    if len(periods) < min_two_cycles:
        warnings.append(
            f"Fewer than 2 full seasonal cycles ({len(periods)} < {min_two_cycles}); "
            "seasonality is not claimed."
        )

    points = [
        TrendPoint(period=p, value=round(v, 4), trend_value=round(float(exp_v), 4))
        for p, v, exp_v in zip(periods, values, expected_vals.tolist(), strict=True)
    ]

    metric_words = [part for part in value_column.strip().split("_") if part]
    metric_phrase = " ".join(metric_words) or value_column
    metric_title = metric_phrase.capitalize()
    metric_lower = metric_phrase.lower()
    p_str = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}".rstrip("0").rstrip(".")
    period_unit = chosen_agg if len(periods) == 1 else f"{chosen_agg}s"

    if direction == "no_clear_trend":
        text = (
            f"No clear trend in {metric_lower} over {len(periods)} {period_unit} "
            f"(not statistically significant, {p_str})."
        )
    else:
        change_val = abs(slope)
        text = (
            f"{metric_title} is {direction} by about {change_val:g} per {chosen_agg} "
            f"over {len(periods)} {period_unit} (statistically significant, {p_str})."
        )

    return TrendsResponse(
        status="ok",
        direction=direction,
        slope=slope,
        p_value=p_value,
        aggregation=chosen_agg,
        points=points,
        partial_periods=partial_periods,
        anomalies=anomalies,
        chart=_build_trend_chart(points, anomalies, value_column, chosen_agg),
        text=text,
        warnings=warnings,
    )
