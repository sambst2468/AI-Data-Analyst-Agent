import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest

from app.errors import UnprocessableError
from app.schemas.analytics import (
    AnomaliesResponse,
    ColumnAnomalyResult,
    FlaggedAnomaly,
    SkippedColumn,
)
from app.schemas.dataset import ColumnProfile, DatasetProfile

_MIN_NON_NULL_VALUES = 12
_MIN_ISOLATION_FOREST_ROWS = 100
_MODIFIED_Z_THRESHOLD = 3.5
_MAD_FALLBACK_SCALE = 1.253314


def load_cleaned_dataframe(duckdb_path: Path) -> pd.DataFrame:
    """Load the cleaned data table from a dataset's DuckDB file."""
    connection = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        return connection.execute("SELECT * FROM data").df()
    finally:
        connection.close()


def _to_json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return _to_json_safe(value.item())
    if pd.isna(value):
        return None
    return value


def _serialize_row(row_series: pd.Series) -> dict[str, Any]:
    return {str(key): _to_json_safe(val) for key, val in row_series.items()}


def _is_identifier_column(col_name: str, col_profile: ColumnProfile) -> bool:
    lowered = col_name.lower()
    if lowered == "id" or lowered.endswith("_id"):
        return True
    return col_profile.inferred_type == "text"


def _compute_modified_z_scores(values: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], str]:
    median = float(np.median(values))
    abs_dev = np.abs(values - median)
    mad = float(np.median(abs_dev))
    if mad > 0.0:
        return (0.6745 * abs_dev / mad), "mad"
    mean_abs_dev = float(np.mean(abs_dev))
    if mean_abs_dev > 0.0:
        return (abs_dev / (_MAD_FALLBACK_SCALE * mean_abs_dev)), "mean_ad_fallback"
    return np.zeros_like(values, dtype=float), "zero_dispersion"


def _build_univariate_chart(
    dataframe: pd.DataFrame,
    results: list[ColumnAnomalyResult],
) -> dict[str, Any] | None:
    if not results:
        return None
    target_col = results[0].column
    if target_col not in dataframe.columns:
        return None
    series = dataframe[target_col].dropna().astype(float)
    figure = go.Figure()
    figure.add_trace(go.Box(y=series.tolist(), name=target_col, boxpoints="outliers"))
    figure.update_layout(
        title=f"Unusual values in {target_col}",
        yaxis_title=target_col,
        template="plotly_white",
    )
    payload: dict[str, Any] = json.loads(figure.to_json())
    return payload


def detect_anomalies(
    dataframe: pd.DataFrame,
    profile: DatasetProfile,
    *,
    columns: list[str] | None = None,
    method: Literal["iqr", "modified_zscore", "isolation_forest"] = "iqr",
) -> AnomaliesResponse:
    """Detect unusual values deterministically using IQR, modified z-score, or IsolationForest."""
    work_df = dataframe.reset_index(drop=True)
    profile_by_name = {col.name: col for col in profile.columns}
    available_cols = set(work_df.columns)

    if columns is not None and len(columns) > 0:
        missing = [col for col in columns if col not in available_cols]
        if missing:
            raise UnprocessableError(
                f"Unknown column(s): {', '.join(missing)}.",
                code="UNKNOWN_COLUMN",
            )
        target_columns = list(dict.fromkeys(columns))
    else:
        target_columns = [str(col) for col in work_df.columns]

    eligible_columns: list[str] = []
    skipped: list[SkippedColumn] = []

    for col_name in target_columns:
        col_prof = profile_by_name.get(col_name)
        if col_prof is None or col_prof.inferred_type not in {"integer", "float"}:
            skipped.append(SkippedColumn(column=col_name, reason="Not a numeric column."))
            continue
        if _is_identifier_column(col_name, col_prof):
            skipped.append(SkippedColumn(column=col_name, reason="Identifier column skipped."))
            continue
        non_null = work_df[col_name].dropna()
        if len(non_null) < _MIN_NON_NULL_VALUES:
            skipped.append(SkippedColumn(column=col_name, reason="Fewer than 12 non-null values."))
            continue
        if non_null.nunique() <= 1:
            skipped.append(SkippedColumn(column=col_name, reason="Constant column."))
            continue
        eligible_columns.append(col_name)

    results: list[ColumnAnomalyResult] = []
    warnings: list[str] = []

    if method == "isolation_forest":
        if not eligible_columns:
            warnings.append("No eligible numeric columns for IsolationForest.")
            return AnomaliesResponse(
                method=method,
                results=[],
                skipped=skipped,
                chart=None,
                warnings=warnings,
            )
        complete_mask = work_df[eligible_columns].notna().all(axis=1).to_numpy(dtype=bool)
        complete_positions = [int(p) for p in np.flatnonzero(complete_mask)]
        if len(complete_positions) < _MIN_ISOLATION_FOREST_ROWS:
            warnings.append("IsolationForest requires at least 100 complete rows.")
            return AnomaliesResponse(
                method=method,
                results=[],
                skipped=skipped,
                chart=None,
                warnings=warnings,
            )
        complete_df = work_df.iloc[complete_positions][eligible_columns]
        model = IsolationForest(random_state=42, contamination="auto")
        preds = model.fit_predict(complete_df.to_numpy(dtype=float))
        flagged: list[FlaggedAnomaly] = []
        for pos, pred in zip(complete_positions, preds, strict=True):
            if int(pred) == -1:
                row_series = work_df.iloc[pos]
                flagged.append(
                    FlaggedAnomaly(
                        row_number=pos + 1,
                        value={col: _to_json_safe(row_series[col]) for col in eligible_columns},
                        reason="Model-based unusual value flag (IsolationForest, seed=42).",
                        row=_serialize_row(row_series),
                    )
                )
        results.append(
            ColumnAnomalyResult(
                column=", ".join(eligible_columns),
                thresholds={"model": "IsolationForest", "random_state": 42},
                count=len(flagged),
                flagged=flagged,
            )
        )
        return AnomaliesResponse(
            method=method,
            results=results,
            skipped=skipped,
            chart=_build_univariate_chart(work_df, results),
            warnings=warnings,
        )

    for col_name in eligible_columns:
        numeric_series = pd.to_numeric(work_df[col_name], errors="coerce")
        non_null_mask = numeric_series.notna().to_numpy(dtype=bool)
        non_null_positions = [int(p) for p in np.flatnonzero(non_null_mask)]
        values = numeric_series.iloc[non_null_positions].to_numpy(dtype=float)
        flagged_items: list[FlaggedAnomaly] = []
        thresholds: dict[str, float | str]

        if method == "iqr":
            q1 = float(np.percentile(values, 25))
            q3 = float(np.percentile(values, 75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            thresholds = {"lower": round(lower, 6), "upper": round(upper, 6), "iqr": round(iqr, 6)}
            for pos, val in zip(non_null_positions, values, strict=True):
                if val < lower or val > upper:
                    row_series = work_df.iloc[pos]
                    flagged_items.append(
                        FlaggedAnomaly(
                            row_number=pos + 1,
                            value=_to_json_safe(val),
                            reason=(
                                f"Unusual value ({val:g}) outside IQR bounds "
                                f"[{lower:.2f}, {upper:.2f}]."
                            ),
                            row=_serialize_row(row_series),
                        )
                    )
        else:
            z_scores, scale_mode = _compute_modified_z_scores(values)
            median = float(np.median(values))
            thresholds = {
                "threshold": _MODIFIED_Z_THRESHOLD,
                "median": round(median, 6),
                "scale_mode": scale_mode,
            }
            for pos, val, z_val in zip(non_null_positions, values, z_scores, strict=True):
                if float(z_val) > _MODIFIED_Z_THRESHOLD:
                    row_series = work_df.iloc[pos]
                    flagged_items.append(
                        FlaggedAnomaly(
                            row_number=pos + 1,
                            value=_to_json_safe(val),
                            reason=(
                                f"Unusual value ({val:g}) with modified z-score "
                                f"{z_val:.2f} > {_MODIFIED_Z_THRESHOLD}."
                            ),
                            row=_serialize_row(row_series),
                        )
                    )

        results.append(
            ColumnAnomalyResult(
                column=col_name,
                thresholds=thresholds,
                count=len(flagged_items),
                flagged=flagged_items,
            )
        )

    return AnomaliesResponse(
        method=method,
        results=results,
        skipped=skipped,
        chart=_build_univariate_chart(dataframe, results),
        warnings=warnings,
    )
