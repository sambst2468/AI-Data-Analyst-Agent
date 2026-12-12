from typing import Any, Literal

import pandas as pd

from app.schemas.dataset import ColumnProfile, DatasetProfile


def _infer_column_type(
    series: pd.Series,
) -> Literal["integer", "float", "boolean", "datetime", "text"]:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "text"


def _to_python_scalar(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _build_top_values(series: pd.Series, limit: int = 5) -> list[dict[str, Any]]:
    non_null = series.dropna()
    if non_null.empty:
        return []
    counts = non_null.value_counts().head(limit)
    return [{"value": _to_python_scalar(val), "count": int(cnt)} for val, cnt in counts.items()]


def profile_dataframe(
    dataframe: pd.DataFrame,
    column_map: dict[str, str],
) -> DatasetProfile:
    """Compute column statistics and overall dataset profile."""
    duplicate_rows = int(dataframe.duplicated(keep="first").sum())
    columns: list[ColumnProfile] = []

    for col_name in dataframe.columns:
        series = dataframe[str(col_name)]
        inferred_type = _infer_column_type(series)
        null_count = int(series.isna().sum())
        non_null = series.dropna()
        unique_count = int(non_null.nunique())

        col_min: float | str | None = None
        col_max: float | str | None = None
        col_mean: float | None = None
        col_median: float | None = None
        col_std: float | None = None
        date_range: dict[str, str] | None = None

        if inferred_type in ("integer", "float") and not non_null.empty:
            numeric = non_null.astype("float64")
            col_min = float(numeric.min())
            col_max = float(numeric.max())
            col_mean = round(float(numeric.mean()), 6)
            col_median = round(float(numeric.median()), 6)
            if len(numeric) >= 2:
                std_val = float(numeric.std(ddof=1))
                col_std = None if pd.isna(std_val) else round(std_val, 6)
        elif inferred_type == "datetime" and not non_null.empty:
            min_ts = pd.Timestamp(non_null.min()).isoformat()
            max_ts = pd.Timestamp(non_null.max()).isoformat()
            col_min = min_ts
            col_max = max_ts
            date_range = {"min": min_ts, "max": max_ts}

        columns.append(
            ColumnProfile(
                name=str(col_name),
                original_name=column_map.get(str(col_name), str(col_name)),
                inferred_type=inferred_type,
                null_count=null_count,
                unique_count=unique_count,
                min=col_min,
                max=col_max,
                mean=col_mean,
                median=col_median,
                std=col_std,
                top_values=_build_top_values(series),
                date_range=date_range,
            )
        )

    return DatasetProfile(
        rows=len(dataframe),
        cols=len(dataframe.columns),
        duplicate_rows=duplicate_rows,
        columns=columns,
    )
