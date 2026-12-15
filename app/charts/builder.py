import json
from datetime import date, datetime
from typing import Any

import plotly.graph_objects as go

from app.formatting import is_rate_column
from app.schemas.plan import ChartSpec

_NON_ADDITIVE_HINTS = (
    "rate",
    "pct",
    "percent",
    "percentage",
    "avg",
    "average",
    "mean",
    "median",
    "ratio",
    "share",
    "std",
    "min",
    "max",
)


def _is_numeric_value(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_date_value(value: Any) -> bool:
    if isinstance(value, (datetime, date)):
        return True
    if not isinstance(value, str):
        return False
    candidate = value.strip()
    if len(candidate) < 8:
        return False
    try:
        datetime.fromisoformat(candidate.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _column_kind(values: list[Any]) -> str:
    non_null = [val for val in values if val is not None]
    if not non_null:
        return "empty"
    if all(_is_numeric_value(val) for val in non_null):
        return "number"
    if all(_is_date_value(val) for val in non_null):
        return "date"
    return "category"


def _is_additive_column(column_name: str) -> bool:
    lowered = column_name.lower()
    return not any(hint in lowered for hint in _NON_ADDITIVE_HINTS)


def _infer_fallback_spec(columns: list[str], rows: list[list[Any]]) -> ChartSpec | None:
    if not columns or not rows:
        return None
    if len(rows) == 1 and len(columns) == 1:
        return None

    col_values = {col: [row[idx] for row in rows] for idx, col in enumerate(columns)}
    col_kinds = {col: _column_kind(vals) for col, vals in col_values.items()}

    numeric_cols = [col for col in columns if col_kinds[col] == "number"]
    date_cols = [col for col in columns if col_kinds[col] == "date"]
    category_cols = [col for col in columns if col_kinds[col] == "category"]

    if len(columns) == 1 and len(numeric_cols) == 1 and len(rows) > 1:
        return ChartSpec(
            type="histogram", x=numeric_cols[0], title=f"Distribution of {numeric_cols[0]}"
        )

    if date_cols and numeric_cols:
        return ChartSpec(
            type="line",
            x=date_cols[0],
            y=numeric_cols[0],
            title=f"{numeric_cols[0]} over {date_cols[0]}",
        )

    if category_cols and numeric_cols:
        return ChartSpec(
            type="bar",
            x=category_cols[0],
            y=numeric_cols[0],
            title=f"{numeric_cols[0]} by {category_cols[0]}",
        )

    if len(numeric_cols) >= 2:
        return ChartSpec(
            type="scatter",
            x=numeric_cols[0],
            y=numeric_cols[1],
            title=f"{numeric_cols[1]} vs {numeric_cols[0]}",
        )

    return None


def _is_valid_chart_spec(spec: ChartSpec, columns: list[str], rows: list[list[Any]]) -> bool:
    col_set = set(columns)
    if spec.x and spec.x not in col_set:
        return False
    if spec.y and spec.y not in col_set:
        return False
    if spec.color and spec.color not in col_set:
        return False

    if spec.type == "none":
        return True
    if spec.type == "histogram":
        return spec.x is not None
    if spec.type == "box":
        return spec.y is not None or spec.x is not None
    if spec.type in {"bar", "line", "scatter", "pie"}:
        if spec.x is None or spec.y is None:
            return False
        if spec.type == "pie":
            y_idx = columns.index(spec.y)
            y_vals = [row[y_idx] for row in rows if row[y_idx] is not None]
            if len(rows) > 6 or any(not _is_numeric_value(v) or v < 0 for v in y_vals):
                return False
        return True
    return False


def _prepare_bar_series(
    x_vals: list[Any],
    y_vals: list[Any],
    y_col: str,
) -> tuple[list[Any], list[float]]:
    paired = [
        (x, float(y))
        for x, y in zip(x_vals, y_vals, strict=True)
        if x is not None and _is_numeric_value(y)
    ]
    paired.sort(key=lambda item: item[1], reverse=True)
    if len(paired) <= 20:
        return [item[0] for item in paired], [item[1] for item in paired]

    top = paired[:20]
    rest = paired[20:]
    if _is_additive_column(y_col):
        other_total = sum(val for _, val in rest)
        top.append(("Other", other_total))
    return [item[0] for item in top], [item[1] for item in top]


def build_chart(
    spec: ChartSpec | None,
    columns: list[str],
    rows: list[list[Any]],
) -> dict[str, Any] | None:
    """Build a Plotly figure JSON dictionary from ChartSpec or deterministic shape rules."""
    if not columns or not rows:
        return None
    if len(rows) == 1 and len(columns) == 1:
        return None

    active_spec: ChartSpec | None = spec
    if active_spec is None or not _is_valid_chart_spec(active_spec, columns, rows):
        active_spec = _infer_fallback_spec(columns, rows)

    if active_spec is None or active_spec.type == "none":
        return None

    col_data = {col: [row[idx] for row in rows] for idx, col in enumerate(columns)}
    figure = go.Figure()

    if active_spec.type == "bar" and active_spec.x and active_spec.y:
        x_vals, y_vals = _prepare_bar_series(
            col_data[active_spec.x],
            col_data[active_spec.y],
            active_spec.y,
        )
        figure.add_trace(go.Bar(x=x_vals, y=y_vals, name=active_spec.y))
    elif active_spec.type == "line" and active_spec.x and active_spec.y:
        paired_line = sorted(
            zip(col_data[active_spec.x], col_data[active_spec.y], strict=True),
            key=lambda item: str(item[0]),
        )
        figure.add_trace(
            go.Scatter(
                x=[item[0] for item in paired_line],
                y=[item[1] for item in paired_line],
                mode="lines+markers",
                name=active_spec.y,
            )
        )
    elif active_spec.type == "scatter" and active_spec.x and active_spec.y:
        figure.add_trace(
            go.Scatter(
                x=col_data[active_spec.x],
                y=col_data[active_spec.y],
                mode="markers",
                name=active_spec.y,
            )
        )
    elif active_spec.type == "histogram" and active_spec.x:
        figure.add_trace(go.Histogram(x=col_data[active_spec.x], name=active_spec.x))
    elif active_spec.type == "box":
        y_key = active_spec.y or active_spec.x
        assert y_key is not None
        x_vals_box = col_data[active_spec.x] if active_spec.x and active_spec.y else None
        figure.add_trace(go.Box(x=x_vals_box, y=col_data[y_key], name=y_key))
    elif active_spec.type == "pie" and active_spec.x and active_spec.y:
        figure.add_trace(
            go.Pie(
                labels=col_data[active_spec.x],
                values=col_data[active_spec.y],
            )
        )

    yaxis_config: dict[str, Any] = {"separatethousands": True, "exponentformat": "none"}
    if (
        active_spec.type in {"bar", "line", "scatter"}
        and active_spec.y
        and is_rate_column(active_spec.y, col_data[active_spec.y])
    ):
        yaxis_config = {"tickformat": ".1%", "hoverformat": ".1%"}
    elif active_spec.type == "box":
        box_key = active_spec.y or active_spec.x
        if box_key and is_rate_column(box_key, col_data[box_key]):
            yaxis_config = {"tickformat": ".1%", "hoverformat": ".1%"}

    figure.update_layout(
        title=active_spec.title,
        xaxis_title=active_spec.x or "",
        yaxis_title=active_spec.y or "",
        yaxis=yaxis_config,
        template="plotly_white",
    )
    payload: dict[str, Any] = json.loads(figure.to_json())
    return payload
