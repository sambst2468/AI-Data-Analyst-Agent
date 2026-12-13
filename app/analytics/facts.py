from typing import Any, Literal

from app.agent.redactor import redact_text
from app.schemas.analytics import AnomaliesResponse, FactItem, TrendsResponse
from app.schemas.dataset import DatasetProfile

_RATE_HINTS = ("rate", "pct", "percent", "ratio")
_COUNT_TOTAL_HINTS = ("headcount", "total", "size", "group_size", "population", "n")


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _humanize_column(col_name: str) -> str:
    return " ".join(part for part in col_name.strip().split("_") if part).lower() or col_name


def format_p_value(p_value: float) -> str:
    """Format a p-value without ever rounding values below 0.001 to 0."""
    if p_value < 0.001:
        return "< 0.001"
    return f"{p_value:.3f}".rstrip("0").rstrip(".")


def _infer_fact_format(
    col_name: str,
    value: Any,
    col_values: list[Any],
) -> tuple[float | int | str, Literal["number", "percent", "currency", "integer", "text"]]:
    if not _is_numeric(value):
        return redact_text(str(value)), "text"
    lowered = col_name.lower()
    if any(hint in lowered for hint in _RATE_HINTS):
        nums = [float(v) for v in col_values if _is_numeric(v)]
        scaled = (
            float(value) * 100.0 if nums and all(0.0 <= v <= 1.0 for v in nums) else float(value)
        )
        return round(scaled, 2), "percent"
    if isinstance(value, int) or float(value).is_integer():
        return int(value), "integer"
    return round(float(value), 4), "number"


def _find_sample_size(columns: list[str], row: list[Any]) -> int | None:
    best_total: int | None = None
    for col, cell in zip(columns, row, strict=True):
        if not _is_numeric(cell):
            continue
        if isinstance(cell, int) or float(cell).is_integer():
            lowered = col.lower()
            val = int(cell)
            if (
                val >= 0
                and any(hint in lowered for hint in _COUNT_TOTAL_HINTS)
                and (best_total is None or val > best_total)
            ):
                best_total = val
    return best_total


def format_fact_value(fact: FactItem) -> str:
    """Format a grounded FactItem value for deterministic insight rendering."""
    val = fact.value
    if fact.format == "p_value" and _is_numeric(val):
        return format_p_value(float(val))
    if fact.format == "percent" and _is_numeric(val):
        return f"{float(val):.1f}%"
    if fact.format == "integer" and _is_numeric(val):
        return str(int(val))
    if fact.format == "currency" and _is_numeric(val):
        return f"{float(val):,.2f}"
    if _is_numeric(val):
        fval = float(val)
        if fval.is_integer():
            return str(int(fval))
        return f"{fval:.2f}".rstrip("0").rstrip(".")
    return str(val)


def build_facts_from_query(
    columns: list[str],
    rows: list[list[Any]],
    pii_columns: set[str],
) -> list[FactItem]:
    """Extract up to 5 grounded FactItems from query results without exposing PII."""
    if not columns or not rows:
        return []

    facts: list[FactItem] = []
    safe_cols = [col for col in columns if col not in pii_columns]
    if not safe_cols:
        return [FactItem(id="f1", label="returned rows", value=len(rows), format="integer")]

    if len(rows) == 1 and len(columns) == 1:
        col = columns[0]
        if col in pii_columns:
            return []
        val, fmt = _infer_fact_format(col, rows[0][0], [rows[0][0]])
        return [FactItem(id="f1", label=_humanize_column(col), value=val, format=fmt)]

    col_values_by_idx = {idx: [row[idx] for row in rows] for idx in range(len(columns))}

    metric_idx: int | None = None
    for idx, col in enumerate(columns):
        if col in pii_columns:
            continue
        if any(hint in col.lower() for hint in _RATE_HINTS) and any(
            _is_numeric(v) for v in col_values_by_idx[idx]
        ):
            metric_idx = idx
            break
    if metric_idx is None:
        for idx in range(len(columns) - 1, -1, -1):
            if columns[idx] not in pii_columns and any(
                _is_numeric(v) for v in col_values_by_idx[idx]
            ):
                metric_idx = idx
                break

    if metric_idx is None:
        return [FactItem(id="f1", label="returned rows", value=len(rows), format="integer")]

    metric_col = columns[metric_idx]
    metric_label = _humanize_column(metric_col)
    label_idx = 0 if (metric_idx != 0 and columns[0] not in pii_columns) else None

    for row in rows[:5]:
        raw_val = row[metric_idx]
        if not _is_numeric(raw_val):
            continue
        val, fmt = _infer_fact_format(metric_col, raw_val, col_values_by_idx[metric_idx])
        prefix = f"{redact_text(str(row[label_idx]))} " if label_idx is not None else ""
        sample_n = _find_sample_size(columns, row)
        fact_id = f"f{len(facts) + 1}"
        facts.append(
            FactItem(
                id=fact_id,
                label=f"{prefix}{metric_label}".strip(),
                value=val,
                format=fmt,
                n=sample_n,
            )
        )

    return facts


def build_facts_from_profile(profile: DatasetProfile) -> list[FactItem]:
    """Extract grounded FactItems from a dataset profile for summary intent."""
    facts = [
        FactItem(id="f1", label="row count", value=profile.rows, format="integer"),
        FactItem(id="f2", label="column count", value=profile.cols, format="integer"),
        FactItem(
            id="f3",
            label="exact duplicate rows",
            value=profile.duplicate_rows,
            format="integer",
        ),
    ]
    for col in profile.columns:
        if col.mean is not None and len(facts) < 6:
            facts.append(
                FactItem(
                    id=f"f{len(facts) + 1}",
                    label=f"average {_humanize_column(col.name)}",
                    value=round(col.mean, 2),
                    format="number",
                )
            )
    return facts


def build_facts_from_anomalies(
    response: AnomaliesResponse,
    *,
    id_column: str | None = None,
) -> list[FactItem]:
    """Extract grounded FactItems from anomaly detection output."""
    facts: list[FactItem] = []
    for res in response.results[:5]:
        col_label = _humanize_column(res.column)
        facts.append(
            FactItem(
                id=f"f{len(facts) + 1}",
                label=f"unusual values in {col_label}",
                value=res.count,
                format="integer",
            )
        )
        lower = res.thresholds.get("lower")
        upper = res.thresholds.get("upper")
        if (
            isinstance(lower, (int, float))
            and not isinstance(lower, bool)
            and isinstance(upper, (int, float))
            and not isinstance(upper, bool)
        ):
            facts.append(
                FactItem(
                    id=f"f{len(facts) + 1}",
                    label=f"normal {col_label} lower bound",
                    value=round(float(lower), 2),
                    format="number",
                )
            )
            facts.append(
                FactItem(
                    id=f"f{len(facts) + 1}",
                    label=f"normal {col_label} upper bound",
                    value=round(float(upper), 2),
                    format="number",
                )
            )
        if res.flagged:
            labels = [
                redact_text(str(item.row[id_column]))
                if id_column and id_column in item.row and item.row[id_column] is not None
                else f"row {item.row_number}"
                for item in res.flagged[:5]
            ]
            target_label = (
                f"flagged {_humanize_column(id_column)} records" if id_column else "flagged rows"
            )
            facts.append(
                FactItem(
                    id=f"f{len(facts) + 1}",
                    label=target_label,
                    value=", ".join(labels),
                    format="text",
                )
            )
    if not facts:
        facts.append(FactItem(id="f1", label="flagged unusual values", value=0, format="integer"))
    return facts[:6]


def build_facts_from_trends(
    response: TrendsResponse,
    *,
    metric_name: str | None = None,
) -> list[FactItem]:
    """Extract plain-language grounded FactItems from trend detection output."""
    metric_label = _humanize_column(metric_name) if metric_name else "typical"
    change_label = (
        f"{metric_label} change per {response.aggregation}"
        if metric_name
        else f"typical change per {response.aggregation}"
    )

    facts: list[FactItem] = [
        FactItem(
            id="f1",
            label="analyzed periods",
            value=len(response.points),
            format="integer",
        )
    ]
    if response.slope is not None:
        facts.append(
            FactItem(
                id="f2",
                label=change_label,
                value=round(response.slope, 4),
                format="number",
            )
        )
    if response.p_value is not None:
        facts.append(
            FactItem(
                id="f3",
                label="trend significance p-value",
                value=float(response.p_value),
                format="p_value",
            )
        )
    facts.append(
        FactItem(
            id=f"f{len(facts) + 1}",
            label="unusual periods detected",
            value=len(response.anomalies),
            format="integer",
        )
    )
    if response.anomalies:
        period_list = ", ".join(item.period for item in response.anomalies[:5])
        facts.append(
            FactItem(
                id=f"f{len(facts) + 1}",
                label="unusual period" if len(response.anomalies) == 1 else "unusual periods",
                value=period_list,
                format="text",
            )
        )
        first = response.anomalies[0]
        value_label = (
            f"{_humanize_column(metric_name)} in {first.period}"
            if metric_name
            else f"value in {first.period}"
        )
        facts.append(
            FactItem(
                id=f"f{len(facts) + 1}",
                label=value_label,
                value=round(first.value, 4),
                format="number",
            )
        )
    return facts
