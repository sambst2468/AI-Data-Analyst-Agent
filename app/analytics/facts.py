import re
from typing import Any, Literal

from app.agent.redactor import redact_text
from app.formatting import format_number, is_numeric_value
from app.schemas.analytics import AnomaliesResponse, FactItem, TrendsResponse
from app.schemas.dataset import DatasetProfile

_RATE_HINTS = ("rate", "pct", "percent", "ratio")
_COUNT_TOTAL_HINTS = ("headcount", "total", "size", "group_size", "population", "n")
_SQL_EQ_LITERAL_RE = re.compile(
    r"([a-zA-Z_][a-zA-Z0-9_]*)\s*={1,2}\s*(?:'([^']+)'|(\d+))",
    re.IGNORECASE,
)
_SQL_LIMIT_RE = re.compile(
    r"\blimit\s+\d+\b|\.(?:head|nlargest|nsmallest)\s*\(",
    re.IGNORECASE,
)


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
    if fact.format == "p_value" and is_numeric_value(val):
        return format_p_value(float(val))
    if fact.format == "percent" and is_numeric_value(val):
        return f"{float(val):,.1f}%"
    if fact.format == "integer" and is_numeric_value(val):
        return f"{int(val):,}"
    if fact.format == "currency" and is_numeric_value(val):
        return f"{float(val):,.2f}"
    if is_numeric_value(val):
        return format_number(val)
    return str(val)


def _resolve_overall_rate(
    *,
    columns: list[str],
    rows: list[list[Any]],
    metric_idx: int,
    col_values: list[Any],
    overall_rate: float | None,
    overall_n: int | None,
    profile: DatasetProfile | None,
    code: str | None,
) -> tuple[float, int | None] | None:
    nums = [float(v) for v in col_values if _is_numeric(v)]
    is_fraction_scale = bool(nums) and all(0.0 <= v <= 1.0 for v in nums)
    if overall_rate is not None:
        scaled = (
            float(overall_rate) * 100.0
            if is_fraction_scale and 0.0 <= overall_rate <= 1.0
            else float(overall_rate)
        )
        return round(scaled, 2), overall_n

    metric_col = columns[metric_idx]
    if profile is not None:
        profile_by_name = {col.name.lower(): col for col in profile.columns}
        if code:
            for match in _SQL_EQ_LITERAL_RE.finditer(code):
                col_key = match.group(1).lower()
                literal_val = (match.group(2) or match.group(3) or "").strip().lower()
                src_col = profile_by_name.get(col_key)
                if src_col is None:
                    continue
                non_null = profile.rows - src_col.null_count
                if non_null <= 0:
                    continue
                for entry in src_col.top_values:
                    if str(entry.get("value", "")).strip().lower() == literal_val:
                        cnt = int(entry.get("count", 0))
                        return round((cnt / non_null) * 100.0, 2), non_null

        for col in profile.columns:
            col_lower = col.name.lower()
            if (
                metric_col.lower().startswith(f"{col_lower}_")
                and col.mean is not None
                and 0.0 <= col.mean <= 1.0
                and (col.inferred_type == "boolean" or (col.min == 0 and col.max == 1))
            ):
                non_null = profile.rows - col.null_count
                return round(float(col.mean) * 100.0, 2), (non_null if non_null > 0 else None)

    has_limit = bool(code and _SQL_LIMIT_RE.search(code))
    if len(rows) > 1 and not has_limit:
        total_events = 0
        total_size = 0
        matched_rows = 0
        for row in rows:
            size_idx: int | None = None
            best_size = -1
            for idx, (col_name, cell) in enumerate(zip(columns, row, strict=True)):
                if idx == metric_idx or not _is_numeric(cell):
                    continue
                if (isinstance(cell, int) or float(cell).is_integer()) and any(
                    hint in col_name.lower() for hint in _COUNT_TOTAL_HINTS
                ):
                    ival = int(cell)
                    if ival > best_size:
                        best_size = ival
                        size_idx = idx
            if size_idx is None or best_size <= 0:
                continue
            event_val: int | None = None
            for idx, cell in enumerate(row):
                if idx in {metric_idx, size_idx} or not _is_numeric(cell):
                    continue
                if isinstance(cell, int) or float(cell).is_integer():
                    ival = int(cell)
                    if 0 <= ival <= best_size:
                        event_val = ival
                        break
            if event_val is None:
                continue
            total_events += event_val
            total_size += best_size
            matched_rows += 1
        if matched_rows == len(rows) and total_size > 0:
            return round((total_events / total_size) * 100.0, 2), total_size

    return None


def build_facts_from_query(
    columns: list[str],
    rows: list[list[Any]],
    pii_columns: set[str],
    *,
    overall_rate: float | None = None,
    overall_n: int | None = None,
    profile: DatasetProfile | None = None,
    code: str | None = None,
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
        facts = [FactItem(id="f1", label=_humanize_column(col), value=val, format=fmt)]
        if fmt == "percent":
            resolved = _resolve_overall_rate(
                columns=columns,
                rows=rows,
                metric_idx=0,
                col_values=[rows[0][0]],
                overall_rate=overall_rate,
                overall_n=overall_n,
                profile=profile,
                code=code,
            )
            if resolved is not None:
                facts.append(
                    FactItem(
                        id="f2",
                        label=f"overall {_humanize_column(col)}",
                        value=resolved[0],
                        format="percent",
                        n=resolved[1],
                    )
                )
        return facts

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
    is_rate_metric = any(hint in metric_col.lower() for hint in _RATE_HINTS)
    resolved_overall = (
        _resolve_overall_rate(
            columns=columns,
            rows=rows,
            metric_idx=metric_idx,
            col_values=col_values_by_idx[metric_idx],
            overall_rate=overall_rate,
            overall_n=overall_n,
            profile=profile,
            code=code,
        )
        if is_rate_metric
        else None
    )
    max_row_facts = 4 if resolved_overall is not None else 5

    for row in rows[:max_row_facts]:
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

    if resolved_overall is not None:
        facts.append(
            FactItem(
                id=f"f{len(facts) + 1}",
                label=f"overall {metric_label}",
                value=resolved_overall[0],
                format="percent",
                n=resolved_overall[1],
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
