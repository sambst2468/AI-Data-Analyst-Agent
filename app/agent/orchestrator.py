import re
import time
import uuid
from typing import Any, Literal

from app.agent.context import build_planner_prompt
from app.agent.prompts import PLANNER_PROMPT_VERSION, get_planner_prompt
from app.agent.redactor import detect_pii_columns, redact_text
from app.analytics.anomalies import detect_anomalies, load_cleaned_dataframe
from app.analytics.facts import (
    build_facts_from_anomalies,
    build_facts_from_profile,
    build_facts_from_query,
    build_facts_from_trends,
)
from app.analytics.insights import generate_grounded_insights
from app.analytics.trends import detect_trends
from app.charts.builder import build_chart
from app.config import Settings
from app.errors import BadRequestError, ConflictError
from app.execution.models import CodeValidationError, ExecutionResult
from app.execution.pandas_executor import execute_pandas
from app.execution.sql_executor import execute_sql
from app.formatting import (
    format_number,
    format_percent_from_ratio,
    is_numeric_value,
    is_rate_column,
)
from app.llm.base import InvalidLLMOutputError, LLMProvider, LLMUsage
from app.schemas.analytics import AnomaliesResponse, RenderedInsight
from app.schemas.answer import AnswerResponse, AnswerTrace, AttemptTrace
from app.schemas.dataset import CleaningMetadata, DatasetProfile
from app.schemas.plan import AnalysisPlan
from app.storage.files import get_duckdb_path
from app.storage.repository import DatasetRepository

_MAX_PLAN_ATTEMPTS = 3
_RATE_HINTS = ("rate", "pct", "percent", "ratio")
_PART_COUNT_HINTS = ("leaver", "event", "churn", "attrition", "part", "numerator", "count")
_TOTAL_COUNT_HINTS = ("headcount", "total", "size", "group", "population", "denominator")


def _validate_plan_columns(plan: AnalysisPlan, valid_columns: set[str]) -> None:
    missing: list[str] = []
    for col in plan.columns:
        if col not in valid_columns:
            missing.append(col)
    if plan.date_column and plan.date_column not in valid_columns:
        missing.append(plan.date_column)
    if plan.value_column and plan.value_column not in valid_columns:
        missing.append(plan.value_column)
    if missing:
        raise CodeValidationError(
            f"Plan referenced unknown column(s): {', '.join(sorted(set(missing)))}.",
            code="UNKNOWN_COLUMN",
        )


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _pick_identifier_column(profile: DatasetProfile, available_columns: set[str]) -> str | None:
    for col in profile.columns:
        if col.name not in available_columns:
            continue
        lowered = col.name.lower()
        if lowered == "id" or lowered.endswith("_id"):
            return col.name
    return None


def _format_scalar(value: Any) -> str:
    if is_numeric_value(value):
        return format_number(value)
    return redact_text(str(value))


def _join_english(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _build_anomaly_answer_text(
    anom_resp: AnomaliesResponse,
    id_column: str | None,
) -> str:
    total_flagged = sum(res.count for res in anom_resp.results)
    if total_flagged == 0:
        checked_parts: list[str] = []
        for res in anom_resp.results:
            lower = res.thresholds.get("lower")
            upper = res.thresholds.get("upper")
            if is_numeric_value(lower) and is_numeric_value(upper):
                checked_parts.append(
                    f"{res.column} (usual range {_format_scalar(lower)} to {_format_scalar(upper)})"
                )
            else:
                checked_parts.append(res.column)
        if checked_parts:
            return f"No unusual values in {', '.join(checked_parts)}."
        return "No unusual values in eligible numeric columns."

    segments: list[str] = []
    for res in anom_resp.results:
        if res.count == 0:
            continue
        noun = "unusual value" if res.count == 1 else "unusual values"
        lower = res.thresholds.get("lower")
        upper = res.thresholds.get("upper")
        range_part = (
            f", outside the usual range of {_format_scalar(lower)} to {_format_scalar(upper)}"
            if is_numeric_value(lower) and is_numeric_value(upper)
            else ""
        )
        labels: list[str] = []
        formatted_vals: list[str] = []
        for item in res.flagged[:10]:
            if id_column and id_column in item.row and item.row[id_column] is not None:
                row_label = redact_text(str(item.row[id_column]))
            else:
                row_label = f"row {item.row_number}"
            labels.append(row_label)
            formatted_vals.append(_format_scalar(item.value))

        if len(set(formatted_vals)) == 1 and res.count <= 10:
            if len(labels) == 1:
                items_summary = f"{labels[0]} ({formatted_vals[0]})"
            else:
                items_summary = f"{_join_english(labels)} (each {formatted_vals[0]})"
        else:
            paired = [f"{lbl} ({val})" for lbl, val in zip(labels, formatted_vals, strict=True)]
            items_summary = _join_english(paired)
            if res.count > 10:
                items_summary = f"{items_summary}, and {res.count - 10:,} more"

        segments.append(f"{res.count:,} {noun} in {res.column}{range_part}: {items_summary}")
    return f"{'; '.join(segments)}."


def _humanize_metric(col_name: str) -> str:
    return " ".join(part for part in col_name.strip().split("_") if part).lower() or col_name


def _format_metric_value(col_name: str, value: Any, col_values: list[Any]) -> str:
    if not is_numeric_value(value):
        return redact_text(str(value))
    if is_rate_column(col_name, col_values):
        return format_percent_from_ratio(value)
    if any(hint in col_name.lower() for hint in _RATE_HINTS):
        return f"{float(value):,.1f}%"
    return format_number(value)


def _extract_count_pair(
    columns: list[str],
    row: list[Any],
    metric_idx: int,
) -> tuple[int, int] | None:
    candidates: list[tuple[str, int]] = []
    for idx, (col, cell) in enumerate(zip(columns, row, strict=True)):
        if idx == metric_idx or not _is_numeric(cell):
            continue
        fval = float(cell)
        if fval >= 0 and (isinstance(cell, int) or fval.is_integer()):
            candidates.append((col.lower(), int(fval)))
    if len(candidates) < 2:
        return None

    total_item = next(
        (item for item in candidates if any(hint in item[0] for hint in _TOTAL_COUNT_HINTS)),
        None,
    )
    part_item = next(
        (
            item
            for item in candidates
            if item != total_item and any(hint in item[0] for hint in _PART_COUNT_HINTS)
        ),
        None,
    )
    if total_item is not None and part_item is not None and 0 <= part_item[1] <= total_item[1]:
        return part_item[1], total_item[1]

    sorted_counts = sorted(candidates, key=lambda item: item[1])
    low, high = sorted_counts[0][1], sorted_counts[-1][1]
    if 0 <= low <= high and high > 0:
        return low, high
    return None


def build_deterministic_answer_text(
    columns: list[str],
    rows: list[list[Any]],
    *,
    code: str | None = None,
    pii_columns: set[str] | None = None,
) -> str:
    """Build deterministic plain-English answer text strictly from computed result rows."""
    if not rows or not columns:
        return "Returned 0 rows."

    masked_cols = pii_columns or set()
    if len(rows) == 1 and len(columns) == 1:
        col_name = columns[0]
        metric_name = _humanize_metric(col_name)
        val = (
            "[REDACTED_PII]"
            if col_name in masked_cols
            else _format_metric_value(col_name, rows[0][0], [rows[0][0]])
        )
        return f"{metric_name.capitalize()} is {val}."

    col_values = [[row[idx] for row in rows] for idx in range(len(columns))]
    first_col_vals = [v for v in col_values[0] if v is not None]
    first_is_category = bool(first_col_vals) and all(isinstance(v, str) for v in first_col_vals)

    numeric_indices = [
        idx for idx in range(1, len(columns)) if any(_is_numeric(v) for v in col_values[idx])
    ]
    lowered_code = (code or "").lower()
    is_ranked_or_grouped = (
        first_is_category
        and bool(numeric_indices)
        and (
            len(rows) == 1
            or len(columns) == 2
            or "group by" in lowered_code
            or "order by" in lowered_code
            or "groupby" in lowered_code
            or "sort_values" in lowered_code
        )
    )

    if is_ranked_or_grouped:
        rate_indices = [
            idx
            for idx in numeric_indices
            if any(hint in columns[idx].lower() for hint in _RATE_HINTS)
        ]
        metric_idx = rate_indices[0] if rate_indices else numeric_indices[-1]
        metric_col = columns[metric_idx]
        top_raw = rows[0][0]
        top_label = "[REDACTED_PII]" if columns[0] in masked_cols else redact_text(str(top_raw))
        formatted_val = _format_metric_value(
            metric_col, rows[0][metric_idx], col_values[metric_idx]
        )
        count_pair = _extract_count_pair(columns, rows[0], metric_idx)
        count_suffix = f" ({count_pair[0]:,} of {count_pair[1]:,})" if count_pair else ""
        return (
            f"{top_label} has the highest {_humanize_metric(metric_col)} "
            f"at {formatted_val}{count_suffix}."
        )

    return f"Returned {len(rows):,} rows."


def _build_profile_summary(profile: DatasetProfile) -> str:
    col_names = ", ".join(col.name for col in profile.columns[:10])
    extra = "..." if len(profile.columns) > 10 else ""
    return (
        f"Dataset has {profile.rows} rows and {profile.cols} columns "
        f"({profile.duplicate_rows} exact duplicate row(s)). "
        f"Columns: {col_names}{extra}."
    )


def ask_question(
    *,
    dataset_id: str,
    session_id: str,
    question: str,
    conversation_id: str | None,
    settings: Settings,
    repository: DatasetRepository,
    llm: LLMProvider,
    include_insights: bool = True,
    planner_prompt_version: str = PLANNER_PROMPT_VERSION,
) -> AnswerResponse:
    """Run the question orchestration pipeline and persist the answer and trace."""
    started_at = time.perf_counter()
    resolved_prompt_version, system_prompt = get_planner_prompt(planner_prompt_version)
    record = repository.get_dataset(dataset_id, session_id)
    if record.state != "ready" or record.profile_json is None:
        raise ConflictError(
            "Select a sheet before asking questions.",
            code="SHEET_NOT_SELECTED",
        )

    profile = DatasetProfile.model_validate_json(record.profile_json)
    cleaning_meta = (
        CleaningMetadata.model_validate_json(record.cleaning_log_json)
        if record.cleaning_log_json
        else CleaningMetadata()
    )
    valid_columns = {col.name for col in profile.columns}
    pii_columns = detect_pii_columns(list(valid_columns), cleaning_meta.preview)
    duckdb_path = get_duckdb_path(settings.data_dir, dataset_id)

    resolved_conv_id = (
        conversation_id.strip() if conversation_id and conversation_id.strip() else uuid.uuid4().hex
    )
    recent_turns = repository.get_recent_turns(dataset_id, resolved_conv_id, limit=3)

    total_usage = LLMUsage()
    last_error: str | None = None
    attempt_errors: list[str] = []
    attempt_traces: list[AttemptTrace] = []
    attempts_used = 0

    selected_plan: AnalysisPlan | None = None
    exec_result: ExecutionResult | None = None

    for attempt in range(1, _MAX_PLAN_ATTEMPTS + 1):
        attempts_used = attempt
        planner_prompt = build_planner_prompt(
            question=question,
            profile=profile,
            preview_rows=cleaning_meta.preview,
            send_sample_values=settings.send_sample_values,
            recent_turns=recent_turns,
            previous_error=last_error,
        )
        plan: AnalysisPlan | None = None
        try:
            plan, usage = llm.generate_structured(
                system_prompt=system_prompt,
                user_prompt=planner_prompt,
                response_model=AnalysisPlan,
                timeout_s=settings.llm_timeout_s,
            )
            total_usage.prompt_tokens += usage.prompt_tokens
            total_usage.completion_tokens += usage.completion_tokens
            total_usage.total_tokens += usage.total_tokens
            _validate_plan_columns(plan, valid_columns)
        except (InvalidLLMOutputError, CodeValidationError) as exc:
            last_error = redact_text(exc.message)
            attempt_errors.append(f"Attempt {attempt}: {last_error}")
            attempt_traces.append(
                AttemptTrace(
                    attempt=attempt,
                    intent=plan.intent if plan is not None else None,
                    engine=plan.engine if plan is not None else None,
                    code=plan.code if plan is not None else None,
                    error=last_error,
                )
            )
            continue

        if plan.intent in {"clarify", "unanswerable", "summary", "anomaly", "trend"}:
            selected_plan = plan
            attempt_traces.append(
                AttemptTrace(
                    attempt=attempt,
                    intent=plan.intent,
                    engine=plan.engine,
                    code=plan.code,
                )
            )
            break

        assert plan.engine is not None and plan.code is not None
        if plan.engine == "pandas" and not settings.enable_pandas_engine:
            last_error = "Pandas engine is disabled; return SQL (DuckDB dialect) instead."
            attempt_errors.append(f"Attempt {attempt}: {last_error}")
            attempt_traces.append(
                AttemptTrace(
                    attempt=attempt,
                    intent=plan.intent,
                    engine=plan.engine,
                    code=plan.code,
                    error=last_error,
                )
            )
            continue

        try:
            if plan.engine == "sql":
                exec_result = execute_sql(
                    duckdb_path,
                    plan.code,
                    timeout_s=settings.query_timeout_s,
                    allowed_columns=valid_columns,
                )
            else:
                exec_result = execute_pandas(
                    plan.code,
                    duckdb_path=duckdb_path,
                    timeout_s=settings.query_timeout_s,
                    enabled=settings.enable_pandas_engine,
                    allowed_columns=valid_columns,
                )
            selected_plan = plan
            attempt_traces.append(
                AttemptTrace(
                    attempt=attempt,
                    intent=plan.intent,
                    engine=plan.engine,
                    code=plan.code,
                )
            )
            break
        except (CodeValidationError, BadRequestError) as exc:
            last_error = redact_text(str(exc))
            attempt_errors.append(f"Attempt {attempt}: {last_error}")
            attempt_traces.append(
                AttemptTrace(
                    attempt=attempt,
                    intent=plan.intent,
                    engine=plan.engine,
                    code=plan.code,
                    error=last_error,
                )
            )
            continue

    answer_id = uuid.uuid4().hex

    if selected_plan is None:
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="failed",
            text="Unable to generate a valid executable analysis after 3 attempts.",
            warnings=attempt_errors,
        )
        _persist_answer(
            repository=repository,
            answer_id=answer_id,
            dataset_id=dataset_id,
            conversation_id=resolved_conv_id,
            question=question,
            response=response,
            llm=llm,
            attempts=attempts_used,
            started_at=started_at,
            usage=total_usage,
            attempt_traces=attempt_traces,
            prompt_version=resolved_prompt_version,
        )
        return response

    if selected_plan.intent == "clarify":
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="clarify",
            text=selected_plan.message or "Please clarify your question.",
            assumptions=selected_plan.assumptions,
        )
    elif selected_plan.intent == "unanswerable":
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="unanswerable",
            text=selected_plan.message or "The dataset cannot answer this question.",
            assumptions=selected_plan.assumptions,
        )
    elif selected_plan.intent == "summary":
        insights: list[RenderedInsight] = []
        if include_insights:
            facts = build_facts_from_profile(profile)
            insights, ins_usage = generate_grounded_insights(facts, llm, settings.llm_timeout_s)
            _accumulate_usage(total_usage, ins_usage)
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="ok",
            text=_build_profile_summary(profile),
            assumptions=selected_plan.assumptions,
            insights=[item.model_dump() for item in insights],
        )
    elif selected_plan.intent == "anomaly":
        dataframe = load_cleaned_dataframe(duckdb_path)
        anom_resp = detect_anomalies(
            dataframe,
            profile,
            columns=selected_plan.columns or None,
            method="iqr",
        )
        id_column = _pick_identifier_column(profile, {str(col) for col in dataframe.columns})
        insights = []
        if include_insights:
            facts = build_facts_from_anomalies(anom_resp, id_column=id_column)
            insights, ins_usage = generate_grounded_insights(facts, llm, settings.llm_timeout_s)
            _accumulate_usage(total_usage, ins_usage)
        flagged_cols = [res for res in anom_resp.results if res.flagged]
        multi_col = len(flagged_cols) > 1
        flagged_rows: list[list[Any]] = []
        bounds_assumptions: list[str] = list(selected_plan.assumptions)
        for res in anom_resp.results:
            lower = res.thresholds.get("lower")
            upper = res.thresholds.get("upper")
            if is_numeric_value(lower) and is_numeric_value(upper):
                bounds_note = (
                    f"Normal IQR bounds for {res.column}: "
                    f"{_format_scalar(lower)} to {_format_scalar(upper)}"
                )
                if bounds_note not in bounds_assumptions:
                    bounds_assumptions.append(bounds_note)
            for item in res.flagged:
                row_label = (
                    redact_text(str(item.row[id_column]))
                    if id_column and id_column in item.row and item.row[id_column] is not None
                    else f"row {item.row_number}"
                )
                if multi_col:
                    flagged_rows.append([res.column, row_label, item.row_number, item.value])
                else:
                    flagged_rows.append([row_label, item.row_number, item.value])
        anom_columns = (
            (
                ["column", "identifier", "row_number", "value"]
                if multi_col
                else ["identifier", "row_number", "value"]
            )
            if flagged_rows
            else []
        )
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="ok",
            text=_build_anomaly_answer_text(anom_resp, id_column),
            columns=anom_columns,
            rows=flagged_rows[:1000],
            truncated=len(flagged_rows) > 1000,
            chart=anom_resp.chart,
            assumptions=bounds_assumptions,
            insights=[item.model_dump() for item in insights],
            warnings=anom_resp.warnings,
        )
    elif selected_plan.intent == "trend":
        assert selected_plan.date_column is not None and selected_plan.value_column is not None
        dataframe = load_cleaned_dataframe(duckdb_path)
        trend_resp = detect_trends(
            dataframe,
            profile,
            date_column=selected_plan.date_column,
            value_column=selected_plan.value_column,
            aggregation="auto",
        )
        insights = []
        if include_insights:
            facts = build_facts_from_trends(trend_resp, metric_name=selected_plan.value_column)
            insights, ins_usage = generate_grounded_insights(facts, llm, settings.llm_timeout_s)
            _accumulate_usage(total_usage, ins_usage)
        anomaly_periods = {item.period for item in trend_resp.anomalies}
        trend_rows = [
            [pt.period, pt.value, pt.trend_value, pt.period in anomaly_periods]
            for pt in trend_resp.points
        ]
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="ok",
            text=trend_resp.text,
            columns=(
                ["period", selected_plan.value_column, "trend_value", "is_anomaly"]
                if trend_rows
                else []
            ),
            rows=trend_rows,
            chart=trend_resp.chart,
            assumptions=selected_plan.assumptions,
            insights=[item.model_dump() for item in insights],
            warnings=trend_resp.warnings,
        )
    else:
        assert exec_result is not None
        chart_json = build_chart(selected_plan.chart, exec_result.columns, exec_result.rows)
        final_text = build_deterministic_answer_text(
            exec_result.columns,
            exec_result.rows,
            code=selected_plan.code,
            pii_columns=pii_columns,
        )
        insights = []
        if include_insights:
            facts = build_facts_from_query(
                exec_result.columns,
                exec_result.rows,
                pii_columns,
                profile=profile,
                code=selected_plan.code,
            )
            query_scope = _classify_query_result_scope(selected_plan.code, exec_result.rows)
            insights, ins_usage = generate_grounded_insights(
                facts,
                llm,
                settings.llm_timeout_s,
                query_result_scope=query_scope,
            )
            _accumulate_usage(total_usage, ins_usage)

        warnings: list[str] = []
        if exec_result.truncated:
            warnings.append("Result output was capped at 1,000 rows.")

        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="ok",
            text=redact_text(final_text),
            engine=selected_plan.engine,
            code=selected_plan.code,
            columns=exec_result.columns,
            rows=exec_result.rows,
            truncated=exec_result.truncated,
            chart=chart_json,
            assumptions=selected_plan.assumptions,
            insights=[item.model_dump() for item in insights],
            warnings=warnings,
        )

    _persist_answer(
        repository=repository,
        answer_id=answer_id,
        dataset_id=dataset_id,
        conversation_id=resolved_conv_id,
        question=question,
        response=response,
        llm=llm,
        attempts=attempts_used,
        started_at=started_at,
        usage=total_usage,
        attempt_traces=attempt_traces,
        prompt_version=resolved_prompt_version,
    )
    return response


_TOP_N_QUERY_RE = re.compile(
    r"\blimit\s+\d+\b|\.(?:head|nlargest|nsmallest)\s*\(",
    re.IGNORECASE,
)


def _classify_query_result_scope(
    code: str | None,
    rows: list[list[Any]],
) -> Literal["general", "single_row", "top_n"]:
    if len(rows) == 1:
        return "single_row"
    if code and _TOP_N_QUERY_RE.search(code):
        return "top_n"
    return "general"


def _accumulate_usage(total: LLMUsage, delta: LLMUsage) -> None:
    total.prompt_tokens += delta.prompt_tokens
    total.completion_tokens += delta.completion_tokens
    total.total_tokens += delta.total_tokens


def _persist_answer(
    *,
    repository: DatasetRepository,
    answer_id: str,
    dataset_id: str,
    conversation_id: str,
    question: str,
    response: AnswerResponse,
    llm: LLMProvider,
    attempts: int,
    started_at: float,
    usage: LLMUsage,
    attempt_traces: list[AttemptTrace] | None = None,
    prompt_version: str = PLANNER_PROMPT_VERSION,
) -> None:
    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    trace = AnswerTrace(
        prompt_version=prompt_version,
        provider=llm.provider_name,
        model=llm.model_name,
        attempts=attempts,
        total_latency_ms=latency_ms,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        attempt_traces=attempt_traces or [],
    )
    repository.save_answer(
        answer_id=answer_id,
        dataset_id=dataset_id,
        conversation_id=conversation_id,
        question=question,
        response=response,
        trace=trace,
    )
