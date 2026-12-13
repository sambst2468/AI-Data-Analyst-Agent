import time
import uuid
from typing import Any

from app.agent.context import build_phraser_prompt, build_planner_prompt
from app.agent.prompts import (
    PHRASER_SYSTEM_PROMPT,
    PLANNER_PROMPT_VERSION,
    PLANNER_SYSTEM_PROMPT,
)
from app.agent.redactor import detect_pii_columns, redact_text
from app.charts.builder import build_chart
from app.config import Settings
from app.errors import BadRequestError, ConflictError
from app.execution.models import CodeValidationError, ExecutionResult
from app.execution.pandas_executor import execute_pandas
from app.execution.sql_executor import execute_sql
from app.llm.base import InvalidLLMOutputError, LLMProvider, LLMUsage
from app.schemas.answer import AnswerResponse, AnswerTrace
from app.schemas.dataset import CleaningMetadata, DatasetProfile
from app.schemas.plan import AnalysisPlan
from app.storage.files import get_duckdb_path
from app.storage.repository import DatasetRepository

_MAX_PLAN_ATTEMPTS = 3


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


def _format_deterministic_summary(
    columns: list[str],
    rows: list[list[Any]],
    truncated: bool,
) -> str:
    if not rows:
        return "The query executed successfully and returned 0 rows."
    if len(rows) == 1 and len(columns) == 1:
        return f"Result ({columns[0]}): {rows[0][0]}."
    first_pairs = ", ".join(f"{col}={val}" for col, val in zip(columns, rows[0], strict=True))
    suffix = " (output capped at 1,000 rows)" if truncated else ""
    return f"Returned {len(rows)} row(s){suffix}. Top row: {first_pairs}."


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
) -> AnswerResponse:
    """Run the question orchestration pipeline and persist the answer and trace."""
    started_at = time.perf_counter()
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
        try:
            plan, usage = llm.generate_structured(
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=planner_prompt,
                response_model=AnalysisPlan,
                timeout_s=settings.llm_timeout_s,
            )
            total_usage.prompt_tokens += usage.prompt_tokens
            total_usage.completion_tokens += usage.completion_tokens
            total_usage.total_tokens += usage.total_tokens
            _validate_plan_columns(plan, valid_columns)
        except InvalidLLMOutputError as exc:
            last_error = exc.message
            continue
        except CodeValidationError as exc:
            last_error = exc.message
            continue

        if plan.intent in {"clarify", "unanswerable", "summary", "anomaly", "trend"}:
            selected_plan = plan
            break

        assert plan.engine is not None and plan.code is not None
        if plan.engine == "pandas" and not settings.enable_pandas_engine:
            last_error = "Pandas engine is disabled; return SQL (DuckDB dialect) instead."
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
            break
        except (CodeValidationError, BadRequestError) as exc:
            last_error = str(exc)
            continue

    answer_id = uuid.uuid4().hex

    if selected_plan is None:
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="failed",
            text="Unable to generate a valid executable analysis after 3 attempts.",
            warnings=[last_error] if last_error else [],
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
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="ok",
            text=_build_profile_summary(profile),
            assumptions=selected_plan.assumptions,
        )
    elif selected_plan.intent in {"anomaly", "trend"}:
        response = AnswerResponse(
            answer_id=answer_id,
            conversation_id=resolved_conv_id,
            status="ok",
            text=selected_plan.message or f"Use the /{selected_plan.intent} endpoint for analysis.",
            assumptions=selected_plan.assumptions,
        )
    else:
        assert exec_result is not None
        chart_json = build_chart(selected_plan.chart, exec_result.columns, exec_result.rows)
        phraser_prompt = build_phraser_prompt(
            question=question,
            columns=exec_result.columns,
            rows=exec_result.rows,
            assumptions=selected_plan.assumptions,
            truncated=exec_result.truncated,
            pii_columns=pii_columns,
        )
        phrased_text, phraser_usage = llm.generate_text(
            system_prompt=PHRASER_SYSTEM_PROMPT,
            user_prompt=phraser_prompt,
            timeout_s=settings.llm_timeout_s,
        )
        total_usage.prompt_tokens += phraser_usage.prompt_tokens
        total_usage.completion_tokens += phraser_usage.completion_tokens
        total_usage.total_tokens += phraser_usage.total_tokens

        final_text = phrased_text.strip() or _format_deterministic_summary(
            exec_result.columns,
            exec_result.rows,
            exec_result.truncated,
        )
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
    )
    return response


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
) -> None:
    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    trace = AnswerTrace(
        prompt_version=PLANNER_PROMPT_VERSION,
        provider=llm.provider_name,
        model=llm.model_name,
        attempts=attempts,
        total_latency_ms=latency_ms,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
    )
    repository.save_answer(
        answer_id=answer_id,
        dataset_id=dataset_id,
        conversation_id=conversation_id,
        question=question,
        response=response,
        trace=trace,
    )
