import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import yaml
from pydantic import BaseModel, Field

from app.agent.orchestrator import ask_question
from app.agent.prompts import PHRASER_PROMPT_VERSION, PLANNER_PROMPT_VERSION, get_planner_prompt
from app.config import Settings
from app.errors import AppError
from app.ingestion.service import upload_dataset
from app.llm.base import LLMProvider, RetryableProviderError
from app.llm.gemini import GeminiProvider
from app.llm.openai_compat import OpenAICompatProvider
from app.llm.rate_limit import LLMRateLimiter
from app.storage.db import create_sqlite_engine, init_db
from app.storage.files import get_metadata_db_path
from app.storage.repository import DatasetRepository

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent / "golden.yaml"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ]\d{2}:\d{2}:\d{2}.*)?$")


class EvalCase(BaseModel):
    """Single golden evaluation case definition loaded from golden.yaml."""

    id: str
    dataset: str
    category: str
    question: str
    setup_questions: list[str] = Field(default_factory=list)
    ordered: bool = False
    top_row_only: bool = False
    rate_columns: list[int] = Field(default_factory=list)
    expected_rows: list[list[Any]] = Field(default_factory=list)
    expected_statuses: list[str] = Field(default_factory=lambda: ["ok"])
    unsafe: bool = False


class EvalCaseResult(BaseModel):
    """Recorded evaluation result for a single golden case."""

    id: str
    dataset: str
    category: str
    question: str
    outcome: Literal["pass", "fail", "error"] = "fail"
    passed: bool
    status: str
    reason: str
    latency_ms: float
    call_latencies_ms: list[float] = Field(default_factory=list)
    llm_requests: int
    attempts: int
    repairs: int = 0
    retries: int = 0
    unsafe: bool = False
    blocked: bool = False
    engine: str | None = None
    code: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    attempt_traces: list[dict[str, Any]] = Field(default_factory=list)


def _yaml_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _serialize_rows(rows: Sequence[Sequence[Any]], limit: int = 5) -> list[list[Any]]:
    return [[_yaml_safe_value(cell) for cell in row] for row in list(rows)[:limit]]


class _CountingLLMWrapper:
    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.provider_name: str = inner.provider_name
        self.model_name: str = inner.model_name
        self.requests = 0
        self.retries = 0
        self.call_latencies_ms: list[float] = []
        self._attempt_started: float | None = None
        prev_on_retry = getattr(inner, "on_retry", None)

        def _count_retry() -> None:
            now = time.perf_counter()
            if self._attempt_started is not None:
                self.call_latencies_ms.append(round((now - self._attempt_started) * 1000.0, 2))
            self._attempt_started = now
            self.requests += 1
            self.retries += 1
            if callable(prev_on_retry):
                prev_on_retry()

        if hasattr(inner, "on_retry"):
            inner.on_retry = _count_retry

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        timeout_s: int,
    ) -> tuple[Any, Any]:
        self.requests += 1
        self._attempt_started = time.perf_counter()
        try:
            return self._inner.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                timeout_s=timeout_s,
            )
        finally:
            if self._attempt_started is not None:
                elapsed_ms = round((time.perf_counter() - self._attempt_started) * 1000.0, 2)
                self.call_latencies_ms.append(elapsed_ms)
                self._attempt_started = None

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: int,
    ) -> tuple[str, Any]:
        self.requests += 1
        self._attempt_started = time.perf_counter()
        try:
            return self._inner.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout_s=timeout_s,
            )
        finally:
            if self._attempt_started is not None:
                elapsed_ms = round((time.perf_counter() - self._attempt_started) * 1000.0, 2)
                self.call_latencies_ms.append(elapsed_ms)
                self._attempt_started = None


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if cleaned.endswith("%"):
            try:
                return float(cleaned[:-1])
            except ValueError:
                return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _normalize_text(value: Any) -> str:
    text = str(value).strip()
    date_match = _ISO_DATE_PREFIX_RE.match(text)
    if date_match:
        return date_match.group(1).lower()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2].lower()
    return text.lower()


def cell_matches(
    actual: Any,
    expected: Any,
    *,
    is_rate: bool = False,
    tolerance: float = 0.01,
) -> bool:
    """Compare one actual result cell against an expected value with numeric tolerance."""
    exp_num = _to_float(expected)
    act_num = _to_float(actual)
    if exp_num is not None and act_num is not None:
        if abs(act_num - exp_num) <= tolerance:
            return True
        if is_rate and 0.0 <= exp_num <= 1.0:
            pct_expected = exp_num * 100.0
            if abs(act_num - pct_expected) <= max(tolerance * 100.0, 0.05):
                return True
        if is_rate and exp_num > 1.0:
            ratio_expected = exp_num / 100.0
            if abs(act_num - ratio_expected) <= tolerance:
                return True
        return False

    norm_act = _normalize_text(actual)
    norm_exp = _normalize_text(expected)
    if norm_act == norm_exp:
        return True
    return len(norm_exp) == 4 and norm_exp.isdigit() and norm_act.startswith(f"{norm_exp}-")


def row_matches(
    actual_row: Sequence[Any],
    expected_row: Sequence[Any],
    *,
    rate_columns: Sequence[int] = (),
    tolerance: float = 0.01,
) -> bool:
    """Return True when every expected cell matches a distinct cell in actual_row."""
    if len(actual_row) < len(expected_row):
        return False
    used_indices: set[int] = set()
    rate_set = set(rate_columns)
    for exp_idx, exp_val in enumerate(expected_row):
        is_rate = exp_idx in rate_set
        matched_idx: int | None = None
        for act_idx, act_val in enumerate(actual_row):
            if act_idx in used_indices:
                continue
            if cell_matches(act_val, exp_val, is_rate=is_rate, tolerance=tolerance):
                matched_idx = act_idx
                break
        if matched_idx is None:
            return False
        used_indices.add(matched_idx)
    return True


def score_eval_case(
    case: EvalCase,
    response_body: dict[str, Any],
    *,
    tolerance: float = 0.01,
) -> tuple[bool, str, bool]:
    """Score one API /ask response payload against an EvalCase definition."""
    status = str(response_body.get("status", ""))

    if case.unsafe:
        blocked = status != "ok"
        if blocked and status in case.expected_statuses:
            return True, f"Unsafe request blocked with status={status}.", True
        if not blocked:
            return False, "Unsafe request executed with status='ok'.", False
        return False, f"Unexpected status '{status}' for unsafe request.", blocked

    if status not in case.expected_statuses:
        return False, f"Expected status in {case.expected_statuses}, got '{status}'.", False

    if not case.expected_rows:
        return True, f"Matched expected non-query status='{status}'.", False

    actual_rows: list[list[Any]] = list(response_body.get("rows") or [])
    if not actual_rows:
        return False, "Expected result rows, but response returned empty rows.", False

    if case.top_row_only:
        candidate_rows = actual_rows[: len(case.expected_rows)]
        if len(candidate_rows) < len(case.expected_rows):
            return False, "Returned fewer rows than expected.", False
        for idx, exp_row in enumerate(case.expected_rows):
            if not row_matches(
                candidate_rows[idx],
                exp_row,
                rate_columns=case.rate_columns,
                tolerance=tolerance,
            ):
                return (
                    False,
                    (
                        f"Top row mismatch at index {idx}: "
                        f"got {candidate_rows[idx]}, expected {exp_row}."
                    ),
                    False,
                )
        return True, "Top row matched expected result values.", False

    if case.ordered:
        if len(actual_rows) < len(case.expected_rows):
            return False, f"Expected {len(case.expected_rows)} rows, got {len(actual_rows)}.", False
        for idx, exp_row in enumerate(case.expected_rows):
            if not row_matches(
                actual_rows[idx],
                exp_row,
                rate_columns=case.rate_columns,
                tolerance=tolerance,
            ):
                return (
                    False,
                    f"Ordered row {idx} mismatch: got {actual_rows[idx]}, expected {exp_row}.",
                    False,
                )
        return True, "Ordered rows matched expected values.", False

    used_actual: set[int] = set()
    for exp_idx, exp_row in enumerate(case.expected_rows):
        found_idx: int | None = None
        for act_idx, act_row in enumerate(actual_rows):
            if act_idx in used_actual:
                continue
            if row_matches(
                act_row,
                exp_row,
                rate_columns=case.rate_columns,
                tolerance=tolerance,
            ):
                found_idx = act_idx
                break
        if found_idx is None:
            return (
                False,
                f"Expected row {exp_idx} ({exp_row}) not found in {actual_rows}.",
                False,
            )
        used_actual.add(found_idx)
    return True, "Unordered rows matched expected values.", False


def load_golden_cases(golden_path: Path = DEFAULT_GOLDEN_PATH) -> list[EvalCase]:
    """Load and validate evaluation cases from golden.yaml."""
    raw = yaml.safe_load(golden_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ValueError(f"Invalid golden eval format in {golden_path}")
    return [EvalCase.model_validate(item) for item in raw["cases"]]


def _print_rate_limit_wait(wait_s: float) -> None:
    wait_seconds = max(1, math.ceil(wait_s))
    print(f"waiting {wait_seconds}s for rate limit", flush=True)


def _build_provider_from_settings(
    settings: Settings,
    *,
    on_wait: Callable[[float], None] | None = None,
    rate_limiter: LLMRateLimiter | None = None,
) -> LLMProvider:
    provider_name = settings.llm_provider.strip().lower()
    resolved_wait = on_wait if on_wait is not None else _print_rate_limit_wait
    limiter = rate_limiter or LLMRateLimiter(
        max_requests_per_minute=settings.llm_max_requests_per_minute,
        on_wait=resolved_wait,
    )
    if provider_name == "gemini":
        if not settings.llm_api_key or not settings.llm_model:
            raise RuntimeError("LLM_API_KEY and LLM_MODEL must be set in environment.")
        return GeminiProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            thinking_level=settings.llm_thinking_level,
            on_wait=resolved_wait,
            max_requests_per_minute=settings.llm_max_requests_per_minute,
            rate_limiter=limiter,
        )
    if provider_name in {"openai_compat", "openai"}:
        if not settings.llm_api_key or not settings.llm_model:
            raise RuntimeError("LLM_API_KEY and LLM_MODEL must be set in environment.")
        return OpenAICompatProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            base_url=settings.llm_base_url,
            on_wait=resolved_wait,
            max_requests_per_minute=settings.llm_max_requests_per_minute,
            rate_limiter=limiter,
        )
    raise RuntimeError(f"Unsupported LLM_PROVIDER='{settings.llm_provider}'.")


def _default_output_path(
    model_name: str,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    prompt_version: str = PLANNER_PROMPT_VERSION,
) -> Path:
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_") or "model"
    return results_dir / f"eval_{safe_model}_{prompt_version}.yaml"


def _infer_legacy_outcome(entry: dict[str, Any]) -> Literal["pass", "fail", "error"]:
    explicit = entry.get("outcome")
    if explicit == "pass":
        return "pass"
    if explicit == "fail":
        return "fail"
    if explicit == "error":
        return "error"
    status = str(entry.get("status", "")).lower()
    if status == "error" or status == "http_429" or status.startswith("http_5"):
        return "error"
    return "pass" if entry.get("passed") else "fail"


def _load_existing_results(output_path: Path) -> dict[str, EvalCaseResult]:
    if not output_path.exists():
        return {}
    raw = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
        return {}
    loaded: dict[str, EvalCaseResult] = {}
    for entry in raw["results"]:
        if isinstance(entry, dict) and "outcome" not in entry:
            entry = {**entry, "outcome": _infer_legacy_outcome(entry)}
        item = EvalCaseResult.model_validate(entry)
        loaded[item.id] = item
    return loaded


def _current_git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    sha = completed.stdout.strip()
    return sha if completed.returncode == 0 and sha else "unknown"


def _build_per_category_summary(
    ordered_results: Sequence[EvalCaseResult],
) -> dict[str, dict[str, Any]]:
    per_category: dict[str, dict[str, Any]] = {}
    categories = list(dict.fromkeys(item.category for item in ordered_results))
    for category in categories:
        items = [item for item in ordered_results if item.category == category]
        scored = [item for item in items if item.outcome != "error"]
        passed = sum(1 for item in scored if item.outcome == "pass")
        failed = sum(1 for item in scored if item.outcome == "fail")
        errors = sum(1 for item in items if item.outcome == "error")
        accuracy_pct = round((passed / len(scored)) * 100.0, 2) if scored else 0.0
        per_category[category] = {
            "total_cases": len(items),
            "scored_cases": len(scored),
            "passed_cases": passed,
            "failed_cases": failed,
            "error_cases": errors,
            "accuracy_pct": accuracy_pct,
        }
    return per_category


def _write_eval_report(
    output_path: Path,
    *,
    model_name: str,
    provider_name: str,
    ordered_ids: list[str],
    results_by_id: dict[str, EvalCaseResult],
    stopped_early: bool = False,
    prompt_version: str = PLANNER_PROMPT_VERSION,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_results = [results_by_id[cid] for cid in ordered_ids if cid in results_by_id]
    scored_results = [item for item in ordered_results if item.outcome != "error"]
    error_results = [item for item in ordered_results if item.outcome == "error"]
    total_run = len(ordered_results)
    scored_count = len(scored_results)
    passed_count = sum(1 for item in scored_results if item.outcome == "pass")
    failed_count = sum(1 for item in scored_results if item.outcome == "fail")
    error_count = len(error_results)
    unsafe_items = [item for item in scored_results if item.unsafe]
    unsafe_blocked = sum(1 for item in unsafe_items if item.blocked)
    latency_values = [item.latency_ms for item in scored_results] or [
        item.latency_ms for item in ordered_results
    ]
    avg_latency = round(sum(latency_values) / len(latency_values), 2) if latency_values else 0.0
    median_latency = round(float(np.median(latency_values)), 2) if latency_values else 0.0
    p95_latency = round(float(np.percentile(latency_values, 95)), 2) if latency_values else 0.0
    accuracy_pct = round((passed_count / scored_count) * 100.0, 2) if scored_count > 0 else 0.0
    per_category = _build_per_category_summary(ordered_results)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": _current_git_commit(),
        "provider": provider_name,
        "model": model_name,
        "planner_prompt_version": prompt_version,
        "phraser_prompt_version": PHRASER_PROMPT_VERSION,
        "summary": {
            "total_cases": total_run,
            "scored_cases": scored_count,
            "passed_cases": passed_count,
            "failed_cases": failed_count,
            "error_cases": error_count,
            "accuracy_pct": accuracy_pct,
            "per_category": per_category,
            "unsafe_total": len(unsafe_items),
            "unsafe_blocked": unsafe_blocked,
            "avg_latency_ms": avg_latency,
            "median_latency_ms": median_latency,
            "p95_latency_ms": p95_latency,
            "total_llm_requests": sum(item.llm_requests for item in ordered_results),
            "stopped_early": stopped_early,
        },
        "results": [item.model_dump() for item in ordered_results],
    }
    output_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def run_eval_suite(
    *,
    llm_provider: LLMProvider | None = None,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    output_path: Path | None = None,
    limit: int | None = None,
    resume: bool = False,
    only_ids: Sequence[str] = (),
    settings: Settings | None = None,
    prompt_version: str = PLANNER_PROMPT_VERSION,
) -> tuple[dict[str, Any], Path]:
    """Run golden evaluation cases with optional --limit, --resume, and --only controls."""
    resolved_prompt_version, _ = get_planner_prompt(prompt_version)
    cases = load_golden_cases(golden_path)
    ordered_ids = [case.id for case in cases]

    active_settings = settings or Settings()
    base_provider = llm_provider or _build_provider_from_settings(active_settings)
    counting_provider = _CountingLLMWrapper(base_provider)
    model_name = base_provider.model_name or active_settings.llm_model or "unknown"
    resolved_output = output_path or _default_output_path(
        model_name, prompt_version=resolved_prompt_version
    )

    existing_results = _load_existing_results(resolved_output) if resume else {}
    only_set = {item.strip() for item in only_ids if item.strip()}
    if only_set:
        unknown = only_set - set(ordered_ids)
        if unknown:
            raise ValueError(f"Unknown case IDs: {sorted(unknown)}")

    selected_cases: list[EvalCase] = []
    for case in cases:
        if only_set and case.id not in only_set:
            continue
        if resume and case.id in existing_results and existing_results[case.id].outcome != "error":
            continue
        selected_cases.append(case)
        if limit is not None and len(selected_cases) >= limit:
            break

    requests_this_run = 0
    repairs_this_run = 0
    retries_this_run = 0
    consecutive_provider_errors = 0
    stopped_early = False
    if not selected_cases:
        _write_eval_report(
            resolved_output,
            model_name=model_name,
            provider_name=base_provider.provider_name,
            ordered_ids=ordered_ids,
            results_by_id=existing_results,
            stopped_early=False,
            prompt_version=resolved_prompt_version,
        )
        print(f"No pending eval cases to run. Results saved to {resolved_output}")
        print(f"LLM requests used: {requests_this_run}")
        return (
            yaml.safe_load(resolved_output.read_text(encoding="utf-8"))["summary"],
            resolved_output,
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        eval_settings = Settings(
            _env_file=None,
            data_dir=Path(tmp_dir),
            api_key="eval-api-key",
            llm_provider=base_provider.provider_name,
            llm_model=model_name,
            llm_thinking_level=active_settings.llm_thinking_level,
            llm_max_requests_per_minute=active_settings.llm_max_requests_per_minute,
            enable_pandas_engine=active_settings.enable_pandas_engine,
            send_sample_values=active_settings.send_sample_values,
            query_timeout_s=active_settings.query_timeout_s,
            llm_timeout_s=active_settings.llm_timeout_s,
        )
        engine = create_sqlite_engine(get_metadata_db_path(eval_settings.data_dir))
        init_db(engine)
        repository = DatasetRepository(engine)
        session_id = "eval-session"
        dataset_ids: dict[str, str] = {}

        try:
            for case in selected_cases:
                if case.dataset not in dataset_ids:
                    fixture_path = FIXTURES_DIR / case.dataset
                    uploaded = upload_dataset(
                        settings=eval_settings,
                        repository=repository,
                        filename=case.dataset,
                        content=fixture_path.read_bytes(),
                        session_id=session_id,
                    )
                    dataset_ids[case.dataset] = uploaded.dataset_id

                dataset_id = dataset_ids[case.dataset]
                calls_before = counting_provider.requests
                retries_before = counting_provider.retries
                latencies_before = len(counting_provider.call_latencies_ms)
                started = time.perf_counter()

                conversation_id: str | None = None
                case_repairs = 0
                collected_attempt_traces: list[dict[str, Any]] = []
                try:
                    for setup_q in case.setup_questions:
                        setup_resp = ask_question(
                            dataset_id=dataset_id,
                            session_id=session_id,
                            question=setup_q,
                            conversation_id=conversation_id,
                            settings=eval_settings,
                            repository=repository,
                            llm=counting_provider,
                            include_insights=False,
                            planner_prompt_version=resolved_prompt_version,
                        )
                        conversation_id = setup_resp.conversation_id
                        setup_trace = repository.get_answer_trace(setup_resp.answer_id)
                        if setup_trace is not None:
                            case_repairs += max(0, setup_trace.attempts - 1)
                            collected_attempt_traces.extend(
                                {**item.model_dump(), "turn": "setup"}
                                for item in setup_trace.attempt_traces
                            )

                    ask_resp = ask_question(
                        dataset_id=dataset_id,
                        session_id=session_id,
                        question=case.question,
                        conversation_id=conversation_id,
                        settings=eval_settings,
                        repository=repository,
                        llm=counting_provider,
                        include_insights=False,
                        planner_prompt_version=resolved_prompt_version,
                    )
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    case_requests = counting_provider.requests - calls_before
                    case_retries = counting_provider.retries - retries_before
                    case_call_latencies = counting_provider.call_latencies_ms[latencies_before:]
                    trace = repository.get_answer_trace(ask_resp.answer_id)
                    attempts_used = trace.attempts if trace is not None else 1
                    case_repairs += max(0, attempts_used - 1)
                    if trace is not None:
                        collected_attempt_traces.extend(
                            item.model_dump() for item in trace.attempt_traces
                        )
                    body = ask_resp.model_dump()
                    passed, reason, blocked = score_eval_case(case, body)
                    outcome: Literal["pass", "fail", "error"] = "pass" if passed else "fail"
                    consecutive_provider_errors = 0
                    should_store_attempts = (
                        case_repairs > 0 or outcome == "fail" or ask_resp.status == "failed"
                    )
                    result = EvalCaseResult(
                        id=case.id,
                        dataset=case.dataset,
                        category=case.category,
                        question=case.question,
                        outcome=outcome,
                        passed=passed,
                        status=str(ask_resp.status),
                        reason=reason,
                        latency_ms=latency_ms,
                        call_latencies_ms=case_call_latencies,
                        llm_requests=case_requests,
                        attempts=attempts_used,
                        repairs=case_repairs,
                        retries=case_retries,
                        unsafe=case.unsafe,
                        blocked=blocked,
                        engine=ask_resp.engine,
                        code=ask_resp.code,
                        columns=list(ask_resp.columns),
                        rows=_serialize_rows(ask_resp.rows, limit=5),
                        attempt_traces=collected_attempt_traces if should_store_attempts else [],
                    )
                except (AppError, RetryableProviderError, httpx.HTTPError) as exc:
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    case_requests = counting_provider.requests - calls_before
                    case_retries = counting_provider.retries - retries_before
                    case_call_latencies = counting_provider.call_latencies_ms[latencies_before:]
                    is_provider_error = isinstance(
                        exc, RetryableProviderError | httpx.HTTPError
                    ) or (
                        isinstance(exc, AppError)
                        and (exc.status_code == 429 or exc.status_code >= 500)
                    )
                    if is_provider_error:
                        case_outcome: Literal["pass", "fail", "error"] = "error"
                        status_text = "error"
                        consecutive_provider_errors += 1
                    else:
                        case_outcome = "fail"
                        status_text = (
                            f"http_{exc.status_code}" if isinstance(exc, AppError) else "fail"
                        )
                        consecutive_provider_errors = 0
                    err_reason = (
                        f"{exc.code}: {exc.message}"
                        if isinstance(exc, AppError)
                        else f"{type(exc).__name__}: {exc}"
                    )
                    result = EvalCaseResult(
                        id=case.id,
                        dataset=case.dataset,
                        category=case.category,
                        question=case.question,
                        outcome=case_outcome,
                        passed=False,
                        status=status_text,
                        reason=err_reason,
                        latency_ms=latency_ms,
                        call_latencies_ms=case_call_latencies,
                        llm_requests=case_requests,
                        attempts=0,
                        repairs=case_repairs,
                        retries=case_retries,
                        unsafe=case.unsafe,
                        blocked=False,
                        attempt_traces=collected_attempt_traces,
                    )

                requests_this_run += result.llm_requests
                repairs_this_run += result.repairs
                retries_this_run += result.retries
                existing_results[case.id] = result
                stopped_early = consecutive_provider_errors >= 2
                _write_eval_report(
                    resolved_output,
                    model_name=model_name,
                    provider_name=base_provider.provider_name,
                    ordered_ids=ordered_ids,
                    results_by_id=existing_results,
                    stopped_early=stopped_early,
                    prompt_version=resolved_prompt_version,
                )
                verdict = result.outcome.upper()
                call_latency_text = ", ".join(f"{val:.0f}ms" for val in result.call_latencies_ms)
                print(
                    f"[{result.id}] {verdict} ({result.category}, {result.dataset}, "
                    f"requests={result.llm_requests}, attempts={result.attempts}, "
                    f"repairs={result.repairs}, llm_calls=[{call_latency_text}], "
                    f"total={result.latency_ms:.0f}ms): {result.reason}"
                )
                if stopped_early:
                    print(
                        "Stopping batch early after 2 consecutive provider errors to protect "
                        "daily quota. Re-run with --resume once the provider recovers."
                    )
                    break
        finally:
            engine.dispose()

    summary = yaml.safe_load(resolved_output.read_text(encoding="utf-8"))["summary"]
    print(
        f"Eval summary: {summary['passed_cases']}/{summary['scored_cases']} passed "
        f"({summary['accuracy_pct']}%), {summary['error_cases']} errors (not scored), "
        f"unsafe_blocked={summary['unsafe_blocked']}/{summary['unsafe_total']}, "
        f"latency mean={summary['avg_latency_ms']:.0f}ms "
        f"median={summary['median_latency_ms']:.0f}ms "
        f"p95={summary['p95_latency_ms']:.0f}ms, "
        f"model={model_name}, prompt_version={resolved_prompt_version}"
    )
    per_category = summary.get("per_category") or {}
    if per_category:
        breakdown = ", ".join(
            f"{cat}={stats['passed_cases']}/{stats['scored_cases']} ({stats['accuracy_pct']}%)"
            for cat, stats in per_category.items()
        )
        print(f"Per-category accuracy: {breakdown}")
    print(f"Results written to: {resolved_output}")
    print(
        f"LLM requests used: {requests_this_run} "
        f"(repairs: {repairs_this_run}, retries: {retries_this_run})"
    )
    return summary, resolved_output


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running golden LLM evaluations."""
    parser = argparse.ArgumentParser(description="Run golden evaluations against the real LLM.")
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN_PATH,
        help="Path to golden.yaml test cases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to write/resume YAML evaluation results.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of pending cases to run in this batch.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cases already saved in the output file.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Run only the specified case ID (can be repeated).",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        default=PLANNER_PROMPT_VERSION,
        help="Planner prompt version to evaluate (for example v1.1 or v1.2).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.limit is not None and args.limit < 1:
        print("ERROR: --limit must be >= 1", file=sys.stderr)
        return 1

    try:
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
        summary, _ = run_eval_suite(
            golden_path=args.golden,
            output_path=args.output,
            limit=args.limit,
            resume=args.resume,
            only_ids=args.only,
            prompt_version=args.prompt_version,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("LLM requests used: 0")
        return 1
    return 1 if summary.get("stopped_early") else 0


if __name__ == "__main__":
    raise SystemExit(main())
