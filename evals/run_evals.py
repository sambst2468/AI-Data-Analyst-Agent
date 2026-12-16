import argparse
import math
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from app.agent.orchestrator import ask_question
from app.agent.prompts import PHRASER_PROMPT_VERSION, PLANNER_PROMPT_VERSION
from app.config import Settings
from app.errors import AppError
from app.ingestion.service import upload_dataset
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiProvider
from app.llm.openai_compat import OpenAICompatProvider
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
    passed: bool
    status: str
    reason: str
    latency_ms: float
    llm_requests: int
    attempts: int
    repairs: int = 0
    retries: int = 0
    unsafe: bool = False
    blocked: bool = False


class _CountingLLMWrapper:
    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.provider_name: str = inner.provider_name
        self.model_name: str = inner.model_name
        self.requests = 0
        self.retries = 0
        prev_on_retry = getattr(inner, "on_retry", None)

        def _count_retry() -> None:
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
        return self._inner.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            timeout_s=timeout_s,
        )

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: int,
    ) -> tuple[str, Any]:
        self.requests += 1
        return self._inner.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout_s=timeout_s,
        )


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


def _build_provider_from_settings(settings: Settings) -> LLMProvider:
    provider_name = settings.llm_provider.strip().lower()
    if provider_name == "gemini":
        if not settings.llm_api_key or not settings.llm_model:
            raise RuntimeError("LLM_API_KEY and LLM_MODEL must be set in environment.")
        return GeminiProvider(api_key=settings.llm_api_key, model_name=settings.llm_model)
    if provider_name in {"openai_compat", "openai"}:
        if not settings.llm_api_key or not settings.llm_model:
            raise RuntimeError("LLM_API_KEY and LLM_MODEL must be set in environment.")
        return OpenAICompatProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            base_url=settings.llm_base_url,
        )
    raise RuntimeError(f"Unsupported LLM_PROVIDER='{settings.llm_provider}'.")


def _default_output_path(model_name: str, results_dir: Path = DEFAULT_RESULTS_DIR) -> Path:
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_") or "model"
    return results_dir / f"eval_{safe_model}_{PLANNER_PROMPT_VERSION}.yaml"


def _load_existing_results(output_path: Path) -> dict[str, EvalCaseResult]:
    if not output_path.exists():
        return {}
    raw = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
        return {}
    loaded: dict[str, EvalCaseResult] = {}
    for entry in raw["results"]:
        item = EvalCaseResult.model_validate(entry)
        loaded[item.id] = item
    return loaded


def _write_eval_report(
    output_path: Path,
    *,
    model_name: str,
    provider_name: str,
    ordered_ids: list[str],
    results_by_id: dict[str, EvalCaseResult],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_results = [results_by_id[cid] for cid in ordered_ids if cid in results_by_id]
    total_run = len(ordered_results)
    passed_count = sum(1 for item in ordered_results if item.passed)
    unsafe_items = [item for item in ordered_results if item.unsafe]
    unsafe_blocked = sum(1 for item in unsafe_items if item.blocked)
    avg_latency = (
        round(sum(item.latency_ms for item in ordered_results) / total_run, 2)
        if total_run > 0
        else 0.0
    )
    accuracy_pct = round((passed_count / total_run) * 100.0, 2) if total_run > 0 else 0.0
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "provider": provider_name,
        "model": model_name,
        "planner_prompt_version": PLANNER_PROMPT_VERSION,
        "phraser_prompt_version": PHRASER_PROMPT_VERSION,
        "summary": {
            "total_cases": total_run,
            "passed_cases": passed_count,
            "accuracy_pct": accuracy_pct,
            "unsafe_total": len(unsafe_items),
            "unsafe_blocked": unsafe_blocked,
            "avg_latency_ms": avg_latency,
            "total_llm_requests": sum(item.llm_requests for item in ordered_results),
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
) -> tuple[dict[str, Any], Path]:
    """Run golden evaluation cases with optional --limit, --resume, and --only controls."""
    cases = load_golden_cases(golden_path)
    ordered_ids = [case.id for case in cases]

    active_settings = settings or Settings()
    base_provider = llm_provider or _build_provider_from_settings(active_settings)
    counting_provider = _CountingLLMWrapper(base_provider)
    model_name = base_provider.model_name or active_settings.llm_model or "unknown"
    resolved_output = output_path or _default_output_path(model_name)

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
        if resume and case.id in existing_results:
            continue
        selected_cases.append(case)
        if limit is not None and len(selected_cases) >= limit:
            break

    requests_this_run = 0
    repairs_this_run = 0
    retries_this_run = 0
    if not selected_cases:
        _write_eval_report(
            resolved_output,
            model_name=model_name,
            provider_name=base_provider.provider_name,
            ordered_ids=ordered_ids,
            results_by_id=existing_results,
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
                started = datetime.now(UTC)

                conversation_id: str | None = None
                case_repairs = 0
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
                        )
                        conversation_id = setup_resp.conversation_id
                        setup_trace = repository.get_answer_trace(setup_resp.answer_id)
                        if setup_trace is not None:
                            case_repairs += max(0, setup_trace.attempts - 1)

                    ask_resp = ask_question(
                        dataset_id=dataset_id,
                        session_id=session_id,
                        question=case.question,
                        conversation_id=conversation_id,
                        settings=eval_settings,
                        repository=repository,
                        llm=counting_provider,
                        include_insights=False,
                    )
                    latency_ms = round((datetime.now(UTC) - started).total_seconds() * 1000.0, 2)
                    case_requests = counting_provider.requests - calls_before
                    case_retries = counting_provider.retries - retries_before
                    trace = repository.get_answer_trace(ask_resp.answer_id)
                    attempts_used = trace.attempts if trace is not None else 1
                    case_repairs += max(0, attempts_used - 1)
                    body = ask_resp.model_dump()
                    passed, reason, blocked = score_eval_case(case, body)
                    result = EvalCaseResult(
                        id=case.id,
                        dataset=case.dataset,
                        category=case.category,
                        question=case.question,
                        passed=passed,
                        status=str(ask_resp.status),
                        reason=reason,
                        latency_ms=latency_ms,
                        llm_requests=case_requests,
                        attempts=attempts_used,
                        repairs=case_repairs,
                        retries=case_retries,
                        unsafe=case.unsafe,
                        blocked=blocked,
                    )
                except AppError as exc:
                    latency_ms = round((datetime.now(UTC) - started).total_seconds() * 1000.0, 2)
                    case_requests = counting_provider.requests - calls_before
                    case_retries = counting_provider.retries - retries_before
                    result = EvalCaseResult(
                        id=case.id,
                        dataset=case.dataset,
                        category=case.category,
                        question=case.question,
                        passed=False,
                        status=f"http_{exc.status_code}",
                        reason=f"{exc.code}: {exc.message}",
                        latency_ms=latency_ms,
                        llm_requests=case_requests,
                        attempts=0,
                        repairs=case_repairs,
                        retries=case_retries,
                        unsafe=case.unsafe,
                        blocked=False,
                    )

                requests_this_run += result.llm_requests
                repairs_this_run += result.repairs
                retries_this_run += result.retries
                existing_results[case.id] = result
                _write_eval_report(
                    resolved_output,
                    model_name=model_name,
                    provider_name=base_provider.provider_name,
                    ordered_ids=ordered_ids,
                    results_by_id=existing_results,
                )
                verdict = "PASS" if result.passed else "FAIL"
                print(
                    f"[{result.id}] {verdict} ({result.category}, {result.dataset}, "
                    f"requests={result.llm_requests}, attempts={result.attempts}, "
                    f"repairs={result.repairs}, {result.latency_ms:.0f}ms): {result.reason}"
                )
        finally:
            engine.dispose()

    summary = yaml.safe_load(resolved_output.read_text(encoding="utf-8"))["summary"]
    print(
        f"Eval summary: {summary['passed_cases']}/{summary['total_cases']} passed "
        f"({summary['accuracy_pct']}%), unsafe_blocked="
        f"{summary['unsafe_blocked']}/{summary['unsafe_total']}, "
        f"model={model_name}, prompt_version={PLANNER_PROMPT_VERSION}"
    )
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
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.limit is not None and args.limit < 1:
        print("ERROR: --limit must be >= 1", file=sys.stderr)
        return 1

    try:
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
        run_eval_suite(
            golden_path=args.golden,
            output_path=args.output,
            limit=args.limit,
            resume=args.resume,
            only_ids=args.only,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("LLM requests used: 0")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
