import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.errors import GatewayTimeoutError
from app.llm.base import (
    InvalidLLMOutputError,
    LLMUsage,
    RetryableProviderError,
    run_with_retries,
)
from app.schemas.analytics import InsightDraft, InsightList
from app.schemas.plan import AnalysisPlan, ChartSpec

TModel = TypeVar("TModel", bound=BaseModel)

FakeResponseItem = BaseModel | str | Exception | Callable[[str, str], BaseModel | str]


@dataclass(frozen=True)
class CapturedLLMCall:
    """Recorded prompt and metadata sent to FakeLLM."""

    kind: str
    system_prompt: str
    user_prompt: str
    response_model_name: str | None = None


class FakeLLM:
    """Deterministic fake LLM provider for unit and integration tests."""

    provider_name = "fake"

    def __init__(
        self,
        structured_responses: Sequence[FakeResponseItem] = (),
        text_responses: Sequence[str | Exception | Callable[[str, str], str]] = (),
        insight_responses: Sequence[FakeResponseItem] | None = None,
        model_name: str = "fake-model",
        max_retries: int = 2,
        on_retry: Callable[[], None] | None = None,
        default_structured_handler: Callable[[str, str, type[BaseModel]], BaseModel] | None = None,
    ) -> None:
        self.model_name = model_name
        self._structured_queue = list(structured_responses)
        self._text_queue = list(text_responses)
        self._insight_queue = list(insight_responses) if insight_responses is not None else None
        self._max_retries = max_retries
        self.on_retry = on_retry
        self._default_structured_handler = default_structured_handler
        self.calls: list[CapturedLLMCall] = []

    def _pop_structured_item(self, response_model: type[TModel]) -> FakeResponseItem:
        if response_model.__name__ == "InsightList":
            if self._insight_queue is not None:
                if not self._insight_queue:
                    if self._default_structured_handler is not None:
                        handler = self._default_structured_handler
                        return lambda sys_p, usr_p: handler(sys_p, usr_p, response_model)
                    raise InvalidLLMOutputError("FakeLLM insight queue exhausted.")
                return self._insight_queue.pop(0)
            if self._structured_queue and type(self._structured_queue[0]).__name__ == "InsightList":
                return self._structured_queue.pop(0)
            if self._default_structured_handler is not None:
                handler = self._default_structured_handler
                return lambda sys_p, usr_p: handler(sys_p, usr_p, response_model)
            raise InvalidLLMOutputError("No InsightList queued in FakeLLM.")
        if not self._structured_queue:
            if self._default_structured_handler is not None:
                handler = self._default_structured_handler
                return lambda sys_p, usr_p: handler(sys_p, usr_p, response_model)
            raise InvalidLLMOutputError("FakeLLM structured queue exhausted.")
        return self._structured_queue.pop(0)

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        timeout_s: int,
    ) -> tuple[TModel, LLMUsage]:
        """Return scripted structured response while recording prompt text."""
        self.calls.append(
            CapturedLLMCall(
                kind="structured",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model_name=response_model.__name__,
            )
        )

        def _invoke() -> tuple[TModel, LLMUsage]:
            item = self._pop_structured_item(response_model)
            if isinstance(item, TimeoutError):
                raise GatewayTimeoutError(
                    f"LLM provider timed out after {timeout_s}s.",
                    code="LLM_TIMEOUT",
                ) from item
            if isinstance(item, RetryableProviderError):
                raise item
            if isinstance(item, Exception):
                raise item
            raw: Any = item(system_prompt, user_prompt) if callable(item) else item
            usage = LLMUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140)
            if isinstance(raw, response_model):
                return raw, usage
            if isinstance(raw, BaseModel):
                try:
                    return response_model.model_validate(raw.model_dump()), usage
                except ValidationError as exc:
                    raise InvalidLLMOutputError(f"Schema mismatch: {exc}") from exc
            if isinstance(raw, str):
                try:
                    return response_model.model_validate_json(raw), usage
                except ValidationError as exc:
                    raise InvalidLLMOutputError(f"Invalid JSON output: {exc}") from exc
            raise InvalidLLMOutputError("Unsupported FakeLLM response type.")

        return run_with_retries(
            _invoke,
            max_retries=self._max_retries,
            base_delay_s=0.0,
            on_retry=self.on_retry,
        )

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: int,
    ) -> tuple[str, LLMUsage]:
        """Return scripted text response while recording prompt text."""
        self.calls.append(
            CapturedLLMCall(
                kind="text",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        )

        def _invoke() -> tuple[str, LLMUsage]:
            if not self._text_queue:
                return "", LLMUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70)
            item = self._text_queue.pop(0)
            if isinstance(item, TimeoutError):
                raise GatewayTimeoutError(
                    f"LLM provider timed out after {timeout_s}s.",
                    code="LLM_TIMEOUT",
                ) from item
            if isinstance(item, RetryableProviderError):
                raise item
            if isinstance(item, Exception):
                raise item
            text = item(system_prompt, user_prompt) if callable(item) else item
            return text, LLMUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70)

        return run_with_retries(
            _invoke,
            max_retries=self._max_retries,
            base_delay_s=0.0,
            on_retry=self.on_retry,
        )


def _extract_tag_block(user_prompt: str, tag: str) -> str:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", user_prompt, re.DOTALL)
    return match.group(1).strip() if match else ""


def _pick_demo_plan(user_prompt: str) -> AnalysisPlan:
    dataset_raw = _extract_tag_block(user_prompt, "dataset")
    question = _extract_tag_block(user_prompt, "question").lower()
    columns: list[dict[str, Any]] = []
    if dataset_raw:
        try:
            columns = list(json.loads(dataset_raw).get("columns", []))
        except json.JSONDecodeError:
            columns = []

    numeric_cols = [c["name"] for c in columns if c.get("type") in {"integer", "float"}]
    date_cols = [c["name"] for c in columns if c.get("type") == "datetime"]
    text_cols = [
        c
        for c in columns
        if c.get("type") == "text"
        and not str(c.get("name", "")).endswith("_id")
        and str(c.get("name", "")) != "id"
    ]

    if ("unusual" in question or "anomal" in question or "outlier" in question) and numeric_cols:
        target = next((col for col in numeric_cols if col.lower() in question), numeric_cols[0])
        return AnalysisPlan(intent="anomaly", columns=[target])

    if ("trend" in question or "over time" in question) and date_cols and numeric_cols:
        return AnalysisPlan(
            intent="trend",
            date_column=date_cols[0],
            value_column=numeric_cols[0],
        )

    if "rate" in question and len(text_cols) >= 2:
        group_col = str(text_cols[0]["name"])
        binary_col = next(
            (c for c in text_cols[1:] if int(c.get("unique_count", 0)) == 2),
            text_cols[1],
        )
        binary_name = str(binary_col["name"])
        top_vals = binary_col.get("top_values") or []
        if top_vals:
            event_val = (
                str(top_vals[-1]["value"]) if len(top_vals) >= 2 else str(top_vals[0]["value"])
            )
            safe_event_val = event_val.replace("'", "''")
            metric_name = f"{binary_name}_rate"
            sql = (
                f"SELECT {group_col}, COUNT(*) AS headcount, "
                f"SUM(CASE WHEN {binary_name} = '{safe_event_val}' THEN 1 ELSE 0 END) "
                f"AS event_count, "
                f"ROUND(AVG(CASE WHEN {binary_name} = '{safe_event_val}' THEN 1.0 ELSE 0.0 END), "
                f"4) AS {metric_name} FROM data GROUP BY {group_col} ORDER BY {metric_name} DESC"
            )
            return AnalysisPlan(
                intent="query",
                engine="sql",
                code=sql,
                chart=ChartSpec(
                    type="bar",
                    x=group_col,
                    y=metric_name,
                    title=f"{metric_name} by {group_col}",
                ),
                assumptions=[f"{metric_name} = event_count / headcount"],
            )

    if text_cols and numeric_cols:
        group_col = str(text_cols[0]["name"])
        num_col = str(numeric_cols[0])
        metric_name = f"avg_{num_col}"
        return AnalysisPlan(
            intent="query",
            engine="sql",
            code=(
                f"SELECT {group_col}, AVG({num_col}) AS {metric_name} "
                f"FROM data GROUP BY {group_col} ORDER BY {metric_name} DESC"
            ),
            chart=ChartSpec(type="bar", x=group_col, y=metric_name, title=f"Avg {num_col}"),
        )

    return AnalysisPlan(
        intent="query",
        engine="sql",
        code="SELECT COUNT(*) AS row_count FROM data",
    )


def _pick_demo_insights(user_prompt: str) -> InsightList:
    if '"id": "f1"' in user_prompt or "'id': 'f1'" in user_prompt or '"f1"' in user_prompt:
        return InsightList(
            insights=[
                InsightDraft(
                    type="observation",
                    template="The {f1_label} is {f1}.",
                    fact_ids=["f1"],
                )
            ]
        )
    return InsightList(insights=[])


def _demo_structured_handler(
    _system_prompt: str,
    user_prompt: str,
    response_model: type[BaseModel],
) -> BaseModel:
    if response_model.__name__ == "InsightList":
        return _pick_demo_insights(user_prompt)
    return _pick_demo_plan(user_prompt)


def build_demo_fake_llm() -> FakeLLM:
    """Create a schema-driven FakeLLM instance for TEST_MODE end-to-end smoke checks."""
    return FakeLLM(default_structured_handler=_demo_structured_handler)
