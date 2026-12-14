import argparse
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel

from app.agent.orchestrator import ask_question
from app.config import Settings
from app.errors import AppError
from app.ingestion.service import upload_dataset
from app.llm.base import LLMProvider, LLMUsage
from app.llm.gemini import GeminiProvider
from app.llm.openai_compat import OpenAICompatProvider
from app.schemas.answer import AnswerResponse
from app.storage.db import create_sqlite_engine, init_db
from app.storage.files import get_metadata_db_path
from app.storage.repository import DatasetRepository

SMOKE_CASES: tuple[tuple[str, str], ...] = (
    ("hr.csv", "Which department has the highest attrition rate?"),
    ("sales.csv", "Is revenue trending up?"),
    ("hr.csv", "Are there any unusual salaries?"),
)


class _CountingLLMProvider(LLMProvider):
    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.provider_name = inner.provider_name
        self.model_name = inner.model_name
        self.request_count = 0

    def generate_structured[TModel: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        timeout_s: int,
    ) -> tuple[TModel, LLMUsage]:
        self.request_count += 1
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
    ) -> tuple[str, LLMUsage]:
        self.request_count += 1
        return self._inner.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout_s=timeout_s,
        )


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _build_provider(settings: Settings) -> LLMProvider:
    provider_name = settings.llm_provider.strip().lower()
    if provider_name == "gemini":
        return GeminiProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
        )
    if provider_name in {"openai_compat", "openai"}:
        return OpenAICompatProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            base_url=settings.llm_base_url,
        )
    raise RuntimeError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")


def _format_cell(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _print_answer(
    index: int,
    fixture_name: str,
    question: str,
    answer: AnswerResponse,
    *,
    no_insights: bool = False,
) -> None:
    print(f"[{index}] {fixture_name}: {question}", flush=True)
    print(f"  Status: {answer.status}", flush=True)
    print(f"  Code: {answer.code}", flush=True)
    print(f"  Text: {answer.text}", flush=True)

    if "identifier" in answer.columns and "value" in answer.columns:
        id_idx = answer.columns.index("identifier")
        val_idx = answer.columns.index("value")
        flagged_items = [f"{row[id_idx]}={_format_cell(row[val_idx])}" for row in answer.rows]
        summary = ", ".join(flagged_items) if flagged_items else "none"
        print(f"  Flagged rows: {summary}", flush=True)

    if "is_anomaly" in answer.columns and "period" in answer.columns:
        period_idx = answer.columns.index("period")
        anom_idx = answer.columns.index("is_anomaly")
        flagged_periods = [str(row[period_idx]) for row in answer.rows if row[anom_idx]]
        period_summary = ", ".join(flagged_periods) if flagged_periods else "none"
        print(f"  Flagged periods: {period_summary}", flush=True)

    if no_insights:
        return

    if answer.insights:
        print("  Insights:", flush=True)
        for insight in answer.insights:
            source = insight.get("source", "model")
            itype = insight.get("type", "observation")
            itext = insight.get("text", "")
            print(f"    - [{source}] ({itype}) {itext}", flush=True)
    else:
        print("  Insights: none", flush=True)


def run_smoke(*, only: int | None = None, no_insights: bool = False) -> int:
    """Run selected real LLM smoke questions against fixtures with request count tracking."""
    settings = Settings()
    fixtures_dir = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    had_error = False
    request_count = 0

    try:
        if only is not None and not 1 <= only <= len(SMOKE_CASES):
            print(
                f"ERROR [INVALID_OPTION]: --only must be between 1 and {len(SMOKE_CASES)}.",
                flush=True,
            )
            return 1

        try:
            raw_llm = _build_provider(settings)
        except AppError as exc:
            print(f"ERROR [{exc.code}]: {_one_line(exc.message)}", flush=True)
            return 1
        except Exception as exc:
            print(f"ERROR [{type(exc).__name__}]: {_one_line(str(exc))}", flush=True)
            return 1

        counting_llm = _CountingLLMProvider(raw_llm)
        cases = (
            [(only, SMOKE_CASES[only - 1])]
            if only is not None
            else list(enumerate(SMOKE_CASES, start=1))
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_settings = settings.model_copy(update={"data_dir": Path(tmp_dir)})
            engine = create_sqlite_engine(get_metadata_db_path(run_settings.data_dir))
            init_db(engine)
            repository = DatasetRepository(engine)
            dataset_ids: dict[str, str] = {}
            try:
                for idx, (fixture_name, question) in cases:
                    try:
                        if fixture_name not in dataset_ids:
                            fixture_bytes = (fixtures_dir / fixture_name).read_bytes()
                            uploaded = upload_dataset(
                                settings=run_settings,
                                repository=repository,
                                filename=fixture_name,
                                content=fixture_bytes,
                                session_id="smoke-session",
                            )
                            dataset_ids[fixture_name] = uploaded.dataset_id
                        answer = ask_question(
                            dataset_id=dataset_ids[fixture_name],
                            session_id="smoke-session",
                            question=question,
                            conversation_id=None,
                            settings=run_settings,
                            repository=repository,
                            llm=counting_llm,
                            include_insights=not no_insights,
                        )
                        _print_answer(
                            idx,
                            fixture_name,
                            question,
                            answer,
                            no_insights=no_insights,
                        )
                    except AppError as exc:
                        had_error = True
                        print(f"[{idx}] ERROR [{exc.code}]: {_one_line(exc.message)}", flush=True)
                    except Exception as exc:
                        had_error = True
                        print(
                            f"[{idx}] ERROR [{type(exc).__name__}]: {_one_line(str(exc))}",
                            flush=True,
                        )
            finally:
                request_count = counting_llm.request_count
                engine.dispose()
    finally:
        print(f"LLM requests used: {request_count}", flush=True)
        print("done", flush=True)

    return 1 if had_error else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the real-LLM smoke script."""
    parser = argparse.ArgumentParser(
        description="Run smoke questions against sample fixtures using the configured LLM.",
    )
    parser.add_argument(
        "--only",
        type=int,
        choices=range(1, len(SMOKE_CASES) + 1),
        default=None,
        help="Run only question N (1, 2, or 3).",
    )
    parser.add_argument(
        "--no-insights",
        action="store_true",
        help="Skip the LLM insight-writing call and print deterministic text and code only.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for scripts/smoke_llm.py."""
    args = parse_args(argv)
    return run_smoke(only=args.only, no_insights=args.no_insights)


if __name__ == "__main__":
    sys.exit(main())
