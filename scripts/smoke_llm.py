import sys
import tempfile
from pathlib import Path

from app.agent.orchestrator import ask_question
from app.config import Settings
from app.errors import AppError
from app.ingestion.service import upload_dataset
from app.llm.base import LLMProvider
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


def _print_answer(index: int, fixture_name: str, question: str, answer: AnswerResponse) -> None:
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

    if answer.insights:
        print("  Insights:", flush=True)
        for insight in answer.insights:
            source = insight.get("source", "model")
            itype = insight.get("type", "observation")
            itext = insight.get("text", "")
            print(f"    - [{source}] ({itype}) {itext}", flush=True)
    else:
        print("  Insights: none", flush=True)


def run_smoke() -> int:
    """Run all three real LLM smoke questions against fixtures with one-line error reporting."""
    settings = Settings()
    fixtures_dir = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    had_error = False

    try:
        try:
            llm = _build_provider(settings)
        except AppError as exc:
            print(f"ERROR [{exc.code}]: {_one_line(exc.message)}", flush=True)
            return 1
        except Exception as exc:
            print(f"ERROR [{type(exc).__name__}]: {_one_line(str(exc))}", flush=True)
            return 1

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_settings = settings.model_copy(update={"data_dir": Path(tmp_dir)})
            engine = create_sqlite_engine(get_metadata_db_path(run_settings.data_dir))
            init_db(engine)
            repository = DatasetRepository(engine)
            dataset_ids: dict[str, str] = {}
            try:
                for idx, (fixture_name, question) in enumerate(SMOKE_CASES, start=1):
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
                            llm=llm,
                        )
                        _print_answer(idx, fixture_name, question, answer)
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
                engine.dispose()
    finally:
        print("done", flush=True)

    return 1 if had_error else 0


if __name__ == "__main__":
    sys.exit(run_smoke())
