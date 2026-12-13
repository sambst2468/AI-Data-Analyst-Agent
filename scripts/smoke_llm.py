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
from app.storage.db import create_sqlite_engine, init_db
from app.storage.files import get_metadata_db_path
from app.storage.repository import DatasetRepository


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


def run_smoke() -> int:
    """Run one real LLM question against tests/fixtures/hr.csv with concise error reporting."""
    settings = Settings()
    fixtures_path = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "hr.csv"
    hr_bytes = fixtures_path.read_bytes()

    try:
        llm = _build_provider(settings)
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_settings = settings.model_copy(update={"data_dir": Path(tmp_dir)})
            engine = create_sqlite_engine(get_metadata_db_path(run_settings.data_dir))
            init_db(engine)
            repository = DatasetRepository(engine)
            try:
                uploaded = upload_dataset(
                    settings=run_settings,
                    repository=repository,
                    filename="hr.csv",
                    content=hr_bytes,
                    session_id="smoke-session",
                )
                answer = ask_question(
                    dataset_id=uploaded.dataset_id,
                    session_id="smoke-session",
                    question="Which department has the highest employee attrition?",
                    conversation_id=None,
                    settings=run_settings,
                    repository=repository,
                    llm=llm,
                )
            finally:
                engine.dispose()
    except AppError as exc:
        print(f"ERROR [{exc.code}]: {exc.message}")
        return 1
    except Exception as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}")
        return 1

    print("Status:", answer.status)
    print("Engine:", answer.engine)
    print("Code:", answer.code)
    print("Answer:", answer.text)
    print("Columns:", answer.columns)
    print("Rows:", answer.rows)
    print("Has chart:", answer.chart is not None)
    return 0


if __name__ == "__main__":
    sys.exit(run_smoke())
