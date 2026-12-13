import tempfile
from pathlib import Path

from app.agent.orchestrator import ask_question
from app.api.dependencies import get_llm_provider
from app.config import Settings
from app.ingestion.service import upload_dataset
from app.storage.db import create_sqlite_engine, init_db
from app.storage.files import get_metadata_db_path
from app.storage.repository import DatasetRepository


def main() -> None:
    """Run one real LLM question against tests/fixtures/hr.csv using env settings."""
    settings = Settings()
    fixtures_path = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "hr.csv"
    hr_bytes = fixtures_path.read_bytes()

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

            provider_name = run_settings.llm_provider.strip().lower()
            if provider_name == "gemini":
                from app.llm.gemini import GeminiProvider

                llm = GeminiProvider(
                    api_key=run_settings.llm_api_key,
                    model_name=run_settings.llm_model,
                )
            elif provider_name in {"openai_compat", "openai"}:
                from app.llm.openai_compat import OpenAICompatProvider

                llm = OpenAICompatProvider(
                    api_key=run_settings.llm_api_key,
                    model_name=run_settings.llm_model,
                    base_url=run_settings.llm_base_url,
                )
            else:
                raise RuntimeError(f"Unsupported LLM_PROVIDER: {run_settings.llm_provider}")

            answer = ask_question(
                dataset_id=uploaded.dataset_id,
                session_id="smoke-session",
                question="Which department has the highest employee attrition?",
                conversation_id=None,
                settings=run_settings,
                repository=repository,
                llm=llm,
            )
            print("Status:", answer.status)
            print("Engine:", answer.engine)
            print("Code:", answer.code)
            print("Answer:", answer.text)
            print("Columns:", answer.columns)
            print("Rows:", answer.rows)
            print("Has chart:", answer.chart is not None)
        finally:
            engine.dispose()


if __name__ == "__main__":
    _unused = get_llm_provider
    main()
