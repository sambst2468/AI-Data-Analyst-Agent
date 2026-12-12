import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd
from sqlalchemy import Engine, delete, select

from app.errors import NotFoundError
from app.schemas.dataset import CleaningMetadata, DatasetProfile
from app.storage.db import AnswerRecord, DatasetRecord, ReportRecord, make_session_factory
from app.storage.files import remove_duckdb_files


def write_dataframe_to_duckdb(duckdb_path: Path, dataframe: pd.DataFrame) -> None:
    """Write a cleaned DataFrame as table data inside a dataset's DuckDB file."""
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    if duckdb_path.exists():
        duckdb_path.unlink()
    wal_path = duckdb_path.with_suffix(".duckdb.wal")
    if wal_path.exists():
        wal_path.unlink()

    connection = duckdb.connect(str(duckdb_path))
    try:
        connection.register("_cleaned_source", dataframe)
        connection.execute("CREATE OR REPLACE TABLE data AS SELECT * FROM _cleaned_source")
        connection.unregister("_cleaned_source")
    finally:
        connection.close()


class DatasetRepository:
    """Persistence operations for dataset metadata and associated records."""

    def __init__(self, engine: Engine) -> None:
        self._session_factory = make_session_factory(engine)

    def create_dataset(
        self,
        dataset_id: str,
        session_id: str,
        original_name: str,
        file_ext: str,
        state: str,
        sheet: str | None,
        sheets: list[str],
        rows: int | None,
        cols: int | None,
        profile: DatasetProfile | None,
        cleaning_metadata: CleaningMetadata | None,
    ) -> DatasetRecord:
        """Insert a dataset metadata record."""
        record = DatasetRecord(
            id=dataset_id,
            session_id=session_id,
            original_name=original_name,
            file_ext=file_ext,
            state=state,
            sheet=sheet,
            sheets_json=json.dumps(sheets),
            rows=rows,
            cols=cols,
            profile_json=profile.model_dump_json() if profile is not None else None,
            cleaning_log_json=(
                cleaning_metadata.model_dump_json() if cleaning_metadata is not None else None
            ),
            created_at=datetime.now(UTC),
        )
        with self._session_factory() as db_session:
            db_session.add(record)
            db_session.commit()
            db_session.refresh(record)
        return record

    def get_dataset(self, dataset_id: str, session_id: str) -> DatasetRecord:
        """Fetch a dataset owned by session_id or raise NotFoundError."""
        with self._session_factory() as db_session:
            stmt = select(DatasetRecord).where(
                DatasetRecord.id == dataset_id,
                DatasetRecord.session_id == session_id,
            )
            record = db_session.scalar(stmt)
        if record is None:
            raise NotFoundError("Dataset not found.", code="DATASET_NOT_FOUND")
        return record

    def update_dataset_ready(
        self,
        dataset_id: str,
        session_id: str,
        sheet: str,
        rows: int,
        cols: int,
        profile: DatasetProfile,
        cleaning_metadata: CleaningMetadata,
    ) -> DatasetRecord:
        """Update dataset metadata after selecting and processing a sheet."""
        with self._session_factory() as db_session:
            stmt = select(DatasetRecord).where(
                DatasetRecord.id == dataset_id,
                DatasetRecord.session_id == session_id,
            )
            record = db_session.scalar(stmt)
            if record is None:
                raise NotFoundError("Dataset not found.", code="DATASET_NOT_FOUND")
            record.state = "ready"
            record.sheet = sheet
            record.rows = rows
            record.cols = cols
            record.profile_json = profile.model_dump_json()
            record.cleaning_log_json = cleaning_metadata.model_dump_json()
            db_session.commit()
            db_session.refresh(record)
        return record

    def clear_answers_and_reports(self, dataset_id: str) -> list[str]:
        """Delete answers and reports for dataset_id and return deleted report file paths."""
        with self._session_factory() as db_session:
            report_paths = list(
                db_session.scalars(
                    select(ReportRecord.path).where(ReportRecord.dataset_id == dataset_id)
                )
            )
            db_session.execute(delete(AnswerRecord).where(AnswerRecord.dataset_id == dataset_id))
            db_session.execute(delete(ReportRecord).where(ReportRecord.dataset_id == dataset_id))
            db_session.commit()
        return report_paths

    def delete_dataset(self, dataset_id: str, session_id: str) -> tuple[str, list[str]]:
        """Delete a dataset and its dependent metadata rows; return file_ext and report paths."""
        with self._session_factory() as db_session:
            stmt = select(DatasetRecord).where(
                DatasetRecord.id == dataset_id,
                DatasetRecord.session_id == session_id,
            )
            record = db_session.scalar(stmt)
            if record is None:
                raise NotFoundError("Dataset not found.", code="DATASET_NOT_FOUND")
            file_ext = record.file_ext
            report_paths = list(
                db_session.scalars(
                    select(ReportRecord.path).where(ReportRecord.dataset_id == dataset_id)
                )
            )
            db_session.execute(delete(AnswerRecord).where(AnswerRecord.dataset_id == dataset_id))
            db_session.execute(delete(ReportRecord).where(ReportRecord.dataset_id == dataset_id))
            db_session.execute(delete(DatasetRecord).where(DatasetRecord.id == dataset_id))
            db_session.commit()
        return file_ext, report_paths


def rebuild_duckdb_table(data_dir: Path, dataset_id: str, dataframe: pd.DataFrame) -> None:
    """Replace the DuckDB data table cleanly for a dataset."""
    remove_duckdb_files(data_dir, dataset_id)
    duckdb_path = data_dir / "duckdb" / f"{dataset_id}.duckdb"
    write_dataframe_to_duckdb(duckdb_path, dataframe)
