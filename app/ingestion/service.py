import json
import uuid
from pathlib import Path

from app.config import Settings
from app.errors import BadRequestError
from app.ingestion.cleaner import clean_table
from app.ingestion.loader import (
    inspect_xlsx_sheets,
    load_csv_table,
    load_xlsx_sheet,
    validate_upload_file,
)
from app.ingestion.profiler import profile_dataframe
from app.schemas.dataset import (
    CleaningMetadata,
    DatasetDetailResponse,
    DatasetProfile,
    DatasetUploadResponse,
    DeleteDatasetResponse,
)
from app.storage.db import DatasetRecord
from app.storage.files import (
    delete_dataset_files,
    get_raw_upload_path,
    sanitize_original_name,
    save_raw_bytes,
)
from app.storage.repository import DatasetRepository, rebuild_duckdb_table


def _parse_cleaning_metadata(raw_json: str | None) -> CleaningMetadata:
    if not raw_json:
        return CleaningMetadata()
    return CleaningMetadata.model_validate_json(raw_json)


def _parse_profile(raw_json: str | None) -> DatasetProfile | None:
    if not raw_json:
        return None
    return DatasetProfile.model_validate_json(raw_json)


def _record_to_detail(record: DatasetRecord) -> DatasetDetailResponse:
    sheets: list[str] = json.loads(record.sheets_json)
    cleaning_meta = _parse_cleaning_metadata(record.cleaning_log_json)
    profile = _parse_profile(record.profile_json)
    state: str = record.state
    return DatasetDetailResponse(
        dataset_id=record.id,
        original_name=record.original_name,
        state="ready" if state == "ready" else "awaiting_sheet",
        sheet=record.sheet,
        sheets=sheets,
        column_map=cleaning_meta.column_map,
        rows=record.rows,
        cols=record.cols,
        preview=cleaning_meta.preview,
        profile=profile,
        cleaning_log=cleaning_meta.steps,
        warnings=cleaning_meta.warnings,
        created_at=record.created_at.isoformat(),
    )


def upload_dataset(
    settings: Settings,
    repository: DatasetRepository,
    filename: str | None,
    content: bytes,
    session_id: str,
) -> DatasetUploadResponse:
    """Validate, persist, and process or stage an uploaded CSV or XLSX file."""
    file_ext = validate_upload_file(filename, content, settings.max_upload_mb)
    dataset_id = uuid.uuid4().hex
    original_name = sanitize_original_name(filename)

    if file_ext == ".csv":
        raw_table = load_csv_table(content, settings.max_rows, settings.max_columns)
        cleaned_df, cleaning_meta = clean_table(raw_table)
        profile = profile_dataframe(cleaned_df, cleaning_meta.column_map)

        save_raw_bytes(settings.data_dir, dataset_id, file_ext, content)
        rebuild_duckdb_table(settings.data_dir, dataset_id, cleaned_df)
        repository.create_dataset(
            dataset_id=dataset_id,
            session_id=session_id,
            original_name=original_name,
            file_ext=file_ext,
            state="ready",
            sheet=None,
            sheets=[],
            rows=profile.rows,
            cols=profile.cols,
            profile=profile,
            cleaning_metadata=cleaning_meta,
        )
        return DatasetUploadResponse(
            dataset_id=dataset_id,
            original_name=original_name,
            state="ready",
            sheet=None,
            sheets=[],
            preview=cleaning_meta.preview,
            rows=profile.rows,
            cols=profile.cols,
            profile=profile,
            cleaning_log=cleaning_meta.steps,
            warnings=cleaning_meta.warnings,
        )

    sheet_previews = inspect_xlsx_sheets(content)
    sheets = list(sheet_previews.keys())

    if len(sheets) == 1:
        only_sheet = sheets[0]
        raw_table = load_xlsx_sheet(content, only_sheet, settings.max_rows, settings.max_columns)
        cleaned_df, cleaning_meta = clean_table(raw_table)
        profile = profile_dataframe(cleaned_df, cleaning_meta.column_map)

        save_raw_bytes(settings.data_dir, dataset_id, file_ext, content)
        rebuild_duckdb_table(settings.data_dir, dataset_id, cleaned_df)
        repository.create_dataset(
            dataset_id=dataset_id,
            session_id=session_id,
            original_name=original_name,
            file_ext=file_ext,
            state="ready",
            sheet=only_sheet,
            sheets=sheets,
            rows=profile.rows,
            cols=profile.cols,
            profile=profile,
            cleaning_metadata=cleaning_meta,
        )
        return DatasetUploadResponse(
            dataset_id=dataset_id,
            original_name=original_name,
            state="ready",
            sheet=only_sheet,
            sheets=sheets,
            preview=cleaning_meta.preview,
            rows=profile.rows,
            cols=profile.cols,
            profile=profile,
            cleaning_log=cleaning_meta.steps,
            warnings=cleaning_meta.warnings,
        )

    save_raw_bytes(settings.data_dir, dataset_id, file_ext, content)
    repository.create_dataset(
        dataset_id=dataset_id,
        session_id=session_id,
        original_name=original_name,
        file_ext=file_ext,
        state="awaiting_sheet",
        sheet=None,
        sheets=sheets,
        rows=None,
        cols=None,
        profile=None,
        cleaning_metadata=None,
    )
    return DatasetUploadResponse(
        dataset_id=dataset_id,
        original_name=original_name,
        state="awaiting_sheet",
        sheet=None,
        sheets=sheets,
        sheet_previews=sheet_previews,
    )


def select_dataset_sheet(
    settings: Settings,
    repository: DatasetRepository,
    dataset_id: str,
    session_id: str,
    sheet_name: str,
) -> DatasetDetailResponse:
    """Process a chosen sheet from an uploaded XLSX dataset."""
    record = repository.get_dataset(dataset_id, session_id)
    if record.file_ext != ".xlsx":
        raise BadRequestError(
            "Sheet selection is only supported for XLSX datasets.",
            code="NOT_AN_XLSX_DATASET",
        )

    sheets: list[str] = json.loads(record.sheets_json)
    if sheet_name not in sheets:
        raise BadRequestError(
            f"Sheet '{sheet_name}' does not exist in workbook.",
            code="SHEET_NOT_FOUND",
        )

    raw_path = get_raw_upload_path(settings.data_dir, dataset_id, record.file_ext)
    content = raw_path.read_bytes()
    raw_table = load_xlsx_sheet(content, sheet_name, settings.max_rows, settings.max_columns)
    cleaned_df, cleaning_meta = clean_table(raw_table)
    profile = profile_dataframe(cleaned_df, cleaning_meta.column_map)

    report_paths = repository.clear_answers_and_reports(dataset_id)
    reports_dir = (settings.data_dir / "reports").resolve()
    for report_path_str in report_paths:
        report_path = Path(report_path_str).resolve()
        if report_path.is_relative_to(reports_dir) and report_path.exists():
            report_path.unlink()

    rebuild_duckdb_table(settings.data_dir, dataset_id, cleaned_df)
    updated = repository.update_dataset_ready(
        dataset_id=dataset_id,
        session_id=session_id,
        sheet=sheet_name,
        rows=profile.rows,
        cols=profile.cols,
        profile=profile,
        cleaning_metadata=cleaning_meta,
    )
    return _record_to_detail(updated)


def get_dataset_detail(
    repository: DatasetRepository,
    dataset_id: str,
    session_id: str,
) -> DatasetDetailResponse:
    """Retrieve schema, profile, cleaning log, and preview for a dataset."""
    record = repository.get_dataset(dataset_id, session_id)
    return _record_to_detail(record)


def delete_dataset(
    settings: Settings,
    repository: DatasetRepository,
    dataset_id: str,
    session_id: str,
) -> DeleteDatasetResponse:
    """Delete all stored files, DuckDB database, and metadata for a dataset."""
    file_ext, report_paths = repository.delete_dataset(dataset_id, session_id)
    delete_dataset_files(settings.data_dir, dataset_id, file_ext, report_paths)
    return DeleteDatasetResponse(deleted=True, dataset_id=dataset_id)
