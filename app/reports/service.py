import uuid
from pathlib import Path

from app.config import Settings
from app.errors import ConflictError, NotFoundError
from app.reports.generator import ChartRenderer, build_pdf_report
from app.schemas.dataset import CleaningMetadata, DatasetProfile
from app.schemas.report import CreateReportResponse
from app.storage.files import ensure_within_dir, get_report_path
from app.storage.repository import DatasetRepository


def create_pdf_report(
    *,
    dataset_id: str,
    answer_ids: list[str],
    title: str,
    session_id: str,
    settings: Settings,
    repository: DatasetRepository,
    chart_renderer: ChartRenderer | None = None,
) -> CreateReportResponse:
    """Validate ownership and inputs, generate a PDF report on disk, and record metadata."""
    record = repository.get_dataset(dataset_id, session_id)
    if record.state != "ready" or record.profile_json is None:
        raise ConflictError(
            "Select a sheet before generating a report.",
            code="SHEET_NOT_SELECTED",
        )

    selected_answers = repository.get_answers_by_ids(dataset_id, session_id, answer_ids)
    profile = DatasetProfile.model_validate_json(record.profile_json)
    cleaning_metadata = (
        CleaningMetadata.model_validate_json(record.cleaning_log_json)
        if record.cleaning_log_json
        else CleaningMetadata()
    )

    report_id = uuid.uuid4().hex
    output_path = get_report_path(settings.data_dir, report_id)
    build_pdf_report(
        output_path=output_path,
        title=title.strip(),
        dataset_name=record.original_name,
        sheet_name=record.sheet,
        profile=profile,
        cleaning_metadata=cleaning_metadata,
        answers=selected_answers,
        chart_renderer=chart_renderer,
    )
    saved = repository.save_report(
        report_id=report_id, dataset_id=dataset_id, path=str(output_path)
    )
    return CreateReportResponse(
        report_id=saved.id,
        dataset_id=saved.dataset_id,
        title=title.strip(),
        answer_count=len(selected_answers),
        download_url=f"/api/v1/reports/{saved.id}",
        created_at=saved.created_at.isoformat(),
    )


def get_report_pdf_bytes(
    *,
    report_id: str,
    session_id: str,
    settings: Settings,
    repository: DatasetRepository,
) -> tuple[bytes, str]:
    """Load PDF bytes for report_id owned by session_id along with download filename."""
    report = repository.get_report_for_session(report_id, session_id)
    reports_dir = settings.data_dir / "reports"
    pdf_path = ensure_within_dir(reports_dir, Path(report.path))
    if not pdf_path.exists():
        raise NotFoundError("Report file not found.", code="REPORT_NOT_FOUND")
    return pdf_path.read_bytes(), f"report_{report.id}.pdf"
