from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response

from app.api.dependencies import (
    get_app_settings,
    get_dataset_repository,
    require_session_and_api_key,
)
from app.config import Settings
from app.reports.generator import ChartRenderer
from app.reports.service import create_pdf_report, get_report_pdf_bytes
from app.schemas.report import CreateReportRequest, CreateReportResponse
from app.storage.repository import DatasetRepository

router = APIRouter(prefix="/reports", tags=["reports"])


@router.post("", response_model=CreateReportResponse)
async def create_report_endpoint(
    payload: CreateReportRequest,
    request: Request,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> CreateReportResponse:
    """Generate a PDF report from selected answers for an owned dataset."""
    injected_renderer: ChartRenderer | None = getattr(request.app.state, "chart_renderer", None)
    return create_pdf_report(
        dataset_id=payload.dataset_id,
        answer_ids=payload.answer_ids,
        title=payload.title,
        session_id=session_id,
        settings=settings,
        repository=repository,
        chart_renderer=injected_renderer,
    )


@router.get("/{report_id}")
async def download_report_endpoint(
    report_id: str,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> Response:
    """Download a previously generated PDF report owned by the caller's session."""
    pdf_bytes, filename = get_report_pdf_bytes(
        report_id=report_id,
        session_id=session_id,
        settings=settings,
        repository=repository,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
