from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.dependencies import (
    get_app_settings,
    get_dataset_repository,
    require_session_and_api_key,
)
from app.config import Settings
from app.ingestion.service import (
    delete_dataset,
    get_dataset_detail,
    select_dataset_sheet,
    upload_dataset,
)
from app.schemas.dataset import (
    DatasetDetailResponse,
    DatasetUploadResponse,
    DeleteDatasetResponse,
    SelectSheetRequest,
)
from app.storage.repository import DatasetRepository

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("", response_model=DatasetUploadResponse)
async def upload_dataset_endpoint(
    file: Annotated[UploadFile, File(...)],
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> DatasetUploadResponse:
    """Upload a CSV or XLSX dataset."""
    content = await file.read()
    return upload_dataset(
        settings=settings,
        repository=repository,
        filename=file.filename,
        content=content,
        session_id=session_id,
    )


@router.post("/{dataset_id}/sheet", response_model=DatasetDetailResponse)
async def select_sheet_endpoint(
    dataset_id: str,
    payload: SelectSheetRequest,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> DatasetDetailResponse:
    """Select and process a sheet from an uploaded XLSX dataset."""
    return select_dataset_sheet(
        settings=settings,
        repository=repository,
        dataset_id=dataset_id,
        session_id=session_id,
        sheet_name=payload.sheet,
    )


@router.get("/{dataset_id}", response_model=DatasetDetailResponse)
async def get_dataset_endpoint(
    dataset_id: str,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> DatasetDetailResponse:
    """Get schema, profile, cleaning log, and preview for a dataset."""
    return get_dataset_detail(
        repository=repository,
        dataset_id=dataset_id,
        session_id=session_id,
    )


@router.delete("/{dataset_id}", response_model=DeleteDatasetResponse)
async def delete_dataset_endpoint(
    dataset_id: str,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> DeleteDatasetResponse:
    """Delete a dataset and all associated files and metadata."""
    return delete_dataset(
        settings=settings,
        repository=repository,
        dataset_id=dataset_id,
        session_id=session_id,
    )
