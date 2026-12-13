from typing import Annotated

from fastapi import APIRouter, Depends

from app.analytics.service import run_anomalies_analysis, run_trends_analysis
from app.api.dependencies import (
    get_app_settings,
    get_dataset_repository,
    require_session_and_api_key,
)
from app.config import Settings
from app.schemas.analytics import (
    AnomaliesRequest,
    AnomaliesResponse,
    TrendsRequest,
    TrendsResponse,
)
from app.storage.repository import DatasetRepository

router = APIRouter(prefix="/datasets", tags=["analyze"])


@router.post("/{dataset_id}/anomalies", response_model=AnomaliesResponse)
async def detect_anomalies_endpoint(
    dataset_id: str,
    payload: AnomaliesRequest,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> AnomaliesResponse:
    """Detect unusual values in dataset columns without calling an LLM."""
    return run_anomalies_analysis(
        settings=settings,
        repository=repository,
        dataset_id=dataset_id,
        session_id=session_id,
        columns=payload.columns,
        method=payload.method,
    )


@router.post("/{dataset_id}/trends", response_model=TrendsResponse)
async def detect_trends_endpoint(
    dataset_id: str,
    payload: TrendsRequest,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> TrendsResponse:
    """Detect deterministic trends and residual time anomalies without calling an LLM."""
    return run_trends_analysis(
        settings=settings,
        repository=repository,
        dataset_id=dataset_id,
        session_id=session_id,
        date_column=payload.date_column,
        value_column=payload.value_column,
        aggregation=payload.aggregation,
    )
