from typing import Literal

from app.analytics.anomalies import detect_anomalies, load_cleaned_dataframe
from app.analytics.trends import detect_trends
from app.config import Settings
from app.errors import ConflictError
from app.schemas.analytics import AnomaliesResponse, TrendsResponse
from app.schemas.dataset import DatasetProfile
from app.storage.files import get_duckdb_path
from app.storage.repository import DatasetRepository


def run_anomalies_analysis(
    *,
    settings: Settings,
    repository: DatasetRepository,
    dataset_id: str,
    session_id: str,
    columns: list[str] | None,
    method: Literal["iqr", "modified_zscore", "isolation_forest"],
) -> AnomaliesResponse:
    """Load dataset and execute deterministic anomaly detection."""
    record = repository.get_dataset(dataset_id, session_id)
    if record.state != "ready" or record.profile_json is None:
        raise ConflictError(
            "Select a sheet before running anomaly detection.",
            code="SHEET_NOT_SELECTED",
        )
    profile = DatasetProfile.model_validate_json(record.profile_json)
    dataframe = load_cleaned_dataframe(get_duckdb_path(settings.data_dir, dataset_id))
    return detect_anomalies(dataframe, profile, columns=columns, method=method)


def run_trends_analysis(
    *,
    settings: Settings,
    repository: DatasetRepository,
    dataset_id: str,
    session_id: str,
    date_column: str,
    value_column: str,
    aggregation: Literal["auto", "day", "week", "month"],
) -> TrendsResponse:
    """Load dataset and execute deterministic trend and time-anomaly detection."""
    record = repository.get_dataset(dataset_id, session_id)
    if record.state != "ready" or record.profile_json is None:
        raise ConflictError(
            "Select a sheet before running trend detection.",
            code="SHEET_NOT_SELECTED",
        )
    profile = DatasetProfile.model_validate_json(record.profile_json)
    dataframe = load_cleaned_dataframe(get_duckdb_path(settings.data_dir, dataset_id))
    return detect_trends(
        dataframe,
        profile,
        date_column=date_column,
        value_column=value_column,
        aggregation=aggregation,
    )
