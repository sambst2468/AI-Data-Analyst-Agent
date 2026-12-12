from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    """Statistical profile for a single cleaned column."""

    name: str
    original_name: str
    inferred_type: Literal["integer", "float", "boolean", "datetime", "text"]
    null_count: int
    unique_count: int
    min: float | str | None = None
    max: float | str | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    top_values: list[dict[str, Any]] = Field(default_factory=list)
    date_range: dict[str, str] | None = None


class DatasetProfile(BaseModel):
    """Dataset-level profile and column statistics."""

    rows: int
    cols: int
    duplicate_rows: int
    columns: list[ColumnProfile]


class CleaningStep(BaseModel):
    """Single logged data-cleaning transformation."""

    action: str
    column: str | None = None
    details: str


class CleaningMetadata(BaseModel):
    """Persisted cleaning log, warnings, column map, and preview rows."""

    steps: list[CleaningStep] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    column_map: dict[str, str] = Field(default_factory=dict)
    preview: list[dict[str, Any]] = Field(default_factory=list)


class SheetPreview(BaseModel):
    """Raw uncleaned preview for an Excel sheet."""

    sheet: str
    columns: list[str]
    rows: list[list[Any]]


class DatasetUploadResponse(BaseModel):
    """Response returned by POST /api/v1/datasets."""

    dataset_id: str
    original_name: str
    state: Literal["ready", "awaiting_sheet"]
    sheet: str | None = None
    sheets: list[str] = Field(default_factory=list)
    preview: list[dict[str, Any]] = Field(default_factory=list)
    sheet_previews: dict[str, SheetPreview] = Field(default_factory=dict)
    rows: int | None = None
    cols: int | None = None
    profile: DatasetProfile | None = None
    cleaning_log: list[CleaningStep] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SelectSheetRequest(BaseModel):
    """Request payload for POST /api/v1/datasets/{id}/sheet."""

    sheet: str = Field(min_length=1)


class DatasetDetailResponse(BaseModel):
    """Response returned by GET /api/v1/datasets/{id} and POST /sheet."""

    dataset_id: str
    original_name: str
    state: Literal["ready", "awaiting_sheet"]
    sheet: str | None = None
    sheets: list[str] = Field(default_factory=list)
    column_map: dict[str, str] = Field(default_factory=dict)
    rows: int | None = None
    cols: int | None = None
    preview: list[dict[str, Any]] = Field(default_factory=list)
    profile: DatasetProfile | None = None
    cleaning_log: list[CleaningStep] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_at: str


class DeleteDatasetResponse(BaseModel):
    """Response returned by DELETE /api/v1/datasets/{id}."""

    deleted: bool = True
    dataset_id: str
