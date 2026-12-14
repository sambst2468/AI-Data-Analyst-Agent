from pydantic import BaseModel, Field


class CreateReportRequest(BaseModel):
    """Request body for POST /api/v1/reports."""

    dataset_id: str = Field(min_length=1, max_length=64)
    answer_ids: list[str] = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)


class CreateReportResponse(BaseModel):
    """Response body returned when a PDF report is generated."""

    report_id: str
    dataset_id: str
    title: str
    answer_count: int
    download_url: str
    created_at: str
