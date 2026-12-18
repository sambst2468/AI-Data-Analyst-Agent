from typing import Any, Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Request body for POST /api/v1/datasets/{id}/ask."""

    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=64)


class AnswerResponse(BaseModel):
    """Response body returned by POST /api/v1/datasets/{id}/ask."""

    answer_id: str
    conversation_id: str
    status: Literal["ok", "clarify", "unanswerable", "failed"]
    text: str
    engine: Literal["sql", "pandas"] | None = None
    code: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    truncated: bool = False
    chart: dict[str, Any] | None = None
    assumptions: list[str] = Field(default_factory=list)
    insights: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AnswerHistoryItem(BaseModel):
    """Persisted question and answer item."""

    answer_id: str
    conversation_id: str
    question: str
    response: AnswerResponse
    created_at: str


class AnswerHistoryResponse(BaseModel):
    """Response body returned by GET /api/v1/datasets/{id}/answers."""

    dataset_id: str
    answers: list[AnswerHistoryItem] = Field(default_factory=list)


class AttemptTrace(BaseModel):
    """Telemetry for a single planning and execution attempt (no raw data)."""

    attempt: int
    intent: str | None = None
    engine: Literal["sql", "pandas"] | None = None
    code: str | None = None
    error: str | None = None


class AnswerTrace(BaseModel):
    """Execution and token telemetry trace stored alongside an answer (no raw data)."""

    prompt_version: str
    provider: str
    model: str
    attempts: int
    total_latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    attempt_traces: list[AttemptTrace] = Field(default_factory=list)
