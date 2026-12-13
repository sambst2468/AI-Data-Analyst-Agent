from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ChartSpec(BaseModel):
    """Structured chart specification produced by the planner."""

    type: Literal["bar", "line", "scatter", "histogram", "box", "pie", "none"]
    x: str | None = None
    y: str | None = None
    color: str | None = None
    title: str


class AnalysisPlan(BaseModel):
    """Structured plan returned by the LLM before validation or execution."""

    intent: Literal["query", "anomaly", "trend", "summary", "clarify", "unanswerable"]
    engine: Literal["sql", "pandas"] | None = None
    code: str | None = None
    chart: ChartSpec | None = None
    columns: list[str] = Field(default_factory=list)
    date_column: str | None = None
    value_column: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    message: str | None = None

    @model_validator(mode="after")
    def _validate_intent_requirements(self) -> "AnalysisPlan":
        if self.intent == "query":
            if self.engine is None or not self.code or not self.code.strip():
                raise ValueError("intent='query' requires both 'engine' and non-empty 'code'.")
        elif self.intent == "trend":
            if not self.date_column or not self.value_column:
                raise ValueError("intent='trend' requires 'date_column' and 'value_column'.")
        elif self.intent in {"clarify", "unanswerable"} and (
            not self.message or not self.message.strip()
        ):
            raise ValueError(f"intent='{self.intent}' requires a non-empty 'message'.")
        return self
