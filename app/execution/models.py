from typing import Any

from pydantic import BaseModel


class CodeValidationError(ValueError):
    """Raised when generated SQL or Pandas code fails safety or syntax validation."""

    def __init__(self, message: str, code: str = "CODE_VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ExecutionResult(BaseModel):
    """Tabular result returned by SQL or Pandas execution."""

    columns: list[str]
    rows: list[list[Any]]
    truncated: bool = False
    row_count: int
