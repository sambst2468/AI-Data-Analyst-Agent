import math
from typing import Any, TypeGuard

_RATE_HINTS = ("rate", "pct", "percent", "ratio")


def is_numeric_value(value: Any) -> TypeGuard[int | float]:
    """Return True for int or float values excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_rate_column(col_name: str, col_values: list[Any]) -> bool:
    """Return True when col_name indicates a rate/ratio and numeric values sit in [0, 1]."""
    lowered = col_name.lower()
    if not any(hint in lowered for hint in _RATE_HINTS):
        return False
    nums = [float(val) for val in col_values if is_numeric_value(val)]
    return bool(nums) and all(0.0 <= val <= 1.0 for val in nums)


def format_number(value: int | float) -> str:
    """Format a number for display with thousands separators and clean decimals."""
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        return str(value)
    if fval.is_integer():
        return f"{int(fval):,}"
    return f"{fval:,.2f}".rstrip("0").rstrip(".")


def format_percent_from_ratio(value: int | float) -> str:
    """Format a ratio in [0, 1] as a percentage with one decimal place."""
    return f"{float(value) * 100.0:,.1f}%"


def format_display_cell(
    col_name: str,
    value: Any,
    *,
    is_rate_ratio: bool = False,
) -> str:
    """Format a single tabular cell value consistently for display."""
    if value is None:
        return ""
    if is_rate_ratio and is_numeric_value(value):
        return format_percent_from_ratio(value)
    if is_numeric_value(value):
        if "year" in col_name.lower().split("_") and float(value).is_integer():
            return str(int(float(value)))
        return format_number(value)
    return str(value)


def format_table_for_display(
    columns: list[str],
    rows: list[list[Any]],
) -> tuple[list[str], list[list[str]]]:
    """Return columns and string-formatted rows for PDF and UI display."""
    if not columns or not rows:
        return list(columns), []
    col_values = [
        [row[idx] if idx < len(row) else None for row in rows] for idx in range(len(columns))
    ]
    rate_flags = [
        is_rate_column(col_name, vals) for col_name, vals in zip(columns, col_values, strict=True)
    ]
    formatted_rows = [
        [
            format_display_cell(
                col_name,
                row[idx] if idx < len(row) else None,
                is_rate_ratio=rate_flags[idx],
            )
            for idx, col_name in enumerate(columns)
        ]
        for row in rows
    ]
    return list(columns), formatted_rows
