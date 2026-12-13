import re
import unicodedata
from datetime import date, datetime
from typing import Any

import pandas as pd

from app.errors import BadRequestError
from app.ingestion.loader import RawTable
from app.schemas.dataset import CleaningMetadata, CleaningStep

_LEADING_ZERO_RE = re.compile(r"^0\d+$")
_CURRENCY_RE = re.compile(r"^([+-]?)\s*([$€£₹¥])\s*([+-]?)\s*([\d,]+(?:\.\d+)?|\.\d+)$")
_PERCENT_RE = re.compile(r"^([+-]?)\s*([\d,]+(?:\.\d+)?|\.\d+)\s*%$")
_THOUSANDS_RE = re.compile(r"^([+-]?)\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_PLAIN_NUMBER_RE = re.compile(r"^([+-]?)\s*(?:\d+(?:\.\d+)?|\.\d+)$")
_AMBIGUOUS_NUMERIC_DATE_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]+")


def _to_snake_case(header: str, index: int) -> str:
    stripped = header.strip()
    if not stripped:
        return f"column_{index + 1}"
    ascii_header = unicodedata.normalize("NFKD", stripped).encode("ascii", "ignore").decode("ascii")
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", ascii_header)
    cleaned = _NON_ALNUM_RE.sub("_", spaced).strip("_").lower()
    if not cleaned:
        return f"column_{index + 1}"
    if cleaned[0].isdigit():
        return f"col_{cleaned}"
    return cleaned


def _deduplicate_headers(raw_headers: list[str]) -> tuple[list[str], dict[str, str], bool]:
    seen: dict[str, int] = {}
    unique_headers: list[str] = []
    column_map: dict[str, str] = {}
    changed = False

    for index, original in enumerate(raw_headers):
        original_label = original.strip() or f"column_{index + 1}"
        base_name = _to_snake_case(original, index)
        count = seen.get(base_name, 0) + 1
        seen[base_name] = count
        final_name = base_name if count == 1 else f"{base_name}_{count}"
        if final_name != original:
            changed = True
        unique_headers.append(final_name)
        column_map[final_name] = original_label

    return unique_headers, column_map, changed


def _is_empty_cell(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return bool(pd.isna(value))


def _trim_cell(value: Any) -> tuple[Any, bool]:
    if not isinstance(value, str):
        return value, False
    stripped = value.strip()
    was_trimmed = stripped != value
    if stripped == "":
        return None, was_trimmed
    return stripped, was_trimmed


def _parse_numeric_token(token: str) -> tuple[float | int | None, str | None]:
    currency_match = _CURRENCY_RE.fullmatch(token)
    if currency_match:
        sign1, _, sign2, digits = currency_match.groups()
        sign = "-" if "-" in (sign1, sign2) else ""
        number_str = f"{sign}{digits.replace(',', '')}"
        return _convert_number_string(number_str), "currency"

    percent_match = _PERCENT_RE.fullmatch(token)
    if percent_match:
        sign, digits = percent_match.groups()
        number_str = f"{sign}{digits.replace(',', '')}"
        return _convert_number_string(number_str), "percent"

    if _THOUSANDS_RE.fullmatch(token):
        return _convert_number_string(token.replace(",", "").replace(" ", "")), "thousands"

    if _PLAIN_NUMBER_RE.fullmatch(token):
        return _convert_number_string(token.replace(" ", "")), "numeric"

    return None, None


def _convert_number_string(number_str: str) -> int | float:
    if "." in number_str:
        return float(number_str)
    return int(number_str)


def _try_parse_numeric_column(
    values: list[Any],
) -> tuple[pd.Series | None, str | None]:
    non_null = [value for value in values if value is not None]
    if not non_null:
        return None, None

    if all(isinstance(value, bool) for value in non_null):
        return None, None

    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in non_null):
        has_float = any(isinstance(value, float) and not value.is_integer() for value in non_null)
        dtype = "float64" if has_float else "Int64"
        return pd.Series(values, dtype=dtype), None

    str_values = [str(value) for value in non_null]
    if any(_LEADING_ZERO_RE.fullmatch(value) for value in str_values):
        return None, "leading_zeros"

    parsed_values: list[int | float | None] = []
    kinds: set[str] = set()
    parsed_count = 0
    for value in values:
        if value is None:
            parsed_values.append(None)
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed_values.append(value)
            parsed_count += 1
            continue
        parsed, kind = _parse_numeric_token(str(value))
        if parsed is None:
            parsed_values.append(None)
        else:
            parsed_values.append(parsed)
            parsed_count += 1
            if kind is not None:
                kinds.add(kind)

    if parsed_count / len(non_null) < 0.95:
        return None, None

    non_null_parsed = [item for item in parsed_values if item is not None]
    all_integers = all(isinstance(item, int) for item in non_null_parsed)
    if all_integers and len(non_null_parsed) == len(parsed_values):
        series = pd.Series(non_null_parsed, dtype="int64")
    elif all_integers:
        series = pd.Series(parsed_values, dtype="Int64")
    else:
        float_values = [float(item) if item is not None else float("nan") for item in parsed_values]
        series = pd.Series(float_values, dtype="float64")

    detail = ", ".join(sorted(kinds - {"numeric"}))
    return series, detail or "numeric"


def _has_ambiguous_dates(str_values: list[str]) -> bool:
    pairs: list[tuple[int, int]] = []
    for value in str_values:
        match = _AMBIGUOUS_NUMERIC_DATE_RE.fullmatch(value)
        if match:
            pairs.append((int(match.group(1)), int(match.group(2))))

    if not pairs or len(pairs) / len(str_values) < 0.95:
        return False
    all_lte_12 = all(first <= 12 and second <= 12 for first, second in pairs)
    has_distinct_pair = any(first != second for first, second in pairs)
    return all_lte_12 and has_distinct_pair


def _try_parse_datetime_column(
    values: list[Any],
) -> tuple[pd.Series | None, bool]:
    non_null = [value for value in values if value is not None]
    if not non_null:
        return None, False

    if all(isinstance(value, (datetime, date)) for value in non_null):
        return pd.to_datetime(pd.Series(values, dtype="object")), False

    str_values = [str(value) for value in non_null]
    if _has_ambiguous_dates(str_values):
        return None, True

    parsed = pd.to_datetime(pd.Series(values, dtype="object"), format="mixed", errors="coerce")
    parsed_count = int(parsed.notna().sum())
    if parsed_count / len(non_null) >= 0.95:
        return parsed, False
    return None, False


def _to_json_safe_value(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def build_preview_rows(dataframe: pd.DataFrame, limit: int = 20) -> list[dict[str, Any]]:
    """Build JSON-safe preview records from the top rows of dataframe."""
    head_df = dataframe.head(limit)
    records: list[dict[str, Any]] = []
    for row in head_df.to_dict(orient="records"):
        records.append({str(key): _to_json_safe_value(val) for key, val in row.items()})
    return records


def clean_table(raw_table: RawTable) -> tuple[pd.DataFrame, CleaningMetadata]:
    """Clean raw extracted rows according to Section 6 rules and log every change."""
    steps: list[CleaningStep] = []
    warnings: list[str] = []

    trimmed_rows: list[list[Any]] = []
    trimmed_cell_count = 0
    dropped_empty_rows = 0

    for row in raw_table.rows:
        if all(_is_empty_cell(cell) for cell in row):
            dropped_empty_rows += 1
            continue
        cleaned_row: list[Any] = []
        for cell in row:
            cleaned_cell, was_trimmed = _trim_cell(cell)
            if was_trimmed:
                trimmed_cell_count += 1
            cleaned_row.append(cleaned_cell)
        trimmed_rows.append(cleaned_row)

    if not trimmed_rows:
        raise BadRequestError(
            "File contains headers only and no data rows.",
            code="NO_DATA_ROWS",
        )

    if trimmed_cell_count > 0:
        steps.append(
            CleaningStep(
                action="trim_whitespace",
                details=f"Trimmed whitespace in {trimmed_cell_count} cell(s).",
            )
        )
    if dropped_empty_rows > 0:
        steps.append(
            CleaningStep(
                action="drop_empty_rows",
                details=f"Dropped {dropped_empty_rows} fully empty row(s).",
            )
        )

    keep_indices: list[int] = []
    dropped_empty_cols = 0
    for col_idx in range(len(raw_table.headers)):
        if all(row[col_idx] is None for row in trimmed_rows):
            dropped_empty_cols += 1
        else:
            keep_indices.append(col_idx)

    if not keep_indices:
        raise BadRequestError("All columns are empty.", code="NO_DATA_ROWS")

    if dropped_empty_cols > 0:
        steps.append(
            CleaningStep(
                action="drop_empty_columns",
                details=f"Dropped {dropped_empty_cols} fully empty column(s).",
            )
        )

    kept_headers = [raw_table.headers[idx] for idx in keep_indices]
    kept_rows = [[row[idx] for idx in keep_indices] for row in trimmed_rows]

    clean_headers, column_map, headers_changed = _deduplicate_headers(kept_headers)
    if headers_changed:
        steps.append(
            CleaningStep(
                action="normalize_headers",
                details="Normalized and deduplicated column headers to snake_case.",
            )
        )

    column_series: dict[str, pd.Series] = {}
    for col_pos, col_name in enumerate(clean_headers):
        col_values = [row[col_pos] for row in kept_rows]
        numeric_series, numeric_note = _try_parse_numeric_column(col_values)
        if numeric_series is not None:
            column_series[col_name] = numeric_series
            if numeric_note and numeric_note != "numeric":
                steps.append(
                    CleaningStep(
                        action="parse_numeric",
                        column=col_name,
                        details=f"Converted {numeric_note} string values to numeric.",
                    )
                )
            continue

        if numeric_note == "leading_zeros":
            column_series[col_name] = pd.Series(col_values, dtype="object")
            steps.append(
                CleaningStep(
                    action="preserve_leading_zeros",
                    column=col_name,
                    details="Kept identifier values with leading zeros as text.",
                )
            )
            continue

        dt_series, is_ambiguous = _try_parse_datetime_column(col_values)
        if is_ambiguous:
            column_series[col_name] = pd.Series(col_values, dtype="object")
            warning_msg = (
                f"Column '{col_name}' has ambiguous day/month date order and was kept as text."
            )
            warnings.append(warning_msg)
            steps.append(
                CleaningStep(
                    action="keep_ambiguous_dates",
                    column=col_name,
                    details=warning_msg,
                )
            )
            continue

        if dt_series is not None:
            column_series[col_name] = dt_series
            steps.append(
                CleaningStep(
                    action="parse_dates",
                    column=col_name,
                    details="Parsed date strings to datetime.",
                )
            )
            continue

        column_series[col_name] = pd.Series(col_values, dtype="object")

    dataframe = pd.DataFrame(column_series)
    duplicate_rows = int(dataframe.duplicated(keep="first").sum())
    if duplicate_rows > 0:
        dup_message = f"Detected {duplicate_rows} exact duplicate row(s); kept without dropping."
        warnings.append(dup_message)
        steps.append(
            CleaningStep(
                action="count_duplicates",
                details=dup_message,
            )
        )

    metadata = CleaningMetadata(
        steps=steps,
        warnings=warnings,
        column_map=column_map,
        preview=build_preview_rows(dataframe),
    )
    return dataframe, metadata
