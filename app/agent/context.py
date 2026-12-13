import json
from typing import Any

from app.agent.redactor import detect_pii_columns, redact_cell_value, redact_text
from app.schemas.answer import AnswerResponse
from app.schemas.dataset import DatasetProfile


def build_planner_prompt(
    *,
    question: str,
    profile: DatasetProfile,
    preview_rows: list[dict[str, Any]],
    send_sample_values: bool,
    recent_turns: list[tuple[str, AnswerResponse]],
    previous_error: str | None = None,
) -> str:
    """Build the planner user prompt with redacted dataset metadata and recent turns."""
    column_names = [col.name for col in profile.columns]
    pii_columns = detect_pii_columns(column_names, preview_rows)

    schema_summary: list[dict[str, Any]] = []
    for col in profile.columns:
        is_pii = col.name in pii_columns
        col_entry: dict[str, Any] = {
            "name": col.name,
            "type": col.inferred_type,
            "null_count": col.null_count,
            "unique_count": col.unique_count,
        }
        if col.min is not None:
            col_entry["min"] = col.min
        if col.max is not None:
            col_entry["max"] = col.max
        if col.mean is not None:
            col_entry["mean"] = col.mean
        if col.median is not None:
            col_entry["median"] = col.median
        if col.std is not None:
            col_entry["std"] = col.std
        if col.date_range is not None:
            col_entry["date_range"] = col.date_range

        if send_sample_values:
            samples: list[str] = []
            for row in preview_rows[:5]:
                raw_val = row.get(col.name)
                if raw_val is not None:
                    safe_val = redact_cell_value(raw_val, is_pii_column=is_pii)
                    if safe_val is not None and safe_val not in samples:
                        samples.append(safe_val)
                if len(samples) >= 3:
                    break
            col_entry["sample_values"] = samples
            if not is_pii and col.top_values:
                col_entry["top_values"] = [
                    {
                        "value": redact_cell_value(item.get("value"), is_pii_column=False),
                        "count": item.get("count"),
                    }
                    for item in col.top_values[:5]
                ]

        schema_summary.append(col_entry)

    dataset_payload = {
        "table": "data",
        "rows": profile.rows,
        "cols": profile.cols,
        "duplicate_rows": profile.duplicate_rows,
        "columns": schema_summary,
    }

    sections = [
        "<dataset>",
        json.dumps(dataset_payload, ensure_ascii=False),
        "</dataset>",
    ]

    if recent_turns:
        history_items = [
            {
                "question": redact_text(turn_q),
                "status": turn_resp.status,
                "answer": redact_text(turn_resp.text),
                "code": turn_resp.code,
            }
            for turn_q, turn_resp in recent_turns[-3:]
        ]
        sections.extend(
            [
                "<conversation_history>",
                json.dumps(history_items, ensure_ascii=False),
                "</conversation_history>",
            ]
        )

    if previous_error:
        sections.extend(
            [
                "<previous_attempt_error>",
                redact_text(previous_error),
                "</previous_attempt_error>",
            ]
        )

    sections.extend(
        [
            "<question>",
            question,
            "</question>",
        ]
    )
    return "\n".join(sections)


def build_phraser_prompt(
    *,
    question: str,
    columns: list[str],
    rows: list[list[Any]],
    assumptions: list[str],
    truncated: bool,
    pii_columns: set[str],
) -> str:
    """Build a redacted prompt containing only capped computed results for answer phrasing."""
    pii_indices = {idx for idx, name in enumerate(columns) if name in pii_columns}
    safe_rows = [
        [
            redact_cell_value(cell, is_pii_column=(idx in pii_indices))
            if isinstance(cell, str) or idx in pii_indices
            else cell
            for idx, cell in enumerate(row)
        ]
        for row in rows[:20]
    ]
    payload = {
        "question": question,
        "columns": columns,
        "rows": safe_rows,
        "total_returned_rows": len(rows),
        "truncated": truncated,
        "assumptions": assumptions,
    }
    return json.dumps(payload, ensure_ascii=False)
