from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.formatting import format_number, format_table_for_display, is_numeric_value
from app.schemas.analytics import AnomaliesResponse, TrendsResponse
from app.schemas.answer import AnswerHistoryItem, AnswerResponse
from app.schemas.dataset import DatasetDetailResponse, SheetPreview
from ui.api_client import APIClientProtocol, APIError
from ui.components.suggestions import build_suggested_questions


def _show_api_error(exc: APIError) -> None:
    st.error(exc.format_line())


def _render_plotly_dict(chart_payload: dict[str, Any] | None, *, chart_key: str) -> None:
    if not chart_payload:
        return
    try:
        figure = go.Figure(chart_payload)
        st.plotly_chart(figure, width="stretch", key=chart_key)
    except Exception:
        st.text("Chart could not be rendered.")


def _display_dataframe(columns: list[str], rows: list[list[Any]]) -> pd.DataFrame:
    formatted_cols, formatted_rows = format_table_for_display(columns, rows)
    return pd.DataFrame(formatted_rows, columns=formatted_cols)


def _format_profile_val(value: Any) -> str:
    if value is None:
        return ""
    if is_numeric_value(value):
        return format_number(value)
    return str(value)


def _pick_row_identifier(row: dict[str, Any], row_number: int) -> str:
    for key, val in row.items():
        lowered = key.lower()
        if (lowered == "id" or lowered.endswith("_id")) and val is not None:
            return str(val)
    return f"row {row_number}"


def render_awaiting_sheet_notice(sheet_previews: dict[str, SheetPreview]) -> None:
    """Display raw previews while waiting for the user to select a worksheet."""
    st.info("Select a sheet in the sidebar to process this workbook.")
    if not sheet_previews:
        st.text("No sheet previews available.")
        return
    for name, preview in sheet_previews.items():
        st.subheader("Sheet preview")
        st.text(f"Sheet: {name}")
        if preview.columns and preview.rows:
            st.dataframe(pd.DataFrame(preview.rows, columns=preview.columns), width="stretch")
        else:
            st.text("No preview rows available for this sheet.")


def render_overview_tab(detail: DatasetDetailResponse) -> None:
    """Render data preview, column profile, warnings, and cleaning log."""
    st.subheader("Dataset preview")
    if detail.preview:
        preview_cols = list(detail.preview[0].keys())
        preview_rows = [[row.get(col) for col in preview_cols] for row in detail.preview]
        st.dataframe(_display_dataframe(preview_cols, preview_rows), width="stretch")
    else:
        st.text("No preview rows available.")

    st.subheader("Column profile")
    if detail.profile and detail.profile.columns:
        profile_rows = [
            {
                "column": col.name,
                "original_name": col.original_name,
                "type": col.inferred_type,
                "null_count": format_number(col.null_count),
                "unique_count": format_number(col.unique_count),
                "min": _format_profile_val(col.min),
                "max": _format_profile_val(col.max),
                "mean": _format_profile_val(col.mean),
                "median": _format_profile_val(col.median),
                "std": _format_profile_val(col.std),
            }
            for col in detail.profile.columns
        ]
        st.dataframe(pd.DataFrame(profile_rows), width="stretch")
    else:
        st.text("No column profile available.")

    st.subheader("Data quality warnings")
    if detail.warnings:
        for warning in detail.warnings:
            st.warning("Data quality notice")
            st.text(warning)
    else:
        st.text("No data quality warnings.")

    st.subheader("Cleaning log")
    if detail.cleaning_log:
        log_rows = [
            {
                "action": step.action,
                "column": step.column or "",
                "details": step.details,
            }
            for step in detail.cleaning_log
        ]
        st.dataframe(pd.DataFrame(log_rows), width="stretch")
    else:
        st.text("No cleaning transformations logged.")


def render_answer_card(answer: AnswerResponse, *, card_key: str) -> None:
    """Render one answer cleanly using plain text, charts, tables, and an expander."""
    if answer.status == "clarify":
        st.info("Clarification needed")
    elif answer.status == "unanswerable":
        st.warning("Dataset cannot answer this question")
    elif answer.status == "failed":
        st.error("Analysis failed after retry attempts")

    st.text(answer.text)

    if answer.warnings:
        for warning in answer.warnings:
            st.text(f"Warning: {warning}")

    _render_plotly_dict(answer.chart, chart_key=f"chart_{card_key}")

    if answer.columns and answer.rows:
        st.dataframe(_display_dataframe(answer.columns, answer.rows), width="stretch")
        if answer.truncated:
            st.text("Result output was capped at 1,000 rows.")

    if answer.insights:
        st.text("Insights:")
        for insight in answer.insights:
            itype = str(insight.get("type", "observation"))
            itext = str(insight.get("text", ""))
            st.text(f"- [{itype}] {itext}")

    with st.expander("Query and assumptions"):
        if answer.code:
            lang = "python" if answer.engine == "pandas" else "sql"
            st.text(f"Engine: {(answer.engine or 'sql').upper()}")
            st.code(answer.code, language=lang)
        else:
            st.text("No query code executed for this response.")
        if answer.assumptions:
            st.text("Assumptions:")
            for assumption in answer.assumptions:
                st.text(f"- {assumption}")
        else:
            st.text("No additional assumptions.")


def _submit_question(client: APIClientProtocol, dataset_id: str, question: str) -> None:
    clean_question = question.strip()
    if not clean_question:
        return
    with st.spinner("Running analysis..."):
        try:
            answer = client.ask(
                dataset_id,
                clean_question,
                conversation_id=st.session_state.get("conversation_id"),
            )
            st.session_state["conversation_id"] = answer.conversation_id
            history = client.list_answers(dataset_id)
            st.session_state["answers"] = history.answers
            st.session_state["ask_error"] = None
        except APIError as exc:
            st.session_state["ask_error"] = exc.format_line()
        except Exception:
            st.session_state["ask_error"] = "[CLIENT_ERROR] Unable to complete question request."
    st.rerun()


def render_ask_tab(
    client: APIClientProtocol,
    detail: DatasetDetailResponse,
    answers: list[AnswerHistoryItem],
) -> None:
    """Render schema-based suggested questions, conversation history, and chat input."""
    st.subheader("Suggested questions")
    suggestions = build_suggested_questions(detail.profile)
    if suggestions:
        cols = st.columns(len(suggestions))
        for idx, suggestion in enumerate(suggestions):
            if cols[idx].button(suggestion, key=f"suggest_{detail.dataset_id}_{idx}"):
                _submit_question(client, detail.dataset_id, suggestion)

    ask_error: str | None = st.session_state.get("ask_error")
    if ask_error:
        st.error(ask_error)

    if not answers:
        st.info("Ask a question below or click a suggested question to analyze your data.")
    else:
        for item in answers:
            with st.chat_message("user"):
                st.text(item.question)
            with st.chat_message("assistant"):
                render_answer_card(item.response, card_key=item.answer_id)

    prompt = st.chat_input(
        "Ask a plain-English question about your dataset...",
        key=f"ask_chat_input_{detail.dataset_id}",
    )
    if prompt:
        _submit_question(client, detail.dataset_id, prompt)


def _render_anomalies_section(
    client: APIClientProtocol,
    detail: DatasetDetailResponse,
    numeric_cols: list[str],
) -> None:
    st.subheader("Anomaly detection")
    if not numeric_cols:
        st.info("No numeric columns are available for anomaly detection.")
        return

    selected_cols = st.multiselect(
        "Numeric columns (leave empty for all eligible)",
        options=numeric_cols,
        key=f"anom_cols_{detail.dataset_id}",
    )
    method = st.selectbox(
        "Detection method",
        options=["iqr", "modified_zscore", "isolation_forest"],
        key=f"anom_method_{detail.dataset_id}",
    )

    if st.button("Detect anomalies", key=f"run_anom_{detail.dataset_id}"):
        with st.spinner("Detecting unusual values..."):
            try:
                result = client.detect_anomalies(
                    detail.dataset_id,
                    columns=selected_cols or None,
                    method=method,
                )
                st.session_state["anomalies_result"] = result
                st.session_state["anomalies_error"] = None
            except APIError as exc:
                st.session_state["anomalies_error"] = exc.format_line()
            except Exception:
                st.session_state["anomalies_error"] = "[CLIENT_ERROR] Anomaly detection failed."

    anom_error: str | None = st.session_state.get("anomalies_error")
    if anom_error:
        st.error(anom_error)

    anom_result: AnomaliesResponse | None = st.session_state.get("anomalies_result")
    if anom_result is None:
        st.text("Run anomaly detection to inspect unusual values.")
        return

    for warning in anom_result.warnings:
        st.warning("Anomaly notice")
        st.text(warning)

    _render_plotly_dict(anom_result.chart, chart_key=f"anom_chart_{detail.dataset_id}")

    for col_res in anom_result.results:
        lower = col_res.thresholds.get("lower")
        upper = col_res.thresholds.get("upper")
        if is_numeric_value(lower) and is_numeric_value(upper):
            st.text(
                f"Normal IQR bounds for {col_res.column}: "
                f"{format_number(lower)} to {format_number(upper)}"
            )

    flagged_cols = [res for res in anom_result.results if res.flagged]
    multi_col = len(flagged_cols) > 1
    flagged_table: list[dict[str, Any]] = []
    for col_res in flagged_cols:
        for flagged in col_res.flagged:
            entry: dict[str, Any] = {}
            if multi_col:
                entry["column"] = col_res.column
            entry["identifier"] = _pick_row_identifier(flagged.row, flagged.row_number)
            entry["row_number"] = format_number(flagged.row_number)
            entry["value"] = (
                format_number(flagged.value)
                if is_numeric_value(flagged.value)
                else str(flagged.value)
            )
            flagged_table.append(entry)
    if flagged_table:
        st.dataframe(pd.DataFrame(flagged_table), width="stretch")
    else:
        st.info("No unusual values flagged.")

    if anom_result.skipped:
        skipped_rows = [
            {"column": item.column, "reason": item.reason} for item in anom_result.skipped
        ]
        st.text("Skipped columns:")
        st.dataframe(pd.DataFrame(skipped_rows), width="stretch")


def _render_trends_section(
    client: APIClientProtocol,
    detail: DatasetDetailResponse,
    all_cols: list[str],
    numeric_cols: list[str],
) -> None:
    st.subheader("Trend analysis")
    date_candidates = [
        col.name
        for col in (detail.profile.columns if detail.profile else [])
        if col.inferred_type in {"datetime", "text"}
    ]
    if not date_candidates:
        date_candidates = all_cols

    if not date_candidates or not numeric_cols:
        st.info("Trend analysis requires at least one date column and one numeric column.")
        return

    date_col = st.selectbox(
        "Date column",
        options=date_candidates,
        key=f"trend_date_{detail.dataset_id}",
    )
    value_col = st.selectbox(
        "Value column",
        options=numeric_cols,
        key=f"trend_value_{detail.dataset_id}",
    )
    aggregation = st.selectbox(
        "Aggregation",
        options=["auto", "day", "week", "month"],
        key=f"trend_agg_{detail.dataset_id}",
    )

    if st.button("Analyze trend", key=f"run_trend_{detail.dataset_id}"):
        with st.spinner("Analyzing trends..."):
            try:
                trend_res = client.detect_trends(
                    detail.dataset_id,
                    date_column=date_col,
                    value_column=value_col,
                    aggregation=aggregation,
                )
                st.session_state["trends_result"] = trend_res
                st.session_state["trends_error"] = None
            except APIError as exc:
                st.session_state["trends_error"] = exc.format_line()
            except Exception:
                st.session_state["trends_error"] = "[CLIENT_ERROR] Trend analysis failed."

    trend_error: str | None = st.session_state.get("trends_error")
    if trend_error:
        st.error(trend_error)

    trend_result: TrendsResponse | None = st.session_state.get("trends_result")
    if trend_result is None:
        st.text("Run trend analysis to inspect direction, slope, and unusual periods.")
        return

    st.text(trend_result.text)
    for warning in trend_result.warnings:
        st.warning("Trend notice")
        st.text(warning)

    _render_plotly_dict(trend_result.chart, chart_key=f"trend_chart_{detail.dataset_id}")

    if trend_result.anomalies:
        anom_rows = [
            {
                "period": item.period,
                "value": format_number(item.value),
                "expected": format_number(item.expected),
                "residual": format_number(item.residual),
                "reason": item.reason,
            }
            for item in trend_result.anomalies
        ]
        st.text("Flagged time anomalies:")
        st.dataframe(pd.DataFrame(anom_rows), width="stretch")


def render_anomalies_and_trends_tab(
    client: APIClientProtocol,
    detail: DatasetDetailResponse,
) -> None:
    """Render anomaly detection and trend analysis controls and outputs."""
    cols = detail.profile.columns if detail.profile else []
    all_col_names = [col.name for col in cols]
    numeric_cols = [col.name for col in cols if col.inferred_type in {"integer", "float"}]
    _render_anomalies_section(client, detail, numeric_cols)
    st.divider()
    _render_trends_section(client, detail, all_col_names, numeric_cols)


def render_report_tab(
    client: APIClientProtocol,
    detail: DatasetDetailResponse,
    answers: list[AnswerHistoryItem],
) -> None:
    """Render answer selection, report generation, and PDF download controls."""
    st.subheader("PDF Report")
    if not answers:
        st.info("Ask at least one question in the Ask tab before generating a report.")
        return

    title = st.text_input(
        "Report title",
        value=f"{detail.original_name} Analysis Report",
        key=f"report_title_{detail.dataset_id}",
    )

    selected_ids: list[str] = []
    st.text("Select answers to include:")
    for idx, item in enumerate(answers, start=1):
        preview = " ".join(item.question.split())[:80]
        checked = st.checkbox(
            f"Question {idx}",
            value=True,
            key=f"report_check_{item.answer_id}",
        )
        st.text(f"Q{idx}: {preview}")
        if checked:
            selected_ids.append(item.answer_id)

    if st.button("Generate PDF report", key=f"generate_report_{detail.dataset_id}"):
        clean_title = title.strip() or "Analysis Report"
        if not selected_ids:
            st.warning("Select at least one answer to include in the PDF report.")
        else:
            with st.spinner("Generating PDF report..."):
                try:
                    created = client.create_report(detail.dataset_id, selected_ids, clean_title)
                    pdf_bytes = client.download_report(created.report_id)
                    st.session_state["generated_report"] = {
                        "report_id": created.report_id,
                        "filename": f"report_{created.report_id}.pdf",
                        "bytes": pdf_bytes,
                    }
                    st.session_state["report_error"] = None
                except APIError as exc:
                    st.session_state["report_error"] = exc.format_line()
                except Exception:
                    st.session_state["report_error"] = "[CLIENT_ERROR] Report generation failed."

    report_error: str | None = st.session_state.get("report_error")
    if report_error:
        st.error(report_error)

    generated: dict[str, Any] | None = st.session_state.get("generated_report")
    if generated is not None:
        st.download_button(
            "Download PDF report",
            data=generated["bytes"],
            file_name=generated["filename"],
            mime="application/pdf",
            key=f"download_report_{generated['report_id']}",
        )
