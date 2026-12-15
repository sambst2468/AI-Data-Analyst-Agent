import os
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import dotenv_values

from app.schemas.dataset import DatasetDetailResponse, DatasetUploadResponse, SheetPreview
from ui.api_client import AnalystAPIClient, APIClientProtocol, APIError
from ui.components.views import (
    render_anomalies_and_trends_tab,
    render_ask_tab,
    render_awaiting_sheet_notice,
    render_overview_tab,
    render_report_tab,
)

_PRIVACY_NOTICE = (
    "Privacy notice: Schema metadata, column statistics, redacted sample values, "
    "and capped aggregated query results are sent to the configured third-party LLM provider. "
    "Use synthetic or non-sensitive data on free API tiers."
)


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex
    defaults: dict[str, Any] = {
        "dataset_id": None,
        "dataset_detail": None,
        "sheet_previews": {},
        "sheets": [],
        "answers": [],
        "conversation_id": None,
        "anomalies_result": None,
        "trends_result": None,
        "generated_report": None,
        "last_uploaded_sig": None,
        "sidebar_error": None,
        "ask_error": None,
        "anomalies_error": None,
        "trends_error": None,
        "report_error": None,
    }
    for key, val in defaults.items():
        st.session_state.setdefault(key, val)


def resolve_ui_config() -> tuple[str, str]:
    """Resolve BACKEND_URL and API_KEY from environment with .env fallback."""
    env_file = Path(".env")
    file_values = dotenv_values(env_file) if env_file.is_file() else {}
    backend_url = (
        os.environ.get("BACKEND_URL") or file_values.get("BACKEND_URL") or "http://localhost:8000"
    )
    api_key = os.environ.get("API_KEY") or file_values.get("API_KEY") or ""
    return str(backend_url), str(api_key)


def _get_api_client() -> APIClientProtocol:
    injected: APIClientProtocol | None = st.session_state.get("api_client")
    if injected is not None:
        return injected
    backend_url, api_key = resolve_ui_config()
    client = AnalystAPIClient(
        base_url=backend_url,
        session_id=str(st.session_state["session_id"]),
        api_key=api_key,
    )
    st.session_state["api_client"] = client
    return client


def _clear_dataset_state() -> None:
    for key in (
        "dataset_id",
        "dataset_detail",
        "conversation_id",
        "anomalies_result",
        "trends_result",
        "generated_report",
        "ask_error",
        "anomalies_error",
        "trends_error",
        "report_error",
    ):
        st.session_state[key] = None
    st.session_state["sheet_previews"] = {}
    st.session_state["sheets"] = []
    st.session_state["answers"] = []


def _apply_upload_result(client: APIClientProtocol, uploaded: DatasetUploadResponse) -> None:
    _clear_dataset_state()
    st.session_state["dataset_id"] = uploaded.dataset_id
    st.session_state["sheets"] = uploaded.sheets
    st.session_state["sheet_previews"] = uploaded.sheet_previews
    if uploaded.state == "ready":
        st.session_state["dataset_detail"] = client.get_dataset(uploaded.dataset_id)
        st.session_state["answers"] = client.list_answers(uploaded.dataset_id).answers


def _render_sidebar(client: APIClientProtocol) -> None:
    with st.sidebar:
        st.header("Dataset")
        uploaded_file = st.file_uploader(
            "Upload CSV or XLSX",
            type=["csv", "xlsx"],
            key="dataset_file_uploader",
        )
        if uploaded_file is not None:
            sig = (uploaded_file.name, uploaded_file.size)
            if sig != st.session_state.get("last_uploaded_sig"):
                st.session_state["last_uploaded_sig"] = sig
                with st.spinner("Uploading and profiling dataset..."):
                    try:
                        upload_resp = client.upload_dataset(
                            uploaded_file.name, uploaded_file.getvalue()
                        )
                        _apply_upload_result(client, upload_resp)
                        st.session_state["sidebar_error"] = None
                    except APIError as exc:
                        st.session_state["sidebar_error"] = exc.format_line()
                    except Exception:
                        st.session_state["sidebar_error"] = "[CLIENT_ERROR] File upload failed."
        else:
            st.session_state["last_uploaded_sig"] = None

        sidebar_error: str | None = st.session_state.get("sidebar_error")
        if sidebar_error:
            st.error(sidebar_error)

        dataset_id: str | None = st.session_state.get("dataset_id")
        detail: DatasetDetailResponse | None = st.session_state.get("dataset_detail")
        sheets: list[str] = st.session_state.get("sheets") or []

        if dataset_id and (len(sheets) > 1 or detail is None):
            current_index = 0
            if detail and detail.sheet and detail.sheet in sheets:
                current_index = sheets.index(detail.sheet)
            selected_sheet = st.selectbox(
                "Select worksheet",
                options=sheets,
                index=current_index,
                key=f"sheet_select_{dataset_id}",
            )
            if st.button("Load sheet", key=f"load_sheet_{dataset_id}"):
                with st.spinner("Processing selected worksheet..."):
                    try:
                        updated = client.select_sheet(dataset_id, selected_sheet)
                        st.session_state["dataset_detail"] = updated
                        st.session_state["answers"] = client.list_answers(dataset_id).answers
                        st.session_state["conversation_id"] = None
                        st.session_state["anomalies_result"] = None
                        st.session_state["trends_result"] = None
                        st.session_state["generated_report"] = None
                        st.session_state["sidebar_error"] = None
                    except APIError as exc:
                        st.session_state["sidebar_error"] = exc.format_line()
                    except Exception:
                        st.session_state["sidebar_error"] = "[CLIENT_ERROR] Sheet selection failed."

        detail = st.session_state.get("dataset_detail")
        if detail is not None:
            st.subheader("Dataset summary")
            st.text(f"File: {detail.original_name}")
            if detail.sheet:
                st.text(f"Sheet: {detail.sheet}")
            st.text(f"Rows: {detail.rows} | Columns: {detail.cols}")
            if detail.profile is not None:
                st.text(f"Duplicate rows: {detail.profile.duplicate_rows}")
        elif dataset_id is not None:
            st.info("Workbook uploaded. Choose a sheet above to finish loading.")
        else:
            st.text("No dataset loaded yet.")

        if dataset_id is not None and st.button("Delete dataset", key=f"delete_{dataset_id}"):
            with st.spinner("Deleting dataset..."):
                try:
                    client.delete_dataset(dataset_id)
                    _clear_dataset_state()
                    st.session_state["sidebar_error"] = None
                except APIError as exc:
                    st.session_state["sidebar_error"] = exc.format_line()
                except Exception:
                    st.session_state["sidebar_error"] = "[CLIENT_ERROR] Dataset delete failed."
                st.rerun()

        st.divider()
        st.info(_PRIVACY_NOTICE)


def main() -> None:
    """Render the AI Data Analyst Agent Streamlit UI."""
    st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")
    _init_session_state()
    client = _get_api_client()
    _render_sidebar(client)

    st.title("AI Data Analyst Agent")

    dataset_id: str | None = st.session_state.get("dataset_id")
    detail: DatasetDetailResponse | None = st.session_state.get("dataset_detail")
    sheet_previews: dict[str, SheetPreview] = st.session_state.get("sheet_previews") or {}
    answers = st.session_state.get("answers") or []

    tab_overview, tab_ask, tab_analytics, tab_report = st.tabs(
        ["Overview", "Ask", "Anomalies and Trends", "Report"]
    )

    if dataset_id is None:
        with tab_overview:
            st.info("Upload a CSV or Excel file in the sidebar to begin.")
        with tab_ask:
            st.info("Upload a dataset first to ask questions.")
        with tab_analytics:
            st.info("Upload a dataset first to detect anomalies or trends.")
        with tab_report:
            st.info("Upload a dataset and run analyses before generating a PDF report.")
        return

    if detail is None or detail.state != "ready":
        with tab_overview:
            render_awaiting_sheet_notice(sheet_previews)
        with tab_ask:
            st.info("Select a worksheet in the sidebar before asking questions.")
        with tab_analytics:
            st.info("Select a worksheet in the sidebar before running analysis.")
        with tab_report:
            st.info("Select a worksheet in the sidebar before creating a report.")
        return

    with tab_overview:
        render_overview_tab(detail)
    with tab_ask:
        render_ask_tab(client, detail, answers)
    with tab_analytics:
        render_anomalies_and_trends_tab(client, detail)
    with tab_report:
        render_report_tab(client, detail, answers)


main()
