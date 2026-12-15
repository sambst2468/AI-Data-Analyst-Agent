from pathlib import Path
from typing import Any

import httpx
from streamlit.testing.v1 import AppTest

from app.schemas.analytics import (
    AnomaliesResponse,
    ColumnAnomalyResult,
    FlaggedAnomaly,
    TrendPoint,
    TrendsResponse,
)
from app.schemas.answer import AnswerHistoryItem, AnswerHistoryResponse, AnswerResponse
from app.schemas.dataset import (
    CleaningStep,
    ColumnProfile,
    DatasetDetailResponse,
    DatasetProfile,
    DatasetUploadResponse,
    DeleteDatasetResponse,
    SheetPreview,
)
from app.schemas.report import CreateReportResponse
from ui.api_client import AnalystAPIClient, APIError

UI_APP_PATH = Path(__file__).resolve().parent.parent.parent / "ui" / "streamlit_app.py"


class _FakeAPIClient:
    def __init__(self) -> None:
        self.session_id = "ui-test-session"
        self.upload_error: APIError | None = None
        self.ask_error: APIError | None = None
        self.upload_mode: str = "csv"
        self.asks: list[dict[str, Any]] = []
        self.answers: list[AnswerHistoryItem] = []
        self.deleted_ids: list[str] = []
        self.selected_sheets: list[str] = []
        self.anomalies_calls: list[dict[str, Any]] = []
        self.trends_calls: list[dict[str, Any]] = []
        self.report_calls: list[dict[str, Any]] = []
        self.queued_answers: list[AnswerResponse] = []

    def health(self) -> dict[str, Any]:
        return {"status": "ok"}

    def _ready_detail(self, *, sheet: str | None = None) -> DatasetDetailResponse:
        return DatasetDetailResponse(
            dataset_id="ds_1",
            original_name="workbook.xlsx" if sheet else "hr.csv",
            state="ready",
            sheet=sheet,
            sheets=["Summary", "HR"] if sheet else [],
            column_map={"Department": "department"},
            rows=200,
            cols=4,
            preview=[
                {
                    "employee_id": "E001",
                    "department": "Sales",
                    "attrition": "Yes",
                    "salary": 50000,
                }
            ],
            profile=DatasetProfile(
                rows=200,
                cols=4,
                duplicate_rows=0,
                columns=[
                    ColumnProfile(
                        name="employee_id",
                        original_name="employee_id",
                        inferred_type="text",
                        null_count=0,
                        unique_count=200,
                    ),
                    ColumnProfile(
                        name="department",
                        original_name="department",
                        inferred_type="text",
                        null_count=0,
                        unique_count=4,
                    ),
                    ColumnProfile(
                        name="attrition",
                        original_name="attrition",
                        inferred_type="text",
                        null_count=0,
                        unique_count=2,
                    ),
                    ColumnProfile(
                        name="salary",
                        original_name="salary",
                        inferred_type="integer",
                        null_count=0,
                        unique_count=22,
                        min=50000,
                        max=500000,
                        mean=66085.0,
                        median=59500.0,
                        std=54500.0,
                    ),
                ],
            ),
            cleaning_log=[
                CleaningStep(
                    action="normalize_headers",
                    column=None,
                    details="Normalized headers to snake_case.",
                )
            ],
            warnings=[],
            created_at="2026-12-15T00:00:00+00:00",
        )

    def upload_dataset(self, filename: str, content: bytes) -> DatasetUploadResponse:
        if self.upload_error is not None:
            raise self.upload_error
        if self.upload_mode == "multi_sheet":
            return DatasetUploadResponse(
                dataset_id="ds_1",
                original_name=filename,
                state="awaiting_sheet",
                sheets=["Summary", "HR"],
                sheet_previews={
                    "Summary": SheetPreview(
                        sheet="Summary", columns=["metric"], rows=[["Headcount"]]
                    ),
                    "HR": SheetPreview(sheet="HR", columns=["employee_id"], rows=[["E001"]]),
                },
            )
        detail = self._ready_detail()
        return DatasetUploadResponse(
            dataset_id="ds_1",
            original_name=filename,
            state="ready",
            rows=detail.rows,
            cols=detail.cols,
            preview=detail.preview,
            profile=detail.profile,
            cleaning_log=detail.cleaning_log,
            warnings=detail.warnings,
        )

    def select_sheet(self, dataset_id: str, sheet: str) -> DatasetDetailResponse:
        self.selected_sheets.append(sheet)
        return self._ready_detail(sheet=sheet)

    def get_dataset(self, dataset_id: str) -> DatasetDetailResponse:
        return self._ready_detail()

    def list_answers(self, dataset_id: str) -> AnswerHistoryResponse:
        return AnswerHistoryResponse(dataset_id=dataset_id, answers=list(self.answers))

    def delete_dataset(self, dataset_id: str) -> DeleteDatasetResponse:
        self.deleted_ids.append(dataset_id)
        self.answers = []
        return DeleteDatasetResponse(deleted=True, dataset_id=dataset_id)

    def ask(
        self,
        dataset_id: str,
        question: str,
        conversation_id: str | None = None,
    ) -> AnswerResponse:
        self.asks.append(
            {
                "dataset_id": dataset_id,
                "question": question,
                "conversation_id": conversation_id,
            }
        )
        if self.ask_error is not None:
            raise self.ask_error

        if self.queued_answers:
            response = self.queued_answers.pop(0)
        else:
            response = AnswerResponse(
                answer_id=f"ans_{len(self.asks)}",
                conversation_id=conversation_id or "conv_1",
                status="ok",
                text="Sales has the highest attrition rate at 30.0% (12 of 40).",
                engine="sql",
                code="SELECT department, attrition_rate FROM data",
                columns=["department", "headcount", "leavers", "attrition_rate"],
                rows=[["Sales", 40, 12, 30.0]],
                chart={
                    "data": [{"type": "bar", "x": ["Sales"], "y": [30.0]}],
                    "layout": {"title": {"text": "Attrition Rate by Department"}},
                },
                assumptions=["Attrition rate = leavers / headcount"],
                insights=[{"type": "observation", "text": "Sales attrition rate is 30.0%."}],
                warnings=[],
            )
        self.answers.append(
            AnswerHistoryItem(
                answer_id=response.answer_id,
                conversation_id=response.conversation_id,
                question=question,
                response=response,
                created_at="2026-12-15T00:00:01+00:00",
            )
        )
        return response

    def detect_anomalies(
        self,
        dataset_id: str,
        *,
        columns: list[str] | None,
        method: str,
    ) -> AnomaliesResponse:
        self.anomalies_calls.append(
            {"dataset_id": dataset_id, "columns": columns, "method": method}
        )
        return AnomaliesResponse(
            method="iqr",
            results=[
                ColumnAnomalyResult(
                    column="salary",
                    thresholds={"lower": 39375.0, "upper": 80375.0, "iqr": 10250.0},
                    count=1,
                    flagged=[
                        FlaggedAnomaly(
                            row_number=7,
                            value=500000,
                            reason="Outside IQR bounds",
                            row={"employee_id": "E007", "salary": 500000},
                        )
                    ],
                )
            ],
            skipped=[],
            chart=None,
            warnings=[],
        )

    def detect_trends(
        self,
        dataset_id: str,
        *,
        date_column: str,
        value_column: str,
        aggregation: str,
    ) -> TrendsResponse:
        self.trends_calls.append(
            {
                "dataset_id": dataset_id,
                "date_column": date_column,
                "value_column": value_column,
                "aggregation": aggregation,
            }
        )
        return TrendsResponse(
            status="ok",
            direction="increasing",
            slope=50.0,
            p_value=1.5e-18,
            aggregation="month",
            points=[TrendPoint(period="2024-01", value=1000.0, trend_value=1000.0)],
            partial_periods=[],
            anomalies=[],
            chart=None,
            text=(
                "Salary is increasing by about 50 per month over 24 months "
                "(statistically significant, p < 0.001)."
            ),
            warnings=[],
        )

    def create_report(
        self,
        dataset_id: str,
        answer_ids: list[str],
        title: str,
    ) -> CreateReportResponse:
        self.report_calls.append(
            {"dataset_id": dataset_id, "answer_ids": answer_ids, "title": title}
        )
        return CreateReportResponse(
            report_id="rep_1",
            dataset_id=dataset_id,
            title=title,
            answer_count=len(answer_ids),
            download_url="/api/v1/reports/rep_1",
            created_at="2026-12-15T00:00:02+00:00",
        )

    def download_report(self, report_id: str) -> bytes:
        return b"%PDF-1.4\n%fake-pdf"


def test_R08_streamlit_upload_error_and_answer_rendering() -> None:
    fake_client = _FakeAPIClient()
    fake_client.queued_answers = [
        AnswerResponse(
            answer_id="ans_1",
            conversation_id="conv_xyz",
            status="ok",
            text="Sales has the highest attrition rate at 30.0% (12 of 40).",
            engine="sql",
            code="SELECT department, attrition_rate FROM data",
            columns=["department", "attrition_rate"],
            rows=[["Sales <script>alert(1)</script>", 0.3]],
            chart={
                "data": [{"type": "bar", "x": ["Sales"], "y": [0.3]}],
                "layout": {"title": {"text": "Attrition Rate"}},
            },
            assumptions=["Attrition rate = leavers / headcount"],
            insights=[{"type": "observation", "text": "Sales attrition rate is 30.0%."}],
        ),
        AnswerResponse(
            answer_id="ans_2",
            conversation_id="conv_xyz",
            status="clarify",
            text="Did you mean salary or department? <b>markup</b>",
        ),
    ]

    at = AppTest.from_file(UI_APP_PATH, default_timeout=10)
    at.session_state["api_client"] = fake_client
    at.run()
    assert not at.exception
    assert any("Privacy notice:" in elem.value for elem in at.sidebar.info)
    assert any("Upload a CSV or Excel file" in elem.value for elem in at.info)

    at.sidebar.file_uploader[0].upload(
        "hr.csv", b"employee_id,department,attrition,salary\n", "text/csv"
    )
    at.run()
    assert not at.exception
    sidebar_texts = [elem.value for elem in at.sidebar.text]
    assert any("File: hr.csv" in text for text in sidebar_texts)
    assert any("Rows: 200 | Columns: 4" in text for text in sidebar_texts)
    assert len(at.dataframe) >= 3

    at.chat_input[0].set_value("Which department has the highest attrition rate?").run()
    assert not at.exception
    assert not at.html
    all_texts = [elem.value for elem in at.text]
    assert any("Sales has the highest attrition rate at 30.0%" in text for text in all_texts)
    assert any("Engine: SQL" in text for text in all_texts)
    assert any("Sales attrition rate is 30.0%." in text for text in all_texts)
    assert any("SELECT department, attrition_rate FROM data" in c.value for c in at.code)
    assert any(
        "30.0%" in df.value.to_string()
        for df in at.dataframe
        if "attrition_rate" in df.value.columns
    )

    at.chat_input[0].set_value("Break it down <script>alert(1)</script>").run()
    assert not at.exception
    assert fake_client.asks[1]["conversation_id"] == "conv_xyz"
    assert any("Did you mean salary or department? <b>markup</b>" in e.value for e in at.text)
    assert any("Clarification needed" in e.value for e in at.info)

    anom_btn = next(b for b in at.button if b.label == "Detect anomalies")
    anom_btn.click().run()
    assert not at.exception
    assert len(fake_client.anomalies_calls) == 1
    assert any("Normal IQR bounds for salary: 39,375 to 80,375" in e.value for e in at.text)
    anom_dfs = [
        df.value
        for df in at.dataframe
        if list(df.value.columns) == ["identifier", "row_number", "value"]
    ]
    assert anom_dfs
    assert anom_dfs[0].iloc[0].to_dict() == {
        "identifier": "E007",
        "row_number": "7",
        "value": "500,000",
    }

    trend_btn = next(b for b in at.button if b.label == "Analyze trend")
    trend_btn.click().run()
    assert not at.exception
    assert len(fake_client.trends_calls) == 1

    rep_btn = next(b for b in at.button if b.label == "Generate PDF report")
    rep_btn.click().run()
    assert not at.exception
    assert len(fake_client.report_calls) == 1
    assert len(at.download_button) == 1

    fake_client.ask_error = APIError(
        status_code=429,
        code="RATE_LIMIT_EXCEEDED",
        message="Rate limit exceeded:\nmaximum 20 questions",
    )
    at.chat_input[0].set_value("Too many questions").run()
    assert not at.exception
    assert any(
        "[RATE_LIMIT_EXCEEDED] Rate limit exceeded: maximum 20 questions" in e.value
        for e in at.error
    )

    err_at = AppTest.from_file(UI_APP_PATH, default_timeout=10)
    err_client = _FakeAPIClient()
    err_client.upload_error = APIError(
        status_code=413,
        code="PAYLOAD_TOO_LARGE",
        message="Uploaded file exceeds 25 MB limit.",
    )
    err_at.session_state["api_client"] = err_client
    err_at.run()
    err_at.sidebar.file_uploader[0].upload("huge.csv", b"a,b\n1,2\n", "text/csv")
    err_at.run()
    assert not err_at.exception
    assert any(
        "[PAYLOAD_TOO_LARGE] Uploaded file exceeds 25 MB limit." in e.value
        for e in err_at.sidebar.error
    )


def test_streamlit_sheet_selection_and_delete_dataset() -> None:
    fake_client = _FakeAPIClient()
    fake_client.upload_mode = "multi_sheet"
    at = AppTest.from_file(UI_APP_PATH, default_timeout=10)
    at.session_state["api_client"] = fake_client
    at.run()

    at.sidebar.file_uploader[0].upload("multi.xlsx", b"PK\x03\x04dummy", "application/octet-stream")
    at.run()
    assert not at.exception
    assert any("Select a sheet in the sidebar" in e.value for e in at.info)

    load_btn = next(b for b in at.sidebar.button if b.label == "Load sheet")
    load_btn.click().run()
    assert not at.exception
    assert fake_client.selected_sheets == ["Summary"]
    assert any("Sheet: Summary" in e.value for e in at.sidebar.text)

    del_btn = next(b for b in at.sidebar.button if b.label == "Delete dataset")
    del_btn.click().run()
    assert not at.exception
    assert fake_client.deleted_ids == ["ds_1"]
    assert any("No dataset loaded yet." in e.value for e in at.sidebar.text)


def test_api_client_headers_and_error_formatting() -> None:
    captured_headers: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(
            404,
            json={
                "error": {
                    "code": "DATASET_NOT_FOUND",
                    "message": "Dataset missing.\nTry again.",
                    "request_id": "req-1",
                }
            },
        )

    client = AnalystAPIClient(
        base_url="http://api.local",
        session_id="sess-123",
        api_key="secret-key",
        transport=httpx.MockTransport(_handler),
    )
    assert client.health() == {"status": "ok"}
    assert "x-api-key" not in captured_headers[0]

    try:
        client.get_dataset("missing")
    except APIError as exc:
        assert exc.format_line() == "[DATASET_NOT_FOUND] Dataset missing. Try again."
    else:
        raise AssertionError("Expected APIError was not raised")

    assert captured_headers[1]["x-session-id"] == "sess-123"
    assert captured_headers[1]["x-api-key"] == "secret-key"
