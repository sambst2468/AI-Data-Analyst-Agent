from typing import Any, Protocol

import httpx

from app.schemas.analytics import AnomaliesResponse, TrendsResponse
from app.schemas.answer import AnswerHistoryResponse, AnswerResponse
from app.schemas.dataset import (
    DatasetDetailResponse,
    DatasetUploadResponse,
    DeleteDatasetResponse,
)
from app.schemas.report import CreateReportResponse


class APIError(Exception):
    """Structured error raised when an API request fails."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.request_id = request_id

    def format_line(self) -> str:
        """Return a safe single-line user-facing error message without stack traces."""
        clean_msg = " ".join(self.message.split()) or "Request failed."
        return f"[{self.code}] {clean_msg}"


class APIClientProtocol(Protocol):
    """Typed client contract used by Streamlit pages and AppTest doubles."""

    session_id: str

    def health(self) -> dict[str, Any]:
        """Check backend health."""

    def upload_dataset(self, filename: str, content: bytes) -> DatasetUploadResponse:
        """Upload a CSV or XLSX dataset."""

    def select_sheet(self, dataset_id: str, sheet: str) -> DatasetDetailResponse:
        """Select a sheet for a multi-sheet XLSX upload."""

    def get_dataset(self, dataset_id: str) -> DatasetDetailResponse:
        """Retrieve schema, profile, preview, and cleaning log."""

    def list_answers(self, dataset_id: str) -> AnswerHistoryResponse:
        """Fetch saved answers for a dataset."""

    def delete_dataset(self, dataset_id: str) -> DeleteDatasetResponse:
        """Delete a dataset and all associated artifacts."""

    def ask(
        self,
        dataset_id: str,
        question: str,
        conversation_id: str | None = None,
    ) -> AnswerResponse:
        """Ask a natural-language question against a dataset."""

    def detect_anomalies(
        self,
        dataset_id: str,
        *,
        columns: list[str] | None,
        method: str,
    ) -> AnomaliesResponse:
        """Run deterministic anomaly detection on dataset columns."""

    def detect_trends(
        self,
        dataset_id: str,
        *,
        date_column: str,
        value_column: str,
        aggregation: str,
    ) -> TrendsResponse:
        """Run deterministic trend detection on a date/value column pair."""

    def create_report(
        self,
        dataset_id: str,
        answer_ids: list[str],
        title: str,
    ) -> CreateReportResponse:
        """Generate a PDF report from selected answers."""

    def download_report(self, report_id: str) -> bytes:
        """Download generated PDF bytes for a report ID."""


class AnalystAPIClient:
    """HTTP client communicating exclusively with the FastAPI backend."""

    def __init__(
        self,
        *,
        base_url: str,
        session_id: str,
        api_key: str = "",
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self.session_id = session_id
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"X-Session-ID": self.session_id}
        if self._api_key.strip():
            headers["X-API-Key"] = self._api_key.strip()
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        include_auth: bool = True,
        json_body: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> httpx.Response:
        url = f"{self._base_url}/api/v1{path}"
        headers = self._headers() if include_auth else {}
        try:
            with httpx.Client(timeout=self._timeout_s, transport=self._transport) as client:
                response = client.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                    files=files,
                )
        except httpx.TimeoutException as exc:
            raise APIError(
                status_code=504,
                code="API_TIMEOUT",
                message="The analysis server took too long to respond.",
            ) from exc
        except httpx.HTTPError as exc:
            raise APIError(
                status_code=503,
                code="API_UNAVAILABLE",
                message="Could not connect to the analysis server. Check that it is running.",
            ) from exc

        if response.status_code >= 400:
            raise self._parse_error(response)
        return response

    @staticmethod
    def _parse_error(response: httpx.Response) -> APIError:
        try:
            payload = response.json()
            err = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(err, dict):
                return APIError(
                    status_code=response.status_code,
                    code=str(err.get("code") or f"HTTP_{response.status_code}"),
                    message=str(err.get("message") or "Request failed."),
                    request_id=err.get("request_id"),
                )
        except Exception:
            pass
        return APIError(
            status_code=response.status_code,
            code=f"HTTP_{response.status_code}",
            message="The request failed with an unexpected server error.",
        )

    def health(self) -> dict[str, Any]:
        """Check backend liveness."""
        data: dict[str, Any] = self._request("GET", "/health", include_auth=False).json()
        return data

    def upload_dataset(self, filename: str, content: bytes) -> DatasetUploadResponse:
        """Upload a CSV or XLSX dataset."""
        resp = self._request(
            "POST",
            "/datasets",
            files={"file": (filename, content, "application/octet-stream")},
        )
        return DatasetUploadResponse.model_validate(resp.json())

    def select_sheet(self, dataset_id: str, sheet: str) -> DatasetDetailResponse:
        """Select a sheet for a multi-sheet workbook."""
        resp = self._request("POST", f"/datasets/{dataset_id}/sheet", json_body={"sheet": sheet})
        return DatasetDetailResponse.model_validate(resp.json())

    def get_dataset(self, dataset_id: str) -> DatasetDetailResponse:
        """Fetch dataset schema, profile, preview, and cleaning log."""
        resp = self._request("GET", f"/datasets/{dataset_id}")
        return DatasetDetailResponse.model_validate(resp.json())

    def list_answers(self, dataset_id: str) -> AnswerHistoryResponse:
        """Fetch persisted answers for a dataset, oldest first."""
        resp = self._request("GET", f"/datasets/{dataset_id}/answers")
        return AnswerHistoryResponse.model_validate(resp.json())

    def delete_dataset(self, dataset_id: str) -> DeleteDatasetResponse:
        """Delete a dataset and its stored files and records."""
        resp = self._request("DELETE", f"/datasets/{dataset_id}")
        return DeleteDatasetResponse.model_validate(resp.json())

    def ask(
        self,
        dataset_id: str,
        question: str,
        conversation_id: str | None = None,
    ) -> AnswerResponse:
        """Submit a natural-language question."""
        payload: dict[str, Any] = {"question": question}
        if conversation_id:
            payload["conversation_id"] = conversation_id
        resp = self._request("POST", f"/datasets/{dataset_id}/ask", json_body=payload)
        return AnswerResponse.model_validate(resp.json())

    def detect_anomalies(
        self,
        dataset_id: str,
        *,
        columns: list[str] | None,
        method: str,
    ) -> AnomaliesResponse:
        """Run deterministic anomaly detection."""
        payload: dict[str, Any] = {"method": method}
        if columns:
            payload["columns"] = columns
        resp = self._request("POST", f"/datasets/{dataset_id}/anomalies", json_body=payload)
        return AnomaliesResponse.model_validate(resp.json())

    def detect_trends(
        self,
        dataset_id: str,
        *,
        date_column: str,
        value_column: str,
        aggregation: str,
    ) -> TrendsResponse:
        """Run deterministic trend analysis."""
        resp = self._request(
            "POST",
            f"/datasets/{dataset_id}/trends",
            json_body={
                "date_column": date_column,
                "value_column": value_column,
                "aggregation": aggregation,
            },
        )
        return TrendsResponse.model_validate(resp.json())

    def create_report(
        self,
        dataset_id: str,
        answer_ids: list[str],
        title: str,
    ) -> CreateReportResponse:
        """Generate a PDF report from selected answers."""
        resp = self._request(
            "POST",
            "/reports",
            json_body={
                "dataset_id": dataset_id,
                "answer_ids": answer_ids,
                "title": title,
            },
        )
        return CreateReportResponse.model_validate(resp.json())

    def download_report(self, report_id: str) -> bytes:
        """Download generated PDF bytes."""
        return self._request("GET", f"/reports/{report_id}").content
