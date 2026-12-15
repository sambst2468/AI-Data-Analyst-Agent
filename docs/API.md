# HTTP API Reference

Base URL: `/api/v1`

## Authentication, Sessions, and Errors

- `GET /api/v1/health` requires no headers.
- All other endpoints require:
  - `X-Session-ID`: Non-empty session identifier (`1..128` characters). Datasets and reports are isolated per session; accessing another session's resource returns `404`.
  - `X-API-Key`: Required whenever `API_KEY` is configured (`401 INVALID_API_KEY` otherwise).
- All errors use a uniform JSON envelope with no stack traces:

```json
{
  "error": {
    "code": "DATASET_NOT_FOUND",
    "message": "Dataset 'abc' was not found.",
    "request_id": "8f29e0..."
  }
}
```

## Endpoints

### `GET /api/v1/health`
Liveness check.

**Response (`200 OK`)**
```json
{
  "status": "ok"
}
```

---

### `POST /api/v1/datasets`
Upload a `.csv` or `.xlsx` file via multipart form-data (`file`).

**Response (`200 OK`, CSV or single-sheet XLSX)**
```json
{
  "dataset_id": "2c8d1f...",
  "original_name": "hr.csv",
  "state": "ready",
  "sheet": null,
  "sheets": [],
  "preview": [{"employee_id": "E001", "department": "Sales", "attrition": "Yes", "salary": 50000}],
  "sheet_previews": {},
  "rows": 200,
  "cols": 4,
  "profile": {
    "rows": 200,
    "cols": 4,
    "duplicate_rows": 0,
    "columns": []
  },
  "cleaning_log": [],
  "warnings": []
}
```

Multi-sheet `.xlsx` files return `"state": "awaiting_sheet"` with `sheets` and `sheet_previews` until `POST /datasets/{id}/sheet` is called.

---

### `POST /api/v1/datasets/{dataset_id}/sheet`
Select or switch the active worksheet on an `.xlsx` dataset. Switching sheets rebuilds the DuckDB table and deletes previous answers and reports for that dataset.

**Request**
```json
{
  "sheet": "Orders"
}
```

**Response (`200 OK`)**: `DatasetDetailResponse` with `state: "ready"`, updated `profile`, `cleaning_log`, `preview`, and `warnings`.

---

### `GET /api/v1/datasets/{dataset_id}`
Fetch dataset schema, column statistics, preview rows, and cleaning log.

**Response (`200 OK`)**
```json
{
  "dataset_id": "2c8d1f...",
  "original_name": "hr.csv",
  "state": "ready",
  "sheet": null,
  "sheets": [],
  "column_map": {"employee_id": "employee_id", "department": "department"},
  "rows": 200,
  "cols": 4,
  "profile": {"rows": 200, "cols": 4, "duplicate_rows": 0, "columns": []},
  "cleaning_log": [],
  "warnings": [],
  "preview": [],
  "created_at": "2026-12-15T10:00:00+00:00"
}
```

---

### `GET /api/v1/datasets/{dataset_id}/answers`
Return persisted Q&A history for the dataset ordered oldest first.

**Response (`200 OK`)**
```json
{
  "dataset_id": "2c8d1f...",
  "answers": []
}
```

---

### `DELETE /api/v1/datasets/{dataset_id}`
Delete the raw uploaded file, DuckDB file, generated PDF files, and SQLite rows for the dataset. A subsequent call returns `404`.

**Response (`200 OK`)**
```json
{
  "dataset_id": "2c8d1f...",
  "deleted": true
}
```

---

### `POST /api/v1/datasets/{dataset_id}/ask`
Ask a natural-language question against a ready dataset (`20` requests/minute per session).

**Request**
```json
{
  "question": "Which department has the highest attrition rate?",
  "conversation_id": null
}
```

**Response (`200 OK`)**
```json
{
  "answer_id": "9a14c2...",
  "conversation_id": "4e0d8b...",
  "status": "ok",
  "text": "Sales has the highest attrition rate at 30.0% (12 of 40).",
  "engine": "sql",
  "code": "SELECT department, COUNT(*) AS headcount, SUM(CASE WHEN attrition = 'Yes' THEN 1 ELSE 0 END) AS leavers, ROUND(AVG(CASE WHEN attrition = 'Yes' THEN 1.0 ELSE 0.0 END), 4) AS attrition_rate FROM data GROUP BY department ORDER BY attrition_rate DESC",
  "columns": ["department", "headcount", "leavers", "attrition_rate"],
  "rows": [["Sales", 40, 12, 0.3], ["HR", 10, 2, 0.2], ["Engineering", 100, 15, 0.15], ["Support", 50, 5, 0.1]],
  "truncated": false,
  "chart": {"data": [], "layout": {}},
  "assumptions": ["Attrition rate = leavers / headcount"],
  "insights": [{"type": "observation", "text": "The Sales attrition rate is 30.0%.", "fact_ids": ["f1"], "source": "model"}],
  "warnings": []
}
```

- `status` is one of `ok`, `clarify`, `unanswerable`, or `failed`.
- Upstream LLM failures return `502`, LLM timeouts or query timeouts return `504`, and rate-limit breaches return `429`.

---

### `POST /api/v1/datasets/{dataset_id}/anomalies`
Deterministic anomaly detection with no LLM call.

**Request**
```json
{
  "columns": ["salary"],
  "method": "iqr"
}
```

`method` supports `iqr`, `modified_zscore`, or `isolation_forest`.

**Response (`200 OK`)**
```json
{
  "method": "iqr",
  "results": [
    {
      "column": "salary",
      "thresholds": {"q1": 54000.0, "q3": 64750.0, "iqr": 10750.0, "lower": 39375.0, "upper": 80375.0},
      "count": 3,
      "flagged": [
        {"row_number": 7, "value": 500000.0, "reason": "Outside IQR bounds [39,375, 80,375]", "row": {"employee_id": "E007", "department": "Sales", "attrition": "Yes", "salary": 500000}}
      ]
    }
  ],
  "skipped": [],
  "chart": {"data": [], "layout": {}},
  "warnings": []
}
```

---

### `POST /api/v1/datasets/{dataset_id}/trends`
Deterministic trend and residual time-anomaly detection with no LLM call.

**Request**
```json
{
  "date_column": "date",
  "value_column": "revenue",
  "aggregation": "month"
}
```

`aggregation` supports `auto`, `day`, `week`, or `month`.

**Response (`200 OK`)**
```json
{
  "status": "ok",
  "direction": "increasing",
  "slope": 50.0,
  "p_value": 1.5e-18,
  "aggregation": "month",
  "points": [{"period": "2024-01", "value": 1000.0}],
  "partial_periods": [],
  "anomalies": [{"period": "2025-06", "value": 5000.0, "expected": 1850.0, "score": 63.0, "reason": "Residual outlier"}],
  "chart": {"data": [], "layout": {}},
  "text": "Revenue is increasing by about 50 per month over 24 months (statistically significant, p < 0.001).",
  "warnings": []
}
```

---

### `POST /api/v1/reports` & `GET /api/v1/reports/{report_id}`
Generate and download a formatted PDF report containing dataset summary, cleaning notes, selected answers, charts, formatted result tables (up to 20 rows), SQL/code, assumptions, insights, and limitations.

**`POST /api/v1/reports` Request**
```json
{
  "dataset_id": "2c8d1f...",
  "answer_ids": ["9a14c2..."],
  "title": "Executive Summary Report"
}
```

**Response (`200 OK`)**
```json
{
  "report_id": "7b19e4...",
  "dataset_id": "2c8d1f...",
  "download_url": "/api/v1/reports/7b19e4...",
  "created_at": "2026-12-15T10:05:00+00:00"
}
```

`GET /api/v1/reports/{report_id}` returns `application/pdf` binary bytes.
