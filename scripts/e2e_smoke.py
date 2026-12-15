import argparse
import io
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import httpx
from pypdf import PdfReader

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def wait_for_http_ok(
    client: httpx.Client,
    url: str,
    *,
    timeout_s: float = 60.0,
) -> None:
    """Poll an HTTP health endpoint until it responds with HTTP 200 or timeout expires."""
    deadline = time.monotonic() + timeout_s
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            resp = client.get(url, timeout=5.0)
            if resp.status_code == 200:
                return
            last_error = f"HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for {url}: {last_error}")


def run_e2e_smoke(
    *,
    base_url: str,
    api_key: str,
    ui_url: str | None = None,
    timeout_s: float = 60.0,
) -> None:
    """Execute end-to-end E01 verification against a running API stack."""
    api_base = base_url.rstrip("/")
    session_id = f"e2e-{uuid4().hex[:12]}"
    headers: dict[str, str] = {"X-Session-ID": session_id}
    if api_key:
        headers["X-API-Key"] = api_key

    hr_path = FIXTURES_DIR / "hr.csv"
    if not hr_path.exists():
        raise FileNotFoundError(f"Fixture not found: {hr_path}")

    with httpx.Client(timeout=30.0) as client:
        wait_for_http_ok(client, f"{api_base}/api/v1/health", timeout_s=timeout_s)
        if ui_url:
            wait_for_http_ok(client, f"{ui_url.rstrip('/')}/_stcore/health", timeout_s=timeout_s)

        upload_resp = client.post(
            f"{api_base}/api/v1/datasets",
            headers=headers,
            files={"file": ("hr.csv", hr_path.read_bytes(), "text/csv")},
        )
        if upload_resp.status_code != 200:
            raise RuntimeError(f"Upload failed ({upload_resp.status_code}): {upload_resp.text}")
        upload_body = upload_resp.json()
        if upload_body.get("state") != "ready" or upload_body.get("rows") != 200:
            raise RuntimeError(f"Unexpected upload payload: {upload_body}")
        dataset_id = str(upload_body["dataset_id"])

        try:
            question = "Which department has the highest attrition rate?"
            ask_resp = client.post(
                f"{api_base}/api/v1/datasets/{dataset_id}/ask",
                headers=headers,
                json={"question": question},
            )
            if ask_resp.status_code != 200:
                raise RuntimeError(f"Ask failed ({ask_resp.status_code}): {ask_resp.text}")
            ask_body = ask_resp.json()
            if ask_body.get("status") != "ok":
                raise RuntimeError(f"Expected status='ok', got: {ask_body}")
            answer_text = str(ask_body.get("text", ""))
            if "30.0%" not in answer_text or "Sales" not in answer_text:
                raise RuntimeError(f"Unexpected answer text: {answer_text!r}")

            answer_id = str(ask_body["answer_id"])
            report_resp = client.post(
                f"{api_base}/api/v1/reports",
                headers=headers,
                json={
                    "dataset_id": dataset_id,
                    "answer_ids": [answer_id],
                    "title": "E01 Smoke Verification Report",
                },
            )
            if report_resp.status_code != 200:
                raise RuntimeError(
                    f"Report generation failed ({report_resp.status_code}): {report_resp.text}"
                )
            download_url = str(report_resp.json()["download_url"])
            pdf_resp = client.get(f"{api_base}{download_url}", headers=headers)
            if pdf_resp.status_code != 200:
                raise RuntimeError(
                    f"Report download failed ({pdf_resp.status_code}): {pdf_resp.text}"
                )
            if not pdf_resp.content.startswith(b"%PDF-"):
                raise RuntimeError("Downloaded file is not a valid PDF document.")

            reader = PdfReader(io.BytesIO(pdf_resp.content))
            extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
            if question not in extracted or "30.0%" not in extracted or "Sales" not in extracted:
                raise RuntimeError(
                    "PDF text verification failed: expected question, Sales, and 30.0%."
                )

            image_count = sum(len(page.images) for page in reader.pages)
            print(
                f"E01 PASSED: dataset={dataset_id} answer={answer_id} "
                f"pages={len(reader.pages)} images={image_count}"
            )
        finally:
            del_resp = client.delete(f"{api_base}/api/v1/datasets/{dataset_id}", headers=headers)
            if del_resp.status_code != 200:
                raise RuntimeError(
                    f"Dataset cleanup DELETE failed ({del_resp.status_code}): {del_resp.text}"
                )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for end-to-end E01 verification."""
    parser = argparse.ArgumentParser(description="Verify running AI Data Analyst stack (E01).")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("BACKEND_URL", "http://127.0.0.1:8000"),
        help="Backend API base URL.",
    )
    parser.add_argument(
        "--ui-url",
        default=None,
        help="Optional Streamlit UI base URL to check /_stcore/health.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("API_KEY", ""),
        help="X-API-Key header value if enabled.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for service readiness.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        run_e2e_smoke(
            base_url=args.base_url,
            api_key=args.api_key,
            ui_url=args.ui_url,
            timeout_s=args.timeout,
        )
    except Exception as exc:
        print(f"E01 FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
