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
) -> httpx.Response:
    """Poll an HTTP health endpoint until it responds with HTTP 200 or timeout expires."""
    deadline = time.monotonic() + timeout_s
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            resp = client.get(url, timeout=5.0)
            if resp.status_code == 200:
                return resp
            last_error = f"HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for {url}: {last_error}")


def verify_e2e_pdf(pdf_bytes: bytes, *, question: str) -> tuple[int, int]:
    """Validate PDF signature, expected answer text, and at least one real chart image."""
    if not pdf_bytes.startswith(b"%PDF-"):
        raise RuntimeError("Downloaded file is not a valid PDF document.")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    if question not in extracted or "30.0%" not in extracted or "Sales" not in extracted:
        raise RuntimeError("PDF text verification failed: expected question, Sales, and 30.0%.")
    if "Chart unavailable" in extracted:
        fallback_line = next(
            (line.strip() for line in extracted.splitlines() if "Chart unavailable" in line),
            "Chart unavailable",
        )
        message = (
            f"PDF contains fallback text instead of an embedded chart image: {fallback_line!r}"
        )
        print(f"E01 ERROR: {message}", file=sys.stderr)
        raise RuntimeError(message)
    images = [img for page in reader.pages for img in page.images]
    if not images or not any(len(img.data) > 1000 for img in images):
        message = f"Expected at least 1 embedded chart image (>1KB) in PDF, found {len(images)}."
        print(f"E01 ERROR: {message}", file=sys.stderr)
        raise RuntimeError(message)
    return len(reader.pages), len(images)


def run_e2e_smoke(
    *,
    base_url: str,
    api_key: str,
    ui_url: str | None = None,
    timeout_s: float = 60.0,
) -> None:
    """Execute end-to-end E01 verification against a running API and UI stack."""
    api_base = base_url.rstrip("/")
    session_id = f"e2e-{uuid4().hex[:12]}"
    headers: dict[str, str] = {"X-Session-ID": session_id}
    if api_key:
        headers["X-API-Key"] = api_key

    hr_path = FIXTURES_DIR / "hr.csv"
    if not hr_path.exists():
        raise FileNotFoundError(f"Fixture not found: {hr_path}")

    with httpx.Client(timeout=60.0) as client:
        api_health = wait_for_http_ok(client, f"{api_base}/api/v1/health", timeout_s=timeout_s)
        if api_health.json().get("status") != "ok":
            raise RuntimeError(f"Unexpected API health payload: {api_health.text}")
        print("[1/5] API health ok")

        if ui_url:
            ui_base = ui_url.rstrip("/")
            ui_health = wait_for_http_ok(client, f"{ui_base}/_stcore/health", timeout_s=timeout_s)
            if "ok" not in ui_health.text.lower():
                raise RuntimeError(f"Unexpected UI health response: {ui_health.text!r}")
            ui_page = client.get(f"{ui_base}/", timeout=10.0)
            if ui_page.status_code != 200:
                raise RuntimeError(f"UI index returned HTTP {ui_page.status_code}")
            print("[1/5] UI health and index ok")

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
        print(f"[2/5] Uploaded hr.csv -> dataset_id={dataset_id}")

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
            if ask_body.get("chart") is None:
                raise RuntimeError("Expected a Plotly chart in /ask response for E01.")
            answer_id = str(ask_body["answer_id"])
            print(f"[3/5] Asked question -> answer_id={answer_id}")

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
            page_count, image_count = verify_e2e_pdf(pdf_resp.content, question=question)
            print(f"[4/5] Verified PDF ({page_count} pages, {image_count} embedded image(s))")
        finally:
            del_resp = client.delete(f"{api_base}/api/v1/datasets/{dataset_id}", headers=headers)
            if del_resp.status_code != 200:
                raise RuntimeError(
                    f"Dataset cleanup DELETE failed ({del_resp.status_code}): {del_resp.text}"
                )
            print("[5/5] Deleted dataset cleanly")

        print(
            f"E01 PASSED: dataset={dataset_id} answer={answer_id} "
            f"pages={page_count} images={image_count}"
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
