# Local Setup (Windows)

## Prerequisites

- Python 3.12+
- A local Chromium/Chrome browser for Plotly static chart export (`kaleido`) used inside PDF reports.

## Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

## Chrome Setup for PDF Chart Rendering

Plotly 6+ / Kaleido 1+ uses headless Chrome to render PNG chart images for PDF reports.

- If Google Chrome is already installed (for example `C:\Program Files\Google\Chrome\Application\chrome.exe`), Kaleido detects it automatically.
- Otherwise, download a local headless Chrome binary via Plotly's bundled helper:

```powershell
.\.venv\Scripts\plotly_get_chrome.exe -y
```

If Chrome is unavailable at runtime, PDF generation degrades gracefully: the report still builds with all text, tables (first 20 rows), SQL/code, assumptions, and insights, plus a plain note stating that the chart image is unavailable.

## Bundled Unicode Fonts

The DejaVu Sans TrueType fonts (`DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, `LICENSE`) are bundled under `app/reports/fonts/` so currency symbols such as `₹` and non-Latin text render reliably on both Windows and Linux without system font dependencies.
