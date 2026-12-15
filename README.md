# AI Data Analyst Agent

An AI-powered CSV and Excel data analysis application that pairs LLM planning with sandboxed SQL (DuckDB) and Pandas execution, deterministic statistical anomaly and trend engines, grounded business insights, and Unicode-safe PDF reporting.

## Run locally (Windows PowerShell)

### 1. Create the virtual environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

If Google Chrome is not already installed on your machine and you want PNG chart images embedded inside PDF reports, install headless Chrome for Plotly/Kaleido (see [docs/SETUP.md](docs/SETUP.md)):

```powershell
.\.venv\Scripts\plotly_get_chrome.exe -y
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and fill in your API key and model settings:

```powershell
Copy-Item .env.example .env
```

Recommended `.env` values:

```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
LLM_API_KEY=your_llm_api_key_here
API_KEY=change-me-local-api-key
BACKEND_URL=http://127.0.0.1:8000
CORS_ORIGINS=["http://localhost:8501","http://127.0.0.1:8501"]
DATA_DIR=./data
ENABLE_PANDAS_ENGINE=false
RETENTION_HOURS=24
```

### 3. Start the API and UI in two terminals

Terminal 1 (FastAPI backend):

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Streamlit UI):

```powershell
.\.venv\Scripts\streamlit.exe run ui/streamlit_app.py --server.port 8501
```

Open `http://localhost:8501` in your browser. Ensure `API_KEY` and `BACKEND_URL` in `.env` (or exported in the shell starting Streamlit) match Terminal 1 so the UI sends `X-API-Key` alongside `X-Session-ID`.

## Security & Architecture Notes

- All numeric answers, aggregations, anomalies, and trends are computed by DuckDB, Pandas, SciPy, and scikit-learn — never generated directly by the LLM.
- LLM-generated SQL is validated via `sqlglot` AST allowlists against a read-only DuckDB connection with external access disabled.
- Schema metadata, statistics, and redacted samples are sent to the configured LLM provider; do not upload sensitive personal data on free API tiers.
