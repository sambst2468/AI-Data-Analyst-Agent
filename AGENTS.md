# AGENTS.md

You are building the AI Data Analyst Agent. `PROJECT_SPEC.md` in this folder is the single source of truth. Read all of it before writing any code.

## Working rules

1. Build in the phase order in section 15 of the spec. Do not start a phase until the previous phase's gate passes.
2. At the end of each phase, run the tests and linters, report the real output, and wait for approval.
3. Write the tests listed in section 14 together with the code they cover.
4. Never delete, skip, or weaken a test to make it pass. If a test or the spec seems wrong, stop and explain why.
5. Never hardcode fixture answers, column names, or department names in application code.
6. Never call a real LLM from unit or integration tests. Use `FakeLLM`.
7. Never run LLM-generated code outside the validators and executors in section 7.
8. Never commit secrets. Keep `.env` in `.gitignore` and keep `.env.example` current.
9. Check the current official documentation before using any LLM SDK call or model name. Do not rely on memory.
10. If a requirement is ambiguous, choose the simplest safe option and record it in `docs/DECISIONS.md`.
11. A phase is only complete when the latest GitHub Actions run on main is green. Treat any difference between Windows and Linux as a bug to fix, not skip.

## Code style

- Python 3.12, full type hints, Pydantic v2 models at every boundary.
- No inline comments in code. Use clear names and short docstrings only where needed.
- Functions stay small and single-purpose. Business logic never lives in route handlers or Streamlit pages.
- `ruff check`, `ruff format --check`, `mypy app`, and `pytest` must pass before a phase is reported complete.
