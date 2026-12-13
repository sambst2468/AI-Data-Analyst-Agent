import re
from typing import Any

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}")

_PII_EXACT_HEADERS = frozenset(
    {
        "address",
        "birth_date",
        "customer_id",
        "dob",
        "e_mail",
        "email",
        "email_address",
        "employee_id",
        "first_name",
        "full_name",
        "home_address",
        "id",
        "ip_address",
        "last_name",
        "mobile",
        "name",
        "passport",
        "phone",
        "phone_number",
        "ssn",
        "street",
        "street_address",
        "tel",
        "telephone",
        "user_id",
    }
)

_PII_TOKEN_HINTS = frozenset(
    {
        "address",
        "dob",
        "email",
        "mail",
        "mobile",
        "name",
        "passport",
        "phone",
        "ssn",
        "street",
        "tel",
    }
)


def is_pii_header(column_name: str) -> bool:
    """Return True when a normalized column name indicates likely PII."""
    normalized = column_name.strip().lower()
    if normalized in _PII_EXACT_HEADERS or normalized.endswith("_id"):
        return True
    tokens = set(normalized.split("_"))
    return bool(tokens & _PII_TOKEN_HINTS)


def contains_pii_value(value: Any) -> bool:
    """Return True when a value matches an email or phone pattern."""
    if value is None:
        return False
    text = str(value)
    return bool(_EMAIL_RE.search(text) or _PHONE_RE.search(text))


def redact_text(text: str) -> str:
    """Scrub inline email addresses and phone numbers from arbitrary text."""
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    scrubbed = _PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
    return scrubbed


def detect_pii_columns(
    column_names: list[str],
    sample_rows: list[dict[str, Any]],
) -> set[str]:
    """Identify columns likely containing PII by header name or sampled values."""
    pii_cols = {col for col in column_names if is_pii_header(col)}
    for col in column_names:
        if col in pii_cols:
            continue
        for row in sample_rows:
            if contains_pii_value(row.get(col)):
                pii_cols.add(col)
                break
    return pii_cols


def redact_cell_value(value: Any, *, is_pii_column: bool) -> str | None:
    """Mask PII values and neutralize tag-escape attempts for LLM context."""
    if value is None:
        return None
    if is_pii_column:
        return "[REDACTED_PII]"
    text = redact_text(str(value))
    text = text.replace("<dataset>", "[dataset_tag]").replace("</dataset>", "[/dataset_tag]")
    return text
