import re
from pathlib import Path

from app.errors import BadRequestError

_SAFE_DATASET_ID_RE = re.compile(r"^[a-f0-9]{32}$")


def ensure_within_dir(base_dir: Path, target_path: Path) -> Path:
    """Resolve target_path and verify it stays strictly within base_dir."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise BadRequestError("Invalid storage path.", code="INVALID_PATH")
    return resolved_target


def sanitize_original_name(filename: str | None) -> str:
    """Extract only the basename of an uploaded filename for display metadata."""
    if not filename:
        return "uploaded_file"
    normalized = filename.replace("\\", "/")
    basename = normalized.rsplit("/", maxsplit=1)[-1].strip()
    return basename or "uploaded_file"


def validate_dataset_id(dataset_id: str) -> str:
    """Validate that dataset_id is a safe server-generated hex UUID."""
    if not _SAFE_DATASET_ID_RE.fullmatch(dataset_id):
        raise BadRequestError("Invalid dataset identifier.", code="INVALID_DATASET_ID")
    return dataset_id


def ensure_data_dirs(data_dir: Path) -> None:
    """Create required storage subdirectories under data_dir."""
    for subdir in ("uploads", "duckdb", "reports"):
        (data_dir / subdir).mkdir(parents=True, exist_ok=True)


def get_raw_upload_path(data_dir: Path, dataset_id: str, file_ext: str) -> Path:
    """Build a contained server-side path for a raw uploaded file."""
    safe_id = validate_dataset_id(dataset_id)
    ensure_data_dirs(data_dir)
    uploads_dir = data_dir / "uploads"
    return ensure_within_dir(uploads_dir, uploads_dir / f"{safe_id}{file_ext}")


def get_duckdb_path(data_dir: Path, dataset_id: str) -> Path:
    """Build a contained server-side path for a dataset's DuckDB file."""
    safe_id = validate_dataset_id(dataset_id)
    ensure_data_dirs(data_dir)
    duckdb_dir = data_dir / "duckdb"
    return ensure_within_dir(duckdb_dir, duckdb_dir / f"{safe_id}.duckdb")


def get_report_path(data_dir: Path, report_id: str) -> Path:
    """Build a contained server-side path for a generated PDF report."""
    safe_id = validate_dataset_id(report_id)
    ensure_data_dirs(data_dir)
    reports_dir = data_dir / "reports"
    return ensure_within_dir(reports_dir, reports_dir / f"{safe_id}.pdf")


def get_metadata_db_path(data_dir: Path) -> Path:
    """Build the SQLite metadata database path inside data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    return ensure_within_dir(data_dir, data_dir / "metadata.db")


def save_raw_bytes(data_dir: Path, dataset_id: str, file_ext: str, content: bytes) -> Path:
    """Persist raw uploaded bytes untouched using a server-side path."""
    target = get_raw_upload_path(data_dir, dataset_id, file_ext)
    target.write_bytes(content)
    return target


def remove_duckdb_files(data_dir: Path, dataset_id: str) -> None:
    """Delete a dataset's DuckDB file and any WAL sidecar if present."""
    duckdb_path = get_duckdb_path(data_dir, dataset_id)
    for candidate in (duckdb_path, duckdb_path.with_suffix(".duckdb.wal")):
        if candidate.exists():
            candidate.unlink()


def delete_dataset_files(
    data_dir: Path,
    dataset_id: str,
    file_ext: str,
    report_paths: list[str] | None = None,
) -> None:
    """Delete raw upload, DuckDB files, and associated report files for a dataset."""
    raw_path = get_raw_upload_path(data_dir, dataset_id, file_ext)
    if raw_path.exists():
        raw_path.unlink()
    remove_duckdb_files(data_dir, dataset_id)
    reports_dir = (data_dir / "reports").resolve()
    for report_path_str in report_paths or []:
        report_path = Path(report_path_str).resolve()
        if report_path.is_relative_to(reports_dir) and report_path.exists():
            report_path.unlink()
