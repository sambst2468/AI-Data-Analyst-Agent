from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.storage.files import delete_dataset_files
from app.storage.repository import DatasetRepository


def cleanup_expired_datasets(
    repository: DatasetRepository,
    data_dir: Path,
    *,
    retention_hours: int,
    now_fn: Callable[[], datetime] | None = None,
) -> int:
    """Remove expired datasets, answers, reports, and associated files past retention_hours."""
    current_time = now_fn() if now_fn is not None else datetime.now(UTC)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=UTC)
    else:
        current_time = current_time.astimezone(UTC)

    cutoff = current_time - timedelta(hours=retention_hours)
    expired = repository.list_expired_datasets(cutoff)
    removed_count = 0

    for dataset_id, session_id, _file_ext in expired:
        file_ext, report_paths = repository.delete_dataset(dataset_id, session_id)
        delete_dataset_files(data_dir, dataset_id, file_ext, report_paths=report_paths)
        removed_count += 1

    orphan_report_paths = repository.purge_expired_reports(cutoff)
    reports_dir = (data_dir / "reports").resolve()
    for path_str in orphan_report_paths:
        target = Path(path_str).resolve()
        if target.is_relative_to(reports_dir) and target.exists():
            target.unlink()

    return removed_count
