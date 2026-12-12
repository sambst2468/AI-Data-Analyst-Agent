import csv
import zipfile
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

from charset_normalizer import from_bytes
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from app.errors import BadRequestError, PayloadTooLargeError, UnsupportedMediaTypeError
from app.schemas.dataset import SheetPreview

_ALLOWED_EXTENSIONS = frozenset({".csv", ".xlsx"})
_DELIMITERS = (",", ";", "\t", "|")
_MAX_XLSX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"
_BINARY_PREFIXES = (
    _ZIP_MAGIC,
    _OLE2_MAGIC,
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"GIF87a",
    b"GIF89a",
)


@dataclass(frozen=True)
class RawTable:
    """Raw extracted tabular headers and rows prior to cleaning."""

    headers: list[str]
    rows: list[list[Any]]


def validate_upload_file(filename: str | None, content: bytes, max_upload_mb: int) -> str:
    """Validate upload extension, byte limits, emptiness, and content signature."""
    ext = Path(filename or "").suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise UnsupportedMediaTypeError(
            "Only .csv and .xlsx files are supported.",
            code="UNSUPPORTED_FILE_TYPE",
        )

    max_bytes = max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise PayloadTooLargeError(
            f"File exceeds maximum upload size of {max_upload_mb} MB.",
            code="FILE_TOO_LARGE",
        )

    if len(content) == 0:
        raise BadRequestError("Uploaded file is empty.", code="EMPTY_FILE")

    if ext == ".csv":
        _validate_csv_signature(content)
    else:
        _validate_xlsx_signature(content)

    return ext


def _validate_csv_signature(content: bytes) -> None:
    sample = content[:8192]
    if b"\x00" in sample or any(content.startswith(prefix) for prefix in _BINARY_PREFIXES):
        raise UnsupportedMediaTypeError(
            "File content does not match CSV text format.",
            code="INVALID_FILE_SIGNATURE",
        )


def _validate_xlsx_signature(content: bytes) -> None:
    if content.startswith(_OLE2_MAGIC):
        raise BadRequestError(
            "Encrypted or legacy binary workbooks are not supported.",
            code="ENCRYPTED_WORKBOOK",
        )
    if not content.startswith(_ZIP_MAGIC):
        raise UnsupportedMediaTypeError(
            "File content does not match XLSX format.",
            code="INVALID_FILE_SIGNATURE",
        )
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
                raise UnsupportedMediaTypeError(
                    "File is not a valid XLSX workbook.",
                    code="INVALID_FILE_SIGNATURE",
                )
            uncompressed_size = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as exc:
        raise UnsupportedMediaTypeError(
            "File is not a valid XLSX workbook.",
            code="INVALID_FILE_SIGNATURE",
        ) from exc

    if uncompressed_size > _MAX_XLSX_UNCOMPRESSED_BYTES:
        raise BadRequestError(
            "XLSX uncompressed content exceeds 100 MB limit.",
            code="XLSX_SIZE_LIMIT",
        )


def decode_csv_bytes(content: bytes) -> str:
    """Decode CSV bytes supporting UTF-8, UTF-8 BOM, and cp1252."""
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass

    match = from_bytes(content).best()
    if match is not None and match.encoding.lower() in {
        "cp1252",
        "windows-1252",
        "latin_1",
        "iso8859_1",
        "ascii",
    }:
        return content.decode("cp1252")

    try:
        return content.decode("cp1252")
    except UnicodeDecodeError as exc:
        raise BadRequestError(
            "Could not decode CSV file with UTF-8 or cp1252.",
            code="INVALID_ENCODING",
        ) from exc


def detect_csv_delimiter(text: str) -> str:
    """Detect delimiter among comma, semicolon, tab, and pipe."""
    lines = [line for line in text.splitlines() if line.strip()][:10]
    sample = "\n".join(lines)
    if sample:
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="".join(_DELIMITERS))
            if dialect.delimiter in _DELIMITERS:
                return dialect.delimiter
        except csv.Error:
            pass

    best_delimiter = ","
    best_score = -1
    for delimiter in _DELIMITERS:
        counts = [line.count(delimiter) for line in lines]
        if counts and min(counts) > 0 and sum(counts) > best_score:
            best_score = sum(counts)
            best_delimiter = delimiter
    return best_delimiter


def load_csv_table(content: bytes, max_rows: int, max_columns: int) -> RawTable:
    """Parse CSV bytes into raw headers and rows, enforcing row and column limits."""
    text = decode_csv_bytes(content)
    if not text.strip():
        raise BadRequestError("Uploaded file is empty.", code="EMPTY_FILE")

    delimiter = detect_csv_delimiter(text)
    parsed_rows = list(csv.reader(StringIO(text), delimiter=delimiter))
    if not parsed_rows:
        raise BadRequestError("Uploaded file is empty.", code="EMPTY_FILE")

    raw_headers = [str(cell) for cell in parsed_rows[0]]
    data_rows: list[list[Any]] = [list(row) for row in parsed_rows[1:]]
    if not data_rows:
        raise BadRequestError(
            "File contains headers only and no data rows.",
            code="NO_DATA_ROWS",
        )

    return _normalize_raw_table(raw_headers, data_rows, max_rows=max_rows, max_columns=max_columns)


def inspect_xlsx_sheets(content: bytes, preview_rows: int = 5) -> dict[str, SheetPreview]:
    """List sheets and extract raw uncleaned previews from an XLSX workbook."""
    try:
        workbook = load_workbook(BytesIO(content), read_only=True, data_only=True)
    except (InvalidFileException, zipfile.BadZipFile, OSError) as exc:
        raise BadRequestError(
            "Unable to open XLSX workbook.",
            code="INVALID_XLSX",
        ) from exc

    try:
        if not workbook.sheetnames:
            raise BadRequestError("Workbook contains no sheets.", code="EMPTY_FILE")
        previews: dict[str, SheetPreview] = {}
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            iterator = sheet.iter_rows(values_only=True)
            header_row = next(iterator, None)
            if header_row is None:
                previews[sheet_name] = SheetPreview(sheet=sheet_name, columns=[], rows=[])
                continue
            columns = [
                str(cell).strip() if cell is not None else f"col_{idx + 1}"
                for idx, cell in enumerate(header_row)
            ]
            sample_rows: list[list[Any]] = []
            for idx, row in enumerate(iterator):
                if idx >= preview_rows:
                    break
                sample_rows.append(list(row[: len(columns)]))
            previews[sheet_name] = SheetPreview(
                sheet=sheet_name,
                columns=columns,
                rows=sample_rows,
            )
        return previews
    finally:
        workbook.close()


def load_xlsx_sheet(
    content: bytes,
    sheet_name: str,
    max_rows: int,
    max_columns: int,
) -> RawTable:
    """Load stored values from a single XLSX sheet without evaluating formulas."""
    try:
        workbook = load_workbook(BytesIO(content), read_only=True, data_only=True)
    except (InvalidFileException, zipfile.BadZipFile, OSError) as exc:
        raise BadRequestError(
            "Unable to open XLSX workbook.",
            code="INVALID_XLSX",
        ) from exc

    try:
        if sheet_name not in workbook.sheetnames:
            raise BadRequestError(
                f"Sheet '{sheet_name}' does not exist in workbook.",
                code="SHEET_NOT_FOUND",
            )
        sheet = workbook[sheet_name]
        all_rows = [list(row) for row in sheet.iter_rows(values_only=True)]
    finally:
        workbook.close()

    if not all_rows:
        raise BadRequestError("Selected sheet is empty.", code="EMPTY_FILE")

    raw_headers = ["" if cell is None else str(cell) for cell in all_rows[0]]
    data_rows = all_rows[1:]
    if not data_rows:
        raise BadRequestError(
            "Selected sheet contains headers only and no data rows.",
            code="NO_DATA_ROWS",
        )

    return _normalize_raw_table(raw_headers, data_rows, max_rows=max_rows, max_columns=max_columns)


def _normalize_raw_table(
    raw_headers: list[str],
    data_rows: list[list[Any]],
    max_rows: int,
    max_columns: int,
) -> RawTable:
    max_width = max([len(raw_headers), *(len(row) for row in data_rows)])
    if max_width > max_columns:
        raise BadRequestError(
            f"Column count ({max_width}) exceeds limit of {max_columns}.",
            code="TOO_MANY_COLUMNS",
        )
    if len(data_rows) > max_rows:
        raise BadRequestError(
            f"Row count ({len(data_rows)}) exceeds limit of {max_rows}.",
            code="TOO_MANY_ROWS",
        )

    padded_headers = raw_headers + [""] * (max_width - len(raw_headers))
    padded_rows = [row + [None] * (max_width - len(row)) for row in data_rows]
    return RawTable(headers=padded_headers, rows=padded_rows)
