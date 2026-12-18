"""CSV and Excel dataset loading, validation, and read-only raw preservation."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from config import CONFIG, RAW_UPLOAD_DIR
from src.schemas import DatasetMetadata

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


class DatasetLoadError(ValueError):
    """Raised when an uploaded or local dataset cannot be parsed or validated."""


def _sanitize_filename(filename: str) -> str:
    stem = Path(filename).stem
    suffix = Path(filename).suffix.lower()
    clean_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "uploaded_dataset"
    return f"{clean_stem}{suffix}"


def _parse_bytes_to_dataframe(content: bytes, suffix: str) -> pd.DataFrame:
    if not content:
        raise DatasetLoadError("The uploaded file is empty (0 bytes).")

    buffer = BytesIO(content)
    try:
        if suffix == ".csv":
            try:
                df = pd.read_csv(buffer)
            except UnicodeDecodeError:
                buffer.seek(0)
                df = pd.read_csv(buffer, encoding="latin-1")
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(buffer)
        else:
            raise DatasetLoadError(
                f"Unsupported file format '{suffix}'. Supported formats: .csv, .xlsx, .xls."
            )
    except DatasetLoadError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError("The dataset file contains no columns or rows.") from exc
    except Exception as exc:  # noqa: BLE001
        raise DatasetLoadError(f"Failed to parse dataset file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetLoadError("The parsed dataset has 0 rows or 0 columns.")

    df.columns = [str(col).strip() for col in df.columns]
    return df


def load_dataset_from_path(
    path: Path | str,
    *,
    is_sample_dataset: bool = False,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load and validate a CSV or Excel dataset from disk without mutating it."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DatasetLoadError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DatasetLoadError(
            f"Unsupported file type '{suffix}'. Supported formats: CSV, XLSX, XLS."
        )

    size_bytes = file_path.stat().st_size
    max_bytes = CONFIG.max_file_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise DatasetLoadError(
            f"File exceeds maximum allowed size of {CONFIG.max_file_size_mb} MB."
        )

    content = file_path.read_bytes()
    df = _parse_bytes_to_dataframe(content, suffix)

    meta = DatasetMetadata(
        filename=file_path.name,
        file_type=suffix.lstrip(".").upper(),
        file_size_bytes=size_bytes,
        file_size_kb=round(size_bytes / 1024, 2),
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        source_path=str(file_path),
        loaded_at=datetime.now(timezone.utc).isoformat(),
        is_sample_dataset=is_sample_dataset,
    )
    return df, meta


def load_uploaded_file(
    uploaded_file: Any,
    save_dir: Path = RAW_UPLOAD_DIR,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Validate an uploaded file, persist a read-only raw copy, and return DataFrame + metadata."""
    if uploaded_file is None:
        raise DatasetLoadError("No file was provided.")

    filename = getattr(uploaded_file, "name", "uploaded.csv")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DatasetLoadError(
            f"Unsupported file format '{suffix}'. Please upload a .csv, .xlsx, or .xls file."
        )

    content = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if isinstance(content, str):
        content = content.encode("utf-8")

    max_bytes = CONFIG.max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise DatasetLoadError(
            f"Uploaded file exceeds maximum allowed size of {CONFIG.max_file_size_mb} MB."
        )

    df = _parse_bytes_to_dataframe(content, suffix)

    save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_name = _sanitize_filename(filename)
    saved_raw_path = save_dir / f"{timestamp}_{safe_name}"
    saved_raw_path.write_bytes(content)

    meta = DatasetMetadata(
        filename=filename,
        file_type=suffix.lstrip(".").upper(),
        file_size_bytes=len(content),
        file_size_kb=round(len(content) / 1024, 2),
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        source_path=str(saved_raw_path),
        loaded_at=datetime.now(timezone.utc).isoformat(),
        is_sample_dataset=False,
    )
    return df, meta
