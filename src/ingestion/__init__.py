"""Dataset ingestion, validation, and automatic schema/quality profiling."""

from src.ingestion.loader import (
    DatasetLoadError,
    load_dataset_from_path,
    load_uploaded_file,
)
from src.ingestion.profiler import detect_target_column, profile_dataframe

__all__ = [
    "DatasetLoadError",
    "detect_target_column",
    "load_dataset_from_path",
    "load_uploaded_file",
    "profile_dataframe",
]
