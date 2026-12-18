"""Tests for Phase 2 dataset loading, validation, and automatic profiling."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from config import RAW_DATASET_PATH
from src.ingestion.loader import DatasetLoadError, load_dataset_from_path, load_uploaded_file
from src.ingestion.profiler import profile_dataframe


class DummyUpload:
    """In-memory upload stub mimicking Streamlit UploadedFile."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_load_and_profile_raw_dataset() -> None:
    df, meta = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    assert df.shape == (1200, 30)
    assert meta.filename == "hr_attrition_raw.csv"
    assert meta.file_type == "CSV"

    profile = profile_dataframe(df)
    assert profile.detected_target_col == "Attrition"
    assert profile.target_distribution == {"No": 970, "Yes": 230}
    assert profile.duplicate_rows == 0
    assert "EmployeeID" in profile.identifier_cols
    assert profile.missing_summary == {
        "DistanceFromHome": 9,
        "EnvironmentSatisfaction": 7,
        "MonthlyIncome": 6,
    }
    assert any("111 row(s)" in note for note in profile.anomaly_notes)
    id_prof = next(c for c in profile.column_profiles if c.name == "EmployeeID")
    assert id_prof.sample_values == ["[EXCLUDED IDENTIFIER]"]


def test_load_uploaded_excel_and_preserve_raw(tmp_path: Path) -> None:
    sample_df = pd.DataFrame(
        {
            "EmployeeID": ["E1", "E2", "E3"],
            "Department": ["Sales", "R&D", "HR"],
            "Attrition": ["Yes", "No", "No"],
        }
    )
    buf = BytesIO()
    sample_df.to_excel(buf, index=False)
    df, meta = load_uploaded_file(DummyUpload("hr_test.xlsx", buf.getvalue()), save_dir=tmp_path)
    assert df.shape == (3, 3)
    assert meta.file_type == "XLSX"
    assert Path(meta.source_path).exists()

    profile = profile_dataframe(df)
    dept_prof = next(c for c in profile.column_profiles if c.name == "Department")
    assert any("synonym" in i.lower() for i in dept_prof.issues)


def test_reject_invalid_and_empty_uploads(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError, match="Unsupported file format"):
        load_uploaded_file(DummyUpload("bad.txt", b"a,b\n1,2"), save_dir=tmp_path)

    with pytest.raises(DatasetLoadError, match="empty"):
        load_uploaded_file(DummyUpload("empty.csv", b""), save_dir=tmp_path)

    with pytest.raises(DatasetLoadError, match="0 rows or 0 columns|no columns or rows"):
        load_uploaded_file(DummyUpload("headers.csv", b"A,B\n"), save_dir=tmp_path)
