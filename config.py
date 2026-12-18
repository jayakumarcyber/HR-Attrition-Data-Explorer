"""Central configuration and security settings for HR Attrition Data Explorer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

RAW_DIR = BASE_DIR / "data" / "raw"
RAW_UPLOAD_DIR = RAW_DIR / "uploads"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DOCS_DIR = BASE_DIR / "docs"

RAW_DATASET_PATH = RAW_DIR / "hr_attrition_raw.csv"
DATA_DICTIONARY_PATH = RAW_DIR / "data_dictionary.csv"


@dataclass(frozen=True)
class AppConfig:
    """Application-wide runtime, privacy, and guardrail configuration."""

    app_title: str = "HR Attrition Data Explorer"
    default_target_col: str = "Attrition"
    positive_target_values: tuple[str, ...] = ("Yes", "1", "True", "Left")
    negative_target_values: tuple[str, ...] = ("No", "0", "False", "Stayed")

    # Privacy & statistical reliability thresholds
    min_subgroup_size_ai: int = 10
    low_sample_warning_threshold: int = 30
    max_file_size_mb: int = 25

    # Identifier & sensitive column heuristics
    identifier_column_hints: tuple[str, ...] = (
        "employeeid",
        "emp_id",
        "employeenumber",
        "id",
        "name",
        "fullname",
        "first_name",
        "last_name",
        "email",
        "phone",
        "ssn",
        "address",
    )
    sensitive_column_hints: tuple[str, ...] = (
        "gender",
        "age",
        "maritalstatus",
        "race",
        "ethnicity",
        "religion",
    )

    # Groq LLM settings
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_fallback_models: tuple[str, ...] = (
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    )
    groq_temperature: float = 0.1
    groq_timeout_seconds: int = 30
    numeric_tolerance_pct: float = 0.25

    @property
    def groq_api_key(self) -> str | None:
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key or key.startswith("your_"):
            return None
        return key

    @property
    def has_groq_key(self) -> bool:
        return self.groq_api_key is not None


CONFIG = AppConfig()
