"""In-memory workspace store managing active raw/cleaned datasets, ML reports, and Policy RAG index."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

import pandas as pd

from config import CONFIG, RAW_DATASET_PATH
from src.cleaning.cleaner import propose_cleaning_actions
from src.ingestion.loader import load_dataset_from_path
from src.ingestion.profiler import profile_dataframe
from src.rag.policy_rag import PolicyIndex
from src.schemas import (
    AgentResult,
    CleaningAction,
    CleaningReport,
    DatasetMetadata,
    DatasetProfile,
    MLTrainingReport,
)


@dataclass
class WorkspaceState:
    """Single-workspace analytical state keeping raw data immutable."""

    raw_df: pd.DataFrame | None = None
    dataset_meta: DatasetMetadata | None = None
    raw_profile: DatasetProfile | None = None
    proposed_actions: list[CleaningAction] = field(default_factory=list)
    cleaned_df: pd.DataFrame | None = None
    cleaned_profile: DatasetProfile | None = None
    cleaning_report: CleaningReport | None = None
    target_col: str = CONFIG.default_target_col
    ml_report: MLTrainingReport | None = None
    policy_index: PolicyIndex | None = None
    last_agent_result: AgentResult | None = None
    active_thread_id: str = field(default_factory=lambda: f"hr-chat-{uuid4().hex[:8]}")

    def rotate_thread(self) -> str:
        self.active_thread_id = f"hr-chat-{uuid4().hex[:8]}"
        self.last_agent_result = None
        return self.active_thread_id

    def load_raw(self, raw_df: pd.DataFrame, meta: DatasetMetadata) -> None:
        profile = profile_dataframe(raw_df)
        self.raw_df = raw_df
        self.dataset_meta = meta
        self.raw_profile = profile
        self.target_col = profile.detected_target_col or CONFIG.default_target_col
        self.proposed_actions = propose_cleaning_actions(raw_df, profile)
        self.cleaned_df = None
        self.cleaned_profile = None
        self.cleaning_report = None
        self.ml_report = None
        self.rotate_thread()

    def get_working(self) -> tuple[pd.DataFrame, DatasetProfile, bool]:
        if self.cleaned_df is not None and self.cleaned_profile is not None:
            return self.cleaned_df, self.cleaned_profile, True
        if self.raw_df is not None and self.raw_profile is not None:
            return self.raw_df, self.raw_profile, False
        raise ValueError("No dataset is currently loaded.")


STORE = WorkspaceState()
if RAW_DATASET_PATH.is_file():
    _df, _meta = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    STORE.load_raw(_df, _meta)
