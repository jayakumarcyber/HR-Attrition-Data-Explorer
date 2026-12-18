"""Leakage-free holdout-evaluated P2 experimental attrition baselines."""

from __future__ import annotations

from datetime import datetime, timezone
import re

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CONFIG
from src.analytics.metrics import is_attrition_positive
from src.schemas import FeatureImportanceItem, MLModelMetrics, MLTrainingReport

IDENTIFIER_TOKENS = (
    "employeeid",
    "emp_id",
    "employeenumber",
    "employee_number",
    "empcode",
    "name",
    "full_name",
    "email",
    "phone",
    "ssn",
)

LEAKAGE_EXACT_NAMES = {
    "attrition",
    "attrition_yes",
    "attrition_no",
    "attrition_flag",
    "attrition_label",
    "attrition_binary",
    "is_attrited",
    "left_company",
    "terminated",
    "termination",
    "termination_date",
    "termination_reason",
    "resigned",
    "resignation",
    "exit_date",
    "exit_reason",
    "leaving_reason",
    "churn",
}


def _normalize_col_name(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def _identify_static_exclusions(
    columns: list[str],
    *,
    target_col: str,
    identifier_cols: list[str],
) -> dict[str, str]:
    """Identify target, target-derived columns, identifiers, and leakage names prior to encoding."""
    reasons: dict[str, str] = {}
    target_norm = _normalize_col_name(target_col)
    explicit_ids = set(identifier_cols)

    for col in columns:
        norm = _normalize_col_name(col)
        if col == target_col or norm == target_norm:
            reasons[col] = "target_column"
        elif col in explicit_ids or norm in IDENTIFIER_TOKENS or norm.endswith("_id"):
            reasons[col] = "identifier_or_pii"
        elif (
            norm in LEAKAGE_EXACT_NAMES
            or "attrition" in norm
            or norm.startswith(f"{target_norm}_")
            or norm.endswith(f"_{target_norm}")
        ):
            reasons[col] = "target_derived_or_leakage"
    return reasons


def _detect_train_direct_leakage(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, str]:
    """Detect columns in X_train only that deterministically reconstruct y_train (perfect 1:1 proxy)."""
    leaks: dict[str, str] = {}
    y_arr = y_train.to_numpy()
    for col in X_train.columns:
        s = X_train[col]
        if s.dropna().empty:
            leaks[col] = "all_missing_in_train"
            continue
        if pd.api.types.is_numeric_dtype(s):
            num = pd.to_numeric(s, errors="coerce")
            valid = num.notna()
            if valid.sum() >= 10 and num[valid].nunique() > 1:
                corr = np.corrcoef(num[valid], y_arr[valid])[0, 1]
                if not np.isnan(corr) and abs(corr) >= 0.995:
                    leaks[col] = f"perfect_train_target_correlation (|r|={abs(corr):.3f})"
        else:
            # Categorical/object column whose every non-null category maps purely to a single target class
            grp = pd.DataFrame({"feat": s.fillna("__NA__").astype(str), "y": y_arr}).groupby("feat")["y"]
            if grp.ngroups >= 2 and (grp.nunique() == 1).all():
                leaks[col] = "exact_categorical_target_bijection_in_train"
    return leaks


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer so preprocessing fits strictly on training folds."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _tune_threshold_on_training(
    pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[float, str]:
    """Tune classification threshold using StratifiedKFold out-of-fold predictions on X_train only."""
    min_class_count = int(y_train.value_counts().min())
    if min_class_count < 2:
        return 0.5, "Default threshold 0.50 used (too few minority training rows for StratifiedKFold)."

    n_splits = min(5, min_class_count)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        clone(pipe),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    candidates = np.round(np.linspace(0.20, 0.80, 61), 2)
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in candidates:
        oof_preds = (oof_probs >= thresh).astype(int)
        score = float(f1_score(y_train, oof_preds, zero_division=0))
        if score > best_f1 or (np.isclose(score, best_f1) and abs(thresh - 0.5) < abs(best_thresh - 0.5)):
            best_f1 = score
            best_thresh = float(thresh)

    note = (
        f"Tuned on training data only via {n_splits}-fold StratifiedKFold OOF F1 optimization "
        f"(holdout test set never used for threshold selection)."
    )
    return round(best_thresh, 2), note


def _clean_feature_name(raw_name: str) -> str:
    return raw_name.replace("num__", "").replace("cat__", "")


def _assert_no_leakage_features(feature_names: list[str], target_col: str, identifier_cols: list[str]) -> None:
    target_norm = _normalize_col_name(target_col)
    blocked_ids = {_normalize_col_name(c) for c in identifier_cols} | {"employeeid", "emp_id"}
    for raw_name in feature_names:
        cleaned = _clean_feature_name(raw_name)
        norm = _normalize_col_name(cleaned)
        if (
            "attrition" in norm
            or norm == target_norm
            or norm.startswith(f"{target_norm}_")
            or any(norm == bid or norm.startswith(f"{bid}_") for bid in blocked_ids)
        ):
            raise RuntimeError(f"Leakage guard triggered: forbidden feature '{cleaned}' entered model matrix.")


def train_attrition_models(
    df: pd.DataFrame,
    *,
    target_col: str = CONFIG.default_target_col,
    identifier_cols: list[str] | None = None,
) -> MLTrainingReport:
    """Train leakage-free Logistic Regression, Random Forest, and Dummy baseline with holdout evaluation."""
    if df.empty or target_col not in df.columns:
        raise ValueError(f"Dataset must be non-empty and contain target column '{target_col}'.")

    id_cols = list(identifier_cols or [])
    work = df.dropna(subset=[target_col]).copy()
    y = is_attrition_positive(work[target_col]).astype(int)

    if y.nunique() < 2 or len(work) < 25:
        raise ValueError(
            "At least 25 labeled rows with both positive and negative classes are required to train models."
        )

    exclusion_reasons = _identify_static_exclusions(
        list(work.columns),
        target_col=target_col,
        identifier_cols=id_cols,
    )
    candidate_cols = [c for c in work.columns if c not in exclusion_reasons]
    if not candidate_cols:
        raise ValueError("No valid input feature columns remain after excluding target, leakage, and identifier columns.")

    # Stratified 80/20 split BEFORE checking training-data statistical leakage or fitting preprocessing
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        work[candidate_cols],
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    train_leaks = _detect_train_direct_leakage(X_train_raw, y_train)
    if train_leaks:
        exclusion_reasons.update(train_leaks)

    feature_cols = [c for c in candidate_cols if c not in exclusion_reasons]
    if not feature_cols:
        raise ValueError("No valid input feature columns remain after leakage checks.")

    X_train = X_train_raw[feature_cols].copy()
    X_test = X_test_raw[feature_cols].copy()

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X_train[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    lr_pipe = Pipeline(
        [
            ("prep", _build_preprocessor(numeric_cols, categorical_cols)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    rf_pipe = Pipeline(
        [
            ("prep", _build_preprocessor(numeric_cols, categorical_cols)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=42,
                ),
            ),
        ]
    )
    dummy_pipe = Pipeline(
        [
            ("prep", _build_preprocessor(numeric_cols, categorical_cols)),
            ("clf", DummyClassifier(strategy="most_frequent", random_state=42)),
        ]
    )

    # Tune thresholds strictly inside X_train / y_train
    lr_thresh, lr_note = _tune_threshold_on_training(lr_pipe, X_train, y_train)
    rf_thresh, _ = _tune_threshold_on_training(rf_pipe, X_train, y_train)

    # Fit final pipelines strictly on full training split
    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)
    dummy_pipe.fit(X_train, y_train)

    lr_feature_names = list(lr_pipe.named_steps["prep"].get_feature_names_out())
    rf_feature_names = list(rf_pipe.named_steps["prep"].get_feature_names_out())
    _assert_no_leakage_features(lr_feature_names, target_col=target_col, identifier_cols=id_cols)
    _assert_no_leakage_features(rf_feature_names, target_col=target_col, identifier_cols=id_cols)

    def _eval_model(
        name: str,
        pipe: Pipeline,
        *,
        threshold: float,
        feature_names: list[str],
        kind: str,
    ) -> MLModelMetrics:
        probs = pipe.predict_proba(X_test)[:, 1]
        if kind == "dummy":
            preds = pipe.predict(X_test)
        else:
            preds = (probs >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        clf = pipe.named_steps["clf"]

        top_feats: list[FeatureImportanceItem] = []
        if kind == "linear":
            coefs = clf.coef_[0]
            pairs = sorted(zip(feature_names, coefs), key=lambda x: abs(x[1]), reverse=True)[:10]
            top_feats = [
                FeatureImportanceItem(
                    feature=_clean_feature_name(fname),
                    importance=round(float(abs(val)), 4),
                    direction="higher_risk_association" if val > 0 else "lower_risk_association",
                )
                for fname, val in pairs
            ]
        elif kind == "tree":
            imps = clf.feature_importances_
            pairs = sorted(zip(feature_names, imps), key=lambda x: x[1], reverse=True)[:10]
            top_feats = [
                FeatureImportanceItem(
                    feature=_clean_feature_name(fname),
                    importance=round(float(val), 4),
                    direction="tree_importance_association",
                )
                for fname, val in pairs
            ]

        return MLModelMetrics(
            model_name=name,
            is_baseline=(kind == "dummy"),
            decision_threshold=threshold,
            accuracy=round(float(accuracy_score(y_test, preds)), 4),
            precision=round(float(precision_score(y_test, preds, zero_division=0)), 4),
            recall=round(float(recall_score(y_test, preds, zero_division=0)), 4),
            f1=round(float(f1_score(y_test, preds, zero_division=0)), 4),
            roc_auc=round(float(roc_auc_score(y_test, probs)), 4),
            pr_auc=round(float(average_precision_score(y_test, probs)), 4),
            train_rows=int(len(X_train)),
            test_rows=int(len(X_test)),
            positive_rate_test_pct=round(float(y_test.mean() * 100), 2),
            confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            top_features=top_feats,
        )

    lr_metrics = _eval_model(
        "Logistic Regression",
        lr_pipe,
        threshold=lr_thresh,
        feature_names=lr_feature_names,
        kind="linear",
    )
    rf_metrics = _eval_model(
        "Random Forest",
        rf_pipe,
        threshold=rf_thresh,
        feature_names=rf_feature_names,
        kind="tree",
    )
    dummy_metrics = _eval_model(
        "Dummy Majority Baseline",
        dummy_pipe,
        threshold=0.5,
        feature_names=[],
        kind="dummy",
    )

    # Aggregate-only holdout segment risk summary (respecting k-anonymity n >= 10, no individual targeting)
    segment_summary: list[dict] = []
    group_col = "Department" if "Department" in X_test.columns else (categorical_cols[0] if categorical_cols else None)
    if group_col:
        test_eval = pd.DataFrame(
            {
                "segment": X_test[group_col].astype(str).values,
                "actual": y_test.values,
                "lr_prob": lr_pipe.predict_proba(X_test)[:, 1],
                "rf_prob": rf_pipe.predict_proba(X_test)[:, 1],
            }
        )
        grouped = (
            test_eval.groupby("segment")
            .agg(
                test_n=("actual", "count"),
                actual_rate_pct=("actual", lambda s: round(float(s.mean() * 100), 2)),
                lr_pred_risk_pct=("lr_prob", lambda s: round(float(s.mean() * 100), 2)),
                rf_pred_risk_pct=("rf_prob", lambda s: round(float(s.mean() * 100), 2)),
            )
            .reset_index()
        )
        grouped = grouped[grouped["test_n"] >= CONFIG.min_subgroup_size_ai]
        segment_summary = grouped.to_dict(orient="records")

    imbalance_strategy = (
        "Stratified 80/20 train-test split preserves class prevalence; Logistic Regression uses "
        "class_weight='balanced' and Random Forest uses class_weight='balanced_subsample' (min_samples_leaf=3) "
        "to weight minority attrition cases without generating synthetic records. Evaluated with PR-AUC, ROC-AUC, "
        "F1, Precision, Recall, and Confusion Matrix against a DummyClassifier majority-class baseline."
    )

    caveats = [
        "EXPERIMENTAL PREDICTIONS ON SYNTHETIC DATA: Results are cross-sectional pattern baselines on synthetic HR data, not verified real-world forecasts.",
        "ZERO TARGET LEAKAGE & PRIVACY: Target column, target-derived features (e.g., Attrition, Attrition_Yes, Attrition_No), and identifiers (EmployeeID) are strictly excluded prior to preprocessing; preprocessing and thresholds fit on training data only.",
        "ASSOCIATION != CAUSATION: Logistic Regression coefficients and Random Forest importances reflect statistical associations only, never causal root causes.",
    ]

    return MLTrainingReport(
        target_col=target_col,
        excluded_cols=sorted(exclusion_reasons.keys()),
        exclusion_reasons=exclusion_reasons,
        input_features=feature_cols,
        imbalance_strategy=imbalance_strategy,
        threshold_tuning_note=lr_note,
        models=[lr_metrics, rf_metrics, dummy_metrics],
        segment_risk_summary=segment_summary,
        caveats=caveats,
        trained_at=datetime.now(timezone.utc).isoformat(),
    )
