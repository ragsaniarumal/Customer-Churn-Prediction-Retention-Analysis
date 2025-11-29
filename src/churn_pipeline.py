from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_churn_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Input dataset is empty.")
    return df


def _find_target(df: pd.DataFrame) -> str:
    candidates = {c.lower().strip(): c for c in df.columns}
    for name in ("churn", "churn_value", "target"):
        if name in candidates:
            return candidates[name]
    raise ValueError("Could not identify the churn target column.")


def _normalise_target(y: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(y):
        values = pd.to_numeric(y, errors="raise").astype(int)
    else:
        mapping = {
            "yes": 1,
            "no": 0,
            "true": 1,
            "false": 0,
            "churn": 1,
            "stay": 0,
            "1": 1,
            "0": 0,
        }
        values = y.astype(str).str.strip().str.lower().map(mapping)
        if values.isna().any():
            unknown = sorted(y[values.isna()].astype(str).unique().tolist())
            raise ValueError(f"Unsupported churn labels: {unknown}")
        values = values.astype(int)
    unique = sorted(values.unique().tolist())
    if unique != [0, 1]:
        raise ValueError(f"Churn target must be binary 0/1; found {unique}")
    return values


def prepare_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    target = _find_target(df)
    y = _normalise_target(df[target])

    id_cols = [
        c for c in df.columns
        if c != target and (c.lower() in {"id", "customerid", "customer_id"} or c.lower().endswith(" id"))
    ]
    ids = (
        df[id_cols[0]].astype(str).rename("customer_id")
        if id_cols
        else pd.Series(np.arange(1, len(df) + 1), name="customer_id", index=df.index).astype(str)
    )

    X = df.drop(columns=[target, *id_cols], errors="ignore").copy()
    for c in X.columns:
        if X[c].dtype == object:
            numeric = pd.to_numeric(X[c].astype(str).str.strip(), errors="coerce")
            if numeric.notna().mean() > 0.98:
                X[c] = numeric
    return X, y, ids


def split_data(X: pd.DataFrame, y: pd.Series) -> SplitData:
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=RANDOM_STATE
    )
    return SplitData(X_train, X_val, X_test, y_train, y_val, y_test)


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        [("num", numeric_pipe, numeric_cols), ("cat", categorical_pipe, categorical_cols)],
        remainder="drop",
    )


def build_models(X: pd.DataFrame, y_train: pd.Series) -> Dict[str, Pipeline]:
    positives = max(int(y_train.sum()), 1)
    negatives = max(int((1 - y_train).sum()), 1)
    scale_pos_weight = negatives / positives

    def wrap(model):
        return Pipeline([("prep", make_preprocessor(X)), ("model", model)])

    return {
        "Logistic Regression": wrap(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        )),
        "Random Forest": wrap(RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
        "XGBoost": wrap(XGBClassifier(
            n_estimators=350,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    }


def best_f1_threshold(y_true: pd.Series, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def classification_metrics(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }


def retention_capture(y_true: Iterable[int], proba: Iterable[float], budget_fraction: float = 0.20) -> dict:
    frame = pd.DataFrame({"churn": list(y_true), "probability": list(proba)})
    frame = frame.sort_values("probability", ascending=False).reset_index(drop=True)
    n_contact = max(1, int(np.ceil(len(frame) * budget_fraction)))
    contacted = frame.head(n_contact)
    total_churners = int(frame["churn"].sum())
    captured = int(contacted["churn"].sum())
    capture_rate = captured / total_churners if total_churners else 0.0
    return {
        "budget_fraction": float(budget_fraction),
        "customers_contacted": int(n_contact),
        "churners_captured": captured,
        "total_churners": total_churners,
        "capture_rate": float(capture_rate),
    }


def run_pipeline(data_path: str | Path, results_dir: str | Path) -> dict:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = load_churn_data(data_path)
    X, y, ids = prepare_xy(df)
    split = split_data(X, y)
    models = build_models(split.X_train, split.y_train)

    comparison = []
    fitted = {}
    thresholds = {}
    for name, model in models.items():
        model.fit(split.X_train, split.y_train)
        val_proba = model.predict_proba(split.X_val)[:, 1]
        threshold = best_f1_threshold(split.y_val, val_proba)
        metrics = classification_metrics(split.y_val, val_proba, threshold)
        comparison.append({"model": name, **metrics})
        fitted[name] = model
        thresholds[name] = threshold

    comparison_df = pd.DataFrame(comparison).sort_values("pr_auc", ascending=False)
    comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)
    best_name = str(comparison_df.iloc[0]["model"])
    best_model = fitted[best_name]
    threshold = thresholds[best_name]

    test_proba = best_model.predict_proba(split.X_test)[:, 1]
    test_metrics = classification_metrics(split.y_test, test_proba, threshold)
    capture = retention_capture(split.y_test.to_numpy(), test_proba, budget_fraction=0.20)

    test_indices = split.X_test.index
    risk = pd.DataFrame({
        "customer_id": ids.loc[test_indices].to_numpy(),
        "churn": split.y_test.to_numpy(),
        "churn_probability": test_proba,
    }).sort_values("churn_probability", ascending=False)
    risk["contact_priority"] = np.arange(1, len(risk) + 1)
    risk.to_csv(results_dir / "risk_ranked_customers.csv", index=False)

    perm = permutation_importance(
        best_model,
        split.X_test,
        split.y_test,
        scoring="average_precision",
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.DataFrame({
        "feature": split.X_test.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(results_dir / "feature_importance.csv", index=False)

    summary = {
        "selected_model": best_name,
        "validation_selection_metric": "pr_auc",
        "test_metrics": test_metrics,
        "retention_top_20_percent": capture,
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "churn_rate": float(y.mean()),
        "random_state": RANDOM_STATE,
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    joblib.dump(best_model, results_dir / "churn_model.joblib")

    _plot_curves(fitted, split, results_dir)
    _plot_importance(importance, results_dir)
    return summary


def _plot_curves(models: Dict[str, Pipeline], split: SplitData, results_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, model in models.items():
        p = model.predict_proba(split.X_test)[:, 1]
        fpr, tpr, _ = roc_curve(split.y_test, p)
        precision, recall, _ = precision_recall_curve(split.y_test, p)
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "model_curves.png", dpi=160)
    plt.close(fig)


def _plot_importance(importance: pd.DataFrame, results_dir: Path) -> None:
    top = importance.head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set_xlabel("Decrease in average precision after permutation")
    ax.set_title("Permutation importance")
    fig.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=160)
    plt.close(fig)
