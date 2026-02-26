from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config
from .data_prep import build_preprocessor, get_feature_target, load_labeled_data


def ensure_directories() -> None:
    for path in [config.DATA_DIR, config.MODELS_DIR, config.REPORTS_DIR]:
        Path(path).mkdir(parents=True, exist_ok=True)


def build_models(preprocessor) -> Dict[str, Pipeline]:
    """Construct model pipelines with shared preprocessing."""
    models: Dict[str, Pipeline] = {}

    log_reg = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
    )
    models["logistic_regression"] = Pipeline(
        steps=[("preprocessor", preprocessor), ("clf", log_reg)]
    )

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    models["random_forest"] = Pipeline(
        steps=[("preprocessor", preprocessor), ("clf", rf)]
    )

    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    models["xgboost"] = Pipeline(
        steps=[("preprocessor", preprocessor), ("clf", xgb)]
    )

    return models


def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_pred: np.ndarray,
) -> Dict:
    """Compute evaluation metrics for a classifier."""
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }

    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    metrics["roc_curve"] = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
    }
    return metrics


def train_and_evaluate() -> None:
    ensure_directories()

    df = load_labeled_data()
    X, y = get_feature_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    model_pipelines = build_models(preprocessor)

    all_metrics: List[Dict] = []
    best_model_name = None
    best_model_auc = -np.inf
    best_model_pipeline: Pipeline | None = None

    for name, pipeline in model_pipelines.items():
        print(f"Training model: {name}")
        pipeline.fit(X_train, y_train)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= config.DEFAULT_THRESHOLD).astype(int)

        metrics = evaluate_model(name, y_test.values, y_proba, y_pred)
        all_metrics.append(metrics)

        roc_auc = metrics["roc_auc"]
        print(f"{name} ROC-AUC: {roc_auc:.4f}, F1: {metrics['f1']:.4f}")

        if roc_auc > best_model_auc:
            best_model_auc = roc_auc
            best_model_name = name
            best_model_pipeline = pipeline

    if best_model_pipeline is None or best_model_name is None:
        raise RuntimeError("No model was successfully trained.")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model_pipeline, config.BEST_MODEL_PATH)
    print(f"Saved best model '{best_model_name}' to {config.BEST_MODEL_PATH}")

    report = {
        "best_model": best_model_name,
        "best_model_roc_auc": float(best_model_auc),
        "models": all_metrics,
        "test_size": config.TEST_SIZE,
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved metrics report to {config.METRICS_PATH}")


if __name__ == "__main__":
    train_and_evaluate()

