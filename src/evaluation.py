"""Evaluation metrics, latency/size profiling, and Power BI CSV export."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    ARTIFACTS_DIR,
    EVALUATION_CSV_FILE,
    MODEL_ARTIFACT_FILES,
    MODEL_DISPLAY_NAMES,
    MODEL_FAMILY,
)


def compute_all_metrics(
    model_name: str,
    y_true: np.ndarray,
    predict_proba_fn: Callable[[], np.ndarray],
    train_time_sec: float,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    stage: str = "final_test",
    tuned: bool = False,
) -> dict[str, Any]:
    """Evaluate a model on all 12 required metrics and return a flat dict."""
    t0 = time.perf_counter()
    y_prob = np.asarray(predict_proba_fn(), dtype=np.float64)
    inference_total_ms = (time.perf_counter() - t0) * 1000.0
    n_samples = max(len(y_true), 1)
    inference_latency_ms_per_sample = inference_total_ms / n_samples

    y_pred = (y_prob >= 0.5).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Handle single-class edge cases safely
    if len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    artifact_path = Path(artifacts_dir) / MODEL_ARTIFACT_FILES[model_name]
    size_bytes = artifact_path.stat().st_size if artifact_path.exists() else 0

    return {
        "model_key": model_name,
        "model_name": MODEL_DISPLAY_NAMES[model_name],
        "model_family": MODEL_FAMILY[model_name],
        "stage": stage,
        "tuned": tuned,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "train_time_sec": float(train_time_sec),
        "inference_total_ms": float(inference_total_ms),
        "inference_latency_ms_per_sample": float(inference_latency_ms_per_sample),
        "model_size_kb": float(size_bytes / 1024.0),
        "model_size_mb": float(size_bytes / (1024.0 * 1024.0)),
        "num_eval_samples": int(len(y_true)),
    }


def export_evaluation_csv(
    results: list[dict[str, Any]],
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    filename: str = EVALUATION_CSV_FILE,
) -> Path:
    """Export evaluation metrics to CSV for Power BI and Streamlit reporting."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    out_path = out_dir / filename
    df.to_csv(out_path, index=False)
    return out_path
