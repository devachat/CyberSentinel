"""Traditional Machine Learning models, Optuna tuning, and Joblib/XGBoost-JSON persistence."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, MODEL_ARTIFACT_FILES, RANDOM_SEED

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _xgb_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_ml_model(model_name: str, params: dict[str, Any] | None = None) -> Any:
    """Instantiate a traditional ML model by registry name."""
    p = dict(params or {})
    if model_name == "logistic_regression":
        defaults = {"max_iter": 1000, "class_weight": "balanced", "random_state": RANDOM_SEED}
        defaults.update(p)
        return LogisticRegression(**defaults)

    if model_name == "gaussian_nb":
        defaults = {"var_smoothing": 1e-9}
        defaults.update(p)
        return GaussianNB(**defaults)

    if model_name == "decision_tree":
        defaults = {
            "max_depth": 16,
            "min_samples_split": 10,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
        }
        defaults.update(p)
        return DecisionTreeClassifier(**defaults)

    if model_name == "random_forest":
        defaults = {
            "n_estimators": 100,
            "max_depth": 20,
            "min_samples_split": 5,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": RANDOM_SEED,
        }
        defaults.update(p)
        return RandomForestClassifier(**defaults)

    if model_name == "xgboost":
        defaults = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "early_stopping_rounds": 20,
            "tree_method": "hist",
            "device": _xgb_device(),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        }
        defaults.update(p)
        return XGBClassifier(**defaults)

    raise ValueError(f"Unknown ML model: {model_name}")


def save_ml_model(model: Any, model_name: str, artifacts_dir: Path | str = ARTIFACTS_DIR) -> Path:
    """Persist ML model: Joblib for sklearn models, native JSON for XGBoost."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / MODEL_ARTIFACT_FILES[model_name]
    if model_name == "xgboost":
        model.save_model(str(path))
    else:
        joblib.dump(model, path)
    return path


def load_ml_model(model_name: str, artifacts_dir: Path | str = ARTIFACTS_DIR) -> Any:
    """Load persisted ML model."""
    path = Path(artifacts_dir) / MODEL_ARTIFACT_FILES[model_name]
    if model_name == "xgboost":
        model = XGBClassifier()
        model.load_model(str(path))
        return model
    return joblib.load(path)


def train_ml_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict[str, Any] | None = None,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    force_retrain: bool = False,
) -> tuple[Any, float, dict[str, Any]]:
    """Train (or load if already completed) a traditional ML model and return (model, train_time_s, config)."""
    out_dir = Path(artifacts_dir)
    artifact_path = out_dir / MODEL_ARTIFACT_FILES[model_name]
    if artifact_path.exists() and not force_retrain:
        model = load_ml_model(model_name, out_dir)
        return model, 0.0, {"reused_cached": True, "params": params or {}}

    model = build_ml_model(model_name, params)
    t0 = time.perf_counter()
    if model_name == "xgboost":
        pos_count = max(int((y_train == 1).sum()), 1)
        neg_count = max(int((y_train == 0).sum()), 1)
        if "scale_pos_weight" not in (params or {}):
            model.set_params(scale_pos_weight=neg_count / pos_count)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    save_ml_model(model, model_name, out_dir)
    return model, train_time, {"reused_cached": False, "params": model.get_params()}


def predict_ml_proba(model: Any, X: np.ndarray) -> np.ndarray:
    """Return probability of class 1 (Malicious / Attack)."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float32)
    preds = model.predict(X)
    return np.asarray(preds, dtype=np.float32)


def tune_ml_model_optuna(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 15,
    timeout: int | None = 300,
) -> tuple[dict[str, Any], float]:
    """Run targeted Optuna hyperparameter optimization on a shortlisted ML model."""

    def objective(trial: optuna.Trial) -> float:
        if model_name == "logistic_regression":
            params = {
                "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
                "solver": trial.suggest_categorical("solver", ["lbfgs", "saga"]),
                "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
            }
        elif model_name == "gaussian_nb":
            params = {
                "var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1e-4, log=True),
            }
        elif model_name == "decision_tree":
            params = {
                "max_depth": trial.suggest_int("max_depth", 4, 32),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 50),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 25),
                "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
                "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
            }
        elif model_name == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 250, step=50),
                "max_depth": trial.suggest_int("max_depth", 8, 32),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
                "class_weight": trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample"]),
            }
        elif model_name == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            }
        else:
            raise ValueError(f"Unsupported model for Optuna tuning: {model_name}")

        model = build_ml_model(model_name, params)
        if model_name == "xgboost":
            pos_count = max(int((y_train == 1).sum()), 1)
            neg_count = max(int((y_train == 0).sum()), 1)
            model.set_params(scale_pos_weight=neg_count / pos_count)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train)

        val_probs = predict_ml_proba(model, X_val)
        val_preds = (val_probs >= 0.5).astype(int)
        # Combined F1 + PR-AUC objective for imbalanced intrusion detection
        f1 = f1_score(y_val, val_preds, zero_division=0)
        pr_auc = average_precision_score(y_val, val_probs)
        return 0.5 * f1 + 0.5 * pr_auc

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study.best_params, float(study.best_value)
