"""End-to-end training, shortlisting, Optuna tuning, and test evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    GNN_MODELS,
    ML_MODELS,
    MODEL_CONFIGS_FILE,
    RANDOM_SEED,
    SAMPLE_FLOWS_FILE,
)
from src.evaluation import compute_all_metrics, export_evaluation_csv
from src.graph_builder import HostGraphContext
from src.models_gnn import predict_gnn_proba, train_gnn_model, tune_gnn_model_optuna
from src.models_ml import predict_ml_proba, train_ml_model, tune_ml_model_optuna
from src.preprocessing import FlowPreprocessor, split_data_leakage_free


def run_training_pipeline(
    df: pd.DataFrame,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    force_retrain: bool = False,
    ml_optuna_trials: int = 12,
    gnn_optuna_trials: int = 8,
    gnn_epochs: int = 35,
    gnn_patience: int = 7,
    optuna_timeout: int | None = 300,
) -> pd.DataFrame:
    """
    Execute the complete, leakage-free experimental protocol:
    1. Split into train / val / test.
    2. Fit preprocessor and build historical host graph strictly on train.
    3. Train baseline versions of all 8 models (skipping cached unless force_retrain=True).
    4. Select top 2 Traditional ML and top 2 GNN models on validation performance.
    5. Run Optuna hyperparameter optimization on those 4 shortlisted models.
    6. Retrain shortlisted models with best Optuna params & evaluate all 8 on untouched test set.
    7. Export model_configs.json, sample_flows.csv, and evaluation_results.csv.
    """
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs_path = out_dir / MODEL_CONFIGS_FILE
    existing_configs: dict[str, Any] = (
        json.loads(configs_path.read_text(encoding="utf-8")) if configs_path.exists() else {}
    )

    # 1. Leakage-free split
    train_df, val_df, test_df = split_data_leakage_free(df, random_state=RANDOM_SEED)

    # 2. Preprocessing (fit on train only)
    prep = FlowPreprocessor().fit(train_df)
    prep.save(out_dir)

    X_train = prep.transform(train_df)
    X_val = prep.transform(val_df)
    X_test = prep.transform(test_df)

    y_train = train_df["_binary_label"].to_numpy(dtype=np.int64)
    y_val = val_df["_binary_label"].to_numpy(dtype=np.int64)
    y_test = test_df["_binary_label"].to_numpy(dtype=np.int64)

    # Save sample test flows for Streamlit quick-load
    n_benign = min(15, int((y_test == 0).sum()))
    n_attack = min(15, int((y_test == 1).sum()))
    sample_parts = []
    if n_benign > 0:
        sample_parts.append(test_df[y_test == 0].sample(n=n_benign, random_state=RANDOM_SEED))
    if n_attack > 0:
        sample_parts.append(test_df[y_test == 1].sample(n=n_attack, random_state=RANDOM_SEED))
    if sample_parts:
        pd.concat(sample_parts, ignore_index=True).drop(columns=["_binary_label"], errors="ignore").to_csv(
            out_dir / SAMPLE_FLOWS_FILE, index=False
        )

    # 3. Historical Host Graph (built strictly from train)
    graph_ctx = HostGraphContext.build_from_train(train_df, X_train, seed=RANDOM_SEED)
    graph_ctx.save(out_dir)

    train_graph = graph_ctx.build_train_graph(train_df, X_train, y_train)
    val_graph = graph_ctx.build_query_graph(val_df, X_val, y_val)
    test_graph = graph_ctx.build_query_graph(test_df, X_test, y_test)

    # 4. Train baselines of all 8 models & score on validation
    ml_models: dict[str, Any] = {}
    gnn_models: dict[str, Any] = {}
    train_times: dict[str, float] = {}
    val_scores: dict[str, float] = {}
    model_configs: dict[str, Any] = dict(existing_configs)

    for name in ML_MODELS:
        model, t_sec, cfg = train_ml_model(
            name, X_train, y_train, X_val, y_val, artifacts_dir=out_dir, force_retrain=force_retrain
        )
        ml_models[name] = model
        train_times[name] = t_sec
        model_configs[name] = {"family": "ml", **cfg}
        val_m = compute_all_metrics(
            name, y_val, lambda m=model: predict_ml_proba(m, X_val), t_sec, out_dir, stage="val_baseline"
        )
        val_scores[name] = 0.5 * val_m["f1_score"] + 0.5 * val_m["pr_auc"]

    for name in GNN_MODELS:
        model, t_sec, cfg = train_gnn_model(
            name,
            train_graph,
            val_graph,
            epochs=gnn_epochs,
            patience=gnn_patience,
            artifacts_dir=out_dir,
            force_retrain=force_retrain,
            existing_config=existing_configs.get(name),
        )
        gnn_models[name] = model
        train_times[name] = t_sec
        model_configs[name] = cfg
        val_m = compute_all_metrics(
            name,
            y_val,
            lambda m=model: predict_gnn_proba(m, val_graph),
            t_sec,
            out_dir,
            stage="val_baseline",
        )
        val_scores[name] = 0.5 * val_m["f1_score"] + 0.5 * val_m["pr_auc"]

    # 5. Shortlist top 2 ML + top 2 GNN based on validation performance
    top2_ml = sorted(ML_MODELS, key=lambda n: val_scores[n], reverse=True)[:2]
    top2_gnn = sorted(GNN_MODELS, key=lambda n: val_scores[n], reverse=True)[:2]
    tuned_set = set(top2_ml + top2_gnn)

    # 6. Targeted Optuna hyperparameter optimization on shortlisted models
    for name in top2_ml:
        best_params, _ = tune_ml_model_optuna(
            name, X_train, y_train, X_val, y_val, n_trials=ml_optuna_trials, timeout=optuna_timeout
        )
        model, t_sec, cfg = train_ml_model(
            name,
            X_train,
            y_train,
            X_val,
            y_val,
            params=best_params,
            artifacts_dir=out_dir,
            force_retrain=True,
        )
        ml_models[name] = model
        train_times[name] = t_sec
        model_configs[name] = {"family": "ml", "tuned_params": best_params, **cfg}

    for name in top2_gnn:
        best_params, _ = tune_gnn_model_optuna(
            name,
            train_graph,
            val_graph,
            n_trials=gnn_optuna_trials,
            epochs=max(15, gnn_epochs - 10),
            patience=max(4, gnn_patience - 2),
            timeout=optuna_timeout,
        )
        model, t_sec, cfg = train_gnn_model(
            name,
            train_graph,
            val_graph,
            params=best_params,
            epochs=gnn_epochs,
            patience=gnn_patience,
            artifacts_dir=out_dir,
            force_retrain=True,
        )
        gnn_models[name] = model
        train_times[name] = t_sec
        model_configs[name] = cfg

    configs_path.write_text(json.dumps(model_configs, indent=2, default=str), encoding="utf-8")

    # 7. Evaluate all 8 final models on untouched test set
    test_results: list[dict[str, Any]] = []
    for name in ML_MODELS:
        m = ml_models[name]
        res = compute_all_metrics(
            name,
            y_test,
            lambda mdl=m: predict_ml_proba(mdl, X_test),
            train_times[name],
            out_dir,
            stage="final_test",
            tuned=(name in tuned_set),
        )
        test_results.append(res)

    for name in GNN_MODELS:
        m = gnn_models[name]
        res = compute_all_metrics(
            name,
            y_test,
            lambda mdl=m: predict_gnn_proba(mdl, test_graph),
            train_times[name],
            out_dir,
            stage="final_test",
            tuned=(name in tuned_set),
        )
        test_results.append(res)

    export_evaluation_csv(test_results, out_dir)
    return pd.DataFrame(test_results)
