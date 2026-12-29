"""End-to-end pilot verification tests for the CICIDS2017 NIDS pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_MODELS,
    EVALUATION_CSV_FILE,
    FEATURE_SCHEMA_FILE,
    GRAPH_CONTEXT_FILE,
    MODEL_ARTIFACT_FILES,
    MODEL_CONFIGS_FILE,
    PREPROCESSOR_FILE,
    SAMPLE_FLOWS_FILE,
)
from src.inference import NIDSInferenceEngine
from src.pipeline import run_training_pipeline
from src.preprocessing import load_cicids2017


def _make_synthetic_cicids_csv(path: Path, n_rows: int = 500) -> Path:
    rng = np.random.default_rng(42)
    known_ips = [f"192.168.10.{i}" for i in range(1, 16)] + [f"172.16.0.{i}" for i in range(1, 6)]

    is_attack = rng.random(n_rows) < 0.30
    labels = np.where(is_attack, "DDoS", "BENIGN")

    data: dict[str, object] = {
        "Flow ID": [f"flow-{i}" for i in range(n_rows)],
        " Source IP": rng.choice(known_ips, size=n_rows),
        " Source Port": rng.integers(1024, 65535, size=n_rows),
        " Destination IP": rng.choice(known_ips, size=n_rows),
        " Destination Port": rng.choice([80, 443, 22, 53], size=n_rows),
        " Protocol": rng.choice([6, 17], size=n_rows),
        " Timestamp": ["07/07/2017 09:00"] * n_rows,
    }

    # Generate 12 numeric flow features with signal separating Benign vs Attack
    for j in range(12):
        base = rng.normal(loc=100.0 + j * 10, scale=15.0, size=n_rows)
        shift = np.where(is_attack, 60.0 + j * 3.0, 0.0)
        vals = base + shift
        if j == 0:
            vals[0] = np.inf  # Verify inf cleaning
        data[f" Feature_{j}"] = vals

    data[" Label"] = labels
    df = pd.DataFrame(data)
    csv_path = path / "synthetic_cicids.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_full_pilot_pipeline_and_unseen_host_inference(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    _make_synthetic_cicids_csv(data_dir, n_rows=500)

    df = load_cicids2017(data_dir, drop_duplicates=True)
    assert len(df) >= 490
    assert "_binary_label" in df.columns

    eval_df = run_training_pipeline(
        df,
        artifacts_dir=artifacts_dir,
        force_retrain=True,
        ml_optuna_trials=2,
        gnn_optuna_trials=2,
        gnn_epochs=6,
        gnn_patience=3,
        optuna_timeout=60,
    )

    assert len(eval_df) == 8
    assert set(eval_df["model_key"]) == set(ALL_MODELS)
    assert int(eval_df["tuned"].sum()) == 4  # Top 2 ML + Top 2 GNN

    # Verify all required artifacts exist
    for m in ALL_MODELS:
        assert (artifacts_dir / MODEL_ARTIFACT_FILES[m]).exists()
    for fname in [
        PREPROCESSOR_FILE,
        FEATURE_SCHEMA_FILE,
        MODEL_CONFIGS_FILE,
        GRAPH_CONTEXT_FILE,
        EVALUATION_CSV_FILE,
        SAMPLE_FLOWS_FILE,
    ]:
        assert (artifacts_dir / fname).exists()

    schema = json.loads((artifacts_dir / FEATURE_SCHEMA_FILE).read_text(encoding="utf-8"))
    assert schema["num_features"] == 12

    # Verify cached skip behavior when force_retrain=False
    eval_df_cached = run_training_pipeline(
        df,
        artifacts_dir=artifacts_dir,
        force_retrain=False,
        ml_optuna_trials=1,
        gnn_optuna_trials=1,
        gnn_epochs=4,
        gnn_patience=2,
        optuna_timeout=30,
    )
    assert len(eval_df_cached) == 8

    # Verify Streamlit inference engine + unseen host handling
    engine = NIDSInferenceEngine(artifacts_dir)
    assert engine.is_ready()
    assert set(engine.available_models) == set(ALL_MODELS)

    unseen_flow = pd.DataFrame(
        [
            {
                "Source IP": "99.99.99.99",
                "Destination IP": "88.88.88.88",
                **{f"Feature_{j}": 150.0 for j in range(12)},
            }
        ]
    )
    comp = engine.compare_all(unseen_flow)
    assert len(comp) == 8
    for out in comp:
        prob = float(out["probabilities"][0])
        assert 0.0 <= prob <= 1.0
        if out["model_key"] in ("gcn", "graphsage", "gat"):
            assert bool(out["unseen_src_mask"][0]) is True
            assert bool(out["unseen_dst_mask"][0]) is True
