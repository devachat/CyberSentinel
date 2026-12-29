"""Unified inference engine for Streamlit (all 8 ML & GNN models)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALL_MODELS,
    ARTIFACTS_DIR,
    FEATURE_SCHEMA_FILE,
    GNN_MODELS,
    GRAPH_CONTEXT_FILE,
    ML_MODELS,
    MODEL_ARTIFACT_FILES,
    MODEL_CONFIGS_FILE,
    MODEL_DISPLAY_NAMES,
    PREPROCESSOR_FILE,
)
from src.graph_builder import HostGraphContext
from src.models_gnn import load_gnn_model, predict_gnn_proba
from src.models_ml import load_ml_model, predict_ml_proba
from src.preprocessing import FlowPreprocessor


class NIDSInferenceEngine:
    """Loads persisted preprocessing, graph context, and all available trained models."""

    def __init__(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.preprocessor: FlowPreprocessor | None = None
        self.feature_schema: dict[str, Any] = {}
        self.model_configs: dict[str, Any] = {}
        self.graph_context: HostGraphContext | None = None
        self.models: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        self.models.clear()
        prep_path = self.artifacts_dir / PREPROCESSOR_FILE
        schema_path = self.artifacts_dir / FEATURE_SCHEMA_FILE
        cfg_path = self.artifacts_dir / MODEL_CONFIGS_FILE
        ctx_path = self.artifacts_dir / GRAPH_CONTEXT_FILE

        if prep_path.exists():
            self.preprocessor = FlowPreprocessor.load(self.artifacts_dir)
        if schema_path.exists():
            self.feature_schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if cfg_path.exists():
            self.model_configs = json.loads(cfg_path.read_text(encoding="utf-8"))
        if ctx_path.exists():
            self.graph_context = HostGraphContext.load(self.artifacts_dir)

        for name in ML_MODELS:
            p = self.artifacts_dir / MODEL_ARTIFACT_FILES[name]
            if p.exists():
                try:
                    self.models[name] = load_ml_model(name, self.artifacts_dir)
                except Exception as exc:
                    print(f"[WARN] Failed to load {name}: {exc}")

        for name in GNN_MODELS:
            p = self.artifacts_dir / MODEL_ARTIFACT_FILES[name]
            if p.exists() and name in self.model_configs:
                try:
                    self.models[name] = load_gnn_model(
                        name, self.model_configs[name], self.artifacts_dir, device="cpu"
                    )
                except Exception as exc:
                    print(f"[WARN] Failed to load {name}: {exc}")

    @property
    def available_models(self) -> list[str]:
        return [m for m in ALL_MODELS if m in self.models]

    def is_ready(self) -> bool:
        return self.preprocessor is not None and len(self.models) > 0

    def predict(self, df: pd.DataFrame, model_name: str) -> dict[str, Any]:
        """Run prediction for a single model on a DataFrame of flows."""
        if self.preprocessor is None:
            raise RuntimeError("Preprocessor artifact not found.")
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' is not loaded.")

        X = self.preprocessor.transform(df)
        unseen_src = np.zeros(len(df), dtype=bool)
        unseen_dst = np.zeros(len(df), dtype=bool)

        t0 = time.perf_counter()
        if model_name in ML_MODELS:
            probs = predict_ml_proba(self.models[model_name], X)
        else:
            if self.graph_context is None:
                raise RuntimeError("Graph context artifact not found for GNN inference.")
            q_graph = self.graph_context.build_query_graph(df, X)
            if q_graph.unseen_src_mask is not None:
                unseen_src = q_graph.unseen_src_mask
            if q_graph.unseen_dst_mask is not None:
                unseen_dst = q_graph.unseen_dst_mask
            probs = predict_gnn_proba(self.models[model_name], q_graph, device="cpu")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        preds = (probs >= 0.5).astype(int)
        return {
            "model_key": model_name,
            "model_name": MODEL_DISPLAY_NAMES[model_name],
            "probabilities": probs,
            "predictions": preds,
            "latency_ms": latency_ms,
            "unseen_src_mask": unseen_src,
            "unseen_dst_mask": unseen_dst,
        }

    def compare_all(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Run all loaded compatible models on the same input flows."""
        outputs: list[dict[str, Any]] = []
        for name in self.available_models:
            if name in GNN_MODELS and self.graph_context is None:
                continue
            outputs.append(self.predict(df, name))
        return outputs
