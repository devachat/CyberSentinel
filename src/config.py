"""Central configuration, model registry, and artifact paths for CICIDS2017 NIDS."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.environ.get("CICIDS_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
DATA_DIR = Path(os.environ.get("CICIDS_DATA_DIR", PROJECT_ROOT / "data"))

RANDOM_SEED = 42

ML_MODELS = [
    "logistic_regression",
    "gaussian_nb",
    "decision_tree",
    "random_forest",
    "xgboost",
]

GNN_MODELS = [
    "gcn",
    "graphsage",
    "gat",
]

ALL_MODELS = ML_MODELS + GNN_MODELS

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "gaussian_nb": "Gaussian Naive Bayes",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "gcn": "Graph Convolutional Network (GCN)",
    "graphsage": "GraphSAGE",
    "gat": "Graph Attention Network (GAT)",
}

MODEL_FAMILY = {
    "logistic_regression": "Traditional ML",
    "gaussian_nb": "Traditional ML",
    "decision_tree": "Traditional ML",
    "random_forest": "Traditional ML",
    "xgboost": "Traditional ML",
    "gcn": "GNN",
    "graphsage": "GNN",
    "gat": "GNN",
}

MODEL_ARTIFACT_FILES = {
    "logistic_regression": "logistic_regression.joblib",
    "gaussian_nb": "gaussian_nb.joblib",
    "decision_tree": "decision_tree.joblib",
    "random_forest": "random_forest.joblib",
    "xgboost": "xgboost.json",
    "gcn": "gcn.pt",
    "graphsage": "graphsage.pt",
    "gat": "gat.pt",
}

PREPROCESSOR_FILE = "preprocessor.joblib"
FEATURE_SCHEMA_FILE = "feature_schema.json"
MODEL_CONFIGS_FILE = "model_configs.json"
GRAPH_CONTEXT_FILE = "graph_context.pt"
EVALUATION_CSV_FILE = "evaluation_results.csv"
SAMPLE_FLOWS_FILE = "sample_flows.csv"

# CICIDS2017 non-feature identifier / label columns (TrafficLabelling format)
IDENTIFIER_COLS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
]
LABEL_COL = "Label"
SRC_IP_COL = "Source IP"
DST_IP_COL = "Destination IP"
TIMESTAMP_COL = "Timestamp"

# Default split proportions (train / val / test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
