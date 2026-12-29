"""Leakage-free preprocessing and schema management for CICIDS2017."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    DST_IP_COL,
    FEATURE_SCHEMA_FILE,
    IDENTIFIER_COLS,
    LABEL_COL,
    PREPROCESSOR_FILE,
    RANDOM_SEED,
    SRC_IP_COL,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from CICIDS2017 column names."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Handle common alternative IP column names in some CICIDS2017 mirrors
    rename_map = {}
    if "Src IP" in df.columns and SRC_IP_COL not in df.columns:
        rename_map["Src IP"] = SRC_IP_COL
    if "Dst IP" in df.columns and DST_IP_COL not in df.columns:
        rename_map["Dst IP"] = DST_IP_COL
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def encode_binary_label(series: pd.Series) -> np.ndarray:
    """Encode CICIDS2017 Label column: 0 = Normal/Benign, 1 = Malicious/Attack."""
    if pd.api.types.is_numeric_dtype(series):
        return (series.astype(float) != 0).astype(np.int64).to_numpy()
    cleaned = series.astype(str).str.strip().str.upper()
    return (cleaned != "BENIGN").astype(np.int64).to_numpy()


def load_cicids2017(
    sources: str | Path | Iterable[str | Path],
    sample_n: int | None = None,
    drop_duplicates: bool = True,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Load and clean one or more CICIDS2017 CSV files."""
    if isinstance(sources, (str, Path)):
        p = Path(sources)
        csv_files = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    else:
        csv_files = [Path(s) for s in sources]

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {sources}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        try:
            part = pd.read_csv(path, low_memory=False, encoding="utf-8")
        except UnicodeDecodeError:
            part = pd.read_csv(path, low_memory=False, encoding="latin1")
        part = _normalize_columns(part)
        frames.append(part)

    df = pd.concat(frames, ignore_index=True)

    if LABEL_COL not in df.columns:
        raise ValueError(f"Expected '{LABEL_COL}' column in dataset.")

    # Drop rows with missing label or missing IPs if IP columns exist
    df = df.dropna(subset=[LABEL_COL])
    if SRC_IP_COL in df.columns and DST_IP_COL in df.columns:
        df = df.dropna(subset=[SRC_IP_COL, DST_IP_COL])
        df[SRC_IP_COL] = df[SRC_IP_COL].astype(str).str.strip()
        df[DST_IP_COL] = df[DST_IP_COL].astype(str).str.strip()

    # Convert numeric feature columns and replace inf/-inf with NaN
    non_feature = set(IDENTIFIER_COLS) | {LABEL_COL}
    feature_candidates = [c for c in df.columns if c not in non_feature]
    for col in feature_candidates:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[feature_candidates] = df[feature_candidates].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_candidates, how="all").reset_index(drop=True)

    # Deduplicate before splitting to prevent train/val/test leakage
    if drop_duplicates:
        df = df.drop_duplicates(subset=feature_candidates + [LABEL_COL]).reset_index(drop=True)

    df["_binary_label"] = encode_binary_label(df[LABEL_COL])

    if sample_n is not None and sample_n < len(df):
        df, _ = train_test_split(
            df,
            train_size=sample_n,
            stratify=df["_binary_label"],
            random_state=random_state,
        )
        df = df.reset_index(drop=True)

    return df


def split_data_leakage_free(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified, leakage-free train / validation / test partitions."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    y = df["_binary_label"] if "_binary_label" in df.columns else encode_binary_label(df[LABEL_COL])

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=y,
        random_state=random_state,
    )
    y_temp = (
        temp_df["_binary_label"]
        if "_binary_label" in temp_df.columns
        else encode_binary_label(temp_df[LABEL_COL])
    )
    val_rel = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_rel,
        stratify=y_temp,
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


class FlowPreprocessor:
    """Fits imputation and scaling exclusively on training flows."""

    def __init__(self) -> None:
        self.feature_cols: list[str] = []
        self.feature_stats: dict[str, dict[str, float]] = {}
        self.pipeline: Pipeline | None = None

    def fit(self, train_df: pd.DataFrame) -> "FlowPreprocessor":
        non_feature = set(IDENTIFIER_COLS) | {LABEL_COL, "_binary_label"}
        candidates = [
            c
            for c in train_df.columns
            if c not in non_feature and pd.api.types.is_numeric_dtype(train_df[c])
        ]

        # Drop constant (zero-variance) columns using training data only
        valid_cols: list[str] = []
        for c in candidates:
            col_vals = train_df[c].replace([np.inf, -np.inf], np.nan).dropna()
            if len(col_vals) > 0 and float(col_vals.std()) > 0.0:
                valid_cols.append(c)

        if not valid_cols:
            raise ValueError("No non-constant numeric feature columns found.")

        self.feature_cols = valid_cols
        X_train = train_df[self.feature_cols].replace([np.inf, -np.inf], np.nan)

        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        self.pipeline.fit(X_train)

        # Record summary stats for UI defaults & validation
        self.feature_stats = {}
        for c in self.feature_cols:
            col_vals = X_train[c].dropna()
            self.feature_stats[c] = {
                "min": float(col_vals.min()),
                "max": float(col_vals.max()),
                "median": float(col_vals.median()),
                "mean": float(col_vals.mean()),
                "std": float(col_vals.std()),
            }
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None or not self.feature_cols:
            raise RuntimeError("FlowPreprocessor must be fitted before calling transform().")

        df_norm = _normalize_columns(df)
        aligned = pd.DataFrame(index=df_norm.index)
        for c in self.feature_cols:
            if c in df_norm.columns:
                aligned[c] = pd.to_numeric(df_norm[c], errors="coerce")
            else:
                aligned[c] = np.nan

        aligned = aligned.replace([np.inf, -np.inf], np.nan)
        imputer = self.pipeline.named_steps.get("imputer")
        scaler = self.pipeline.named_steps.get("scaler")
        if imputer is not None and scaler is not None and hasattr(imputer, "statistics_") and hasattr(scaler, "mean_"):
            fill_vals = pd.Series(imputer.statistics_, index=self.feature_cols)
            X_imp = aligned.fillna(fill_vals).to_numpy(dtype=np.float64)
            scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
            X_scaled = (X_imp - scaler.mean_) / scale
        else:
            X_scaled = self.pipeline.transform(aligned)
        return np.asarray(X_scaled, dtype=np.float32)

    def save(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> tuple[Path, Path]:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        prep_path = out_dir / PREPROCESSOR_FILE
        joblib.dump(self, prep_path)

        schema_path = out_dir / FEATURE_SCHEMA_FILE
        schema = {
            "feature_cols": self.feature_cols,
            "num_features": len(self.feature_cols),
            "identifier_cols": IDENTIFIER_COLS,
            "src_ip_col": SRC_IP_COL,
            "dst_ip_col": DST_IP_COL,
            "label_col": LABEL_COL,
            "label_mapping": {"0": "Normal / Benign", "1": "Malicious / Attack"},
            "feature_stats": self.feature_stats,
        }
        schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        return prep_path, schema_path

    @classmethod
    def load(cls, artifacts_dir: Path | str = ARTIFACTS_DIR) -> "FlowPreprocessor":
        prep_path = Path(artifacts_dir) / PREPROCESSOR_FILE
        return joblib.load(prep_path)
