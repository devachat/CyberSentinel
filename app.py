"""CyberSentinel — Clean Streamlit app comparing all 8 CICIDS2017 NIDS models."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ALL_MODELS,
    ARTIFACTS_DIR,
    DST_IP_COL,
    EVALUATION_CSV_FILE,
    LABEL_COL,
    MODEL_DISPLAY_NAMES,
    MODEL_FAMILY,
    SAMPLE_FLOWS_FILE,
    SRC_IP_COL,
)
from src.inference import NIDSInferenceEngine

st.set_page_config(
    page_title="CyberSentinel | CICIDS2017 NIDS",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
        color: #111827;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

HISTORY_FILE = ARTIFACTS_DIR / "prediction_history.csv"


@st.cache_resource
def get_engine(artifacts_dir: str) -> NIDSInferenceEngine:
    return NIDSInferenceEngine(artifacts_dir)


def _decode_true_label(val: object) -> tuple[int, str]:
    s = str(val).strip().upper()
    if s in ("0", "0.0", "BENIGN", "NORMAL"):
        return 0, "Normal (0)"
    return 1, "Malicious (1)"


def load_history() -> pd.DataFrame:
    if "pred_history" in st.session_state:
        return st.session_state["pred_history"]
    if HISTORY_FILE.exists():
        df = pd.read_csv(HISTORY_FILE)
    else:
        df = pd.DataFrame(
            columns=[
                "timestamp",
                "src_ip",
                "dst_ip",
                "consensus_prediction",
                "malicious_votes",
                "avg_attack_prob",
                "real_label",
                "unseen_host",
            ]
        )
    st.session_state["pred_history"] = df
    return df


def append_history(rows: list[dict]) -> None:
    if not rows:
        return
    hist = load_history()
    new_df = pd.concat([pd.DataFrame(rows), hist], ignore_index=True).head(500)
    st.session_state["pred_history"] = new_df
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    new_df.to_csv(HISTORY_FILE, index=False)


def build_host_graph_figure(
    df: pd.DataFrame,
    probs: np.ndarray,
    preds: np.ndarray,
    unseen_src: np.ndarray,
    unseen_dst: np.ndarray,
) -> go.Figure:
    """Interactive white-background Plotly network graph of hosts and predicted flows."""
    G = nx.DiGraph()
    max_edges = min(len(df), 120)

    for i in range(max_edges):
        src = str(df.iloc[i].get(SRC_IP_COL, f"src_{i}"))
        dst = str(df.iloc[i].get(DST_IP_COL, f"dst_{i}"))
        G.add_node(src, unseen=bool(unseen_src[i]))
        G.add_node(dst, unseen=bool(unseen_dst[i]))
        G.add_edge(src, dst, prob=float(probs[i]), pred=int(preds[i]))

    pos = nx.spring_layout(G, seed=42, k=0.75)

    benign_x, benign_y = [], []
    attack_x, attack_y = [], []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if data["pred"] == 1:
            attack_x.extend([x0, x1, None])
            attack_y.extend([y0, y1, None])
        else:
            benign_x.extend([x0, x1, None])
            benign_y.extend([y0, y1, None])

    fig = go.Figure()
    if benign_x:
        fig.add_trace(
            go.Scatter(
                x=benign_x,
                y=benign_y,
                mode="lines",
                line={"width": 2.2, "color": "#16A34A"},
                name="Normal Flow (0)",
                hoverinfo="none",
            )
        )
    if attack_x:
        fig.add_trace(
            go.Scatter(
                x=attack_x,
                y=attack_y,
                mode="lines",
                line={"width": 3.0, "color": "#DC2626"},
                name="Malicious Flow (1)",
                hoverinfo="none",
            )
        )

    known_x, known_y, known_txt = [], [], []
    unseen_x, unseen_y, unseen_txt = [], [], []
    for node, data in G.nodes(data=True):
        x, y = pos[node]
        deg = G.degree(node)
        status = "Unseen (Cold-Start)" if data.get("unseen") else "Known Historical"
        label = f"Host: {node}<br>Connections: {deg}<br>Status: {status}"
        if data.get("unseen"):
            unseen_x.append(x)
            unseen_y.append(y)
            unseen_txt.append(label)
        else:
            known_x.append(x)
            known_y.append(y)
            known_txt.append(label)

    if known_x:
        fig.add_trace(
            go.Scatter(
                x=known_x,
                y=known_y,
                mode="markers+text",
                marker={"size": 16, "color": "#0284C7", "symbol": "circle"},
                text=[n for n, d in G.nodes(data=True) if not d.get("unseen")],
                textposition="top center",
                hovertext=known_txt,
                hoverinfo="text",
                name="Known Host",
            )
        )
    if unseen_x:
        fig.add_trace(
            go.Scatter(
                x=unseen_x,
                y=unseen_y,
                mode="markers+text",
                marker={"size": 18, "color": "#D97706", "symbol": "diamond"},
                text=[n for n, d in G.nodes(data=True) if d.get("unseen")],
                textposition="top center",
                hovertext=unseen_txt,
                hoverinfo="text",
                name="Unseen Host",
            )
        )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#111827"},
        title="Host & Flow Connection Graph",
        showlegend=True,
        hovermode="closest",
        margin={"l": 15, "r": 15, "t": 45, "b": 15},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        height=420,
    )
    return fig


def main() -> None:
    st.title("CyberSentinel — CICIDS2017 Intrusion Detection")
    st.caption("Comparing 5 Traditional ML Models + 3 Edge-Aware GNNs (GCN, GraphSAGE, GAT)")

    with st.sidebar:
        st.header("Loaded Models")
        artifacts_input = st.text_input("Artifacts Folder", value=str(ARTIFACTS_DIR))
        engine = get_engine(artifacts_input)
        available = engine.available_models

        if not engine.is_ready():
            st.error(
                "No trained models found in `artifacts/`. "
                "Place your Colab-trained `artifacts/` folder there."
            )
            st.stop()

        for m in ALL_MODELS:
            status = "Loaded" if m in available else "Missing"
            st.write(f"- {MODEL_DISPLAY_NAMES[m]} ({status})")

    tab_main, tab_eval, tab_history = st.tabs(
        [
            "Dataset & Prediction",
            "Evaluation & Power BI",
            "History",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Sample Table + Editable Flow + All-8-Model Compare
    # ------------------------------------------------------------------
    with tab_main:
        st.info("To see how data exploration (EDA) and preprocessing/training work, open the Colab notebooks below:")
        nb_c1, nb_c2 = st.columns(2)
        nb_c1.link_button(
            "Open EDA Notebook in Colab",
            "https://colab.research.google.com/drive/1paFXSDl9viChttA-qK3djWovJ84JCOr5",
            use_container_width=True,
        )
        nb_c2.link_button(
            "Open Preprocessing & Training Notebook in Colab",
            "https://colab.research.google.com/drive/1HYpL1bu59deH-Arle0ooj-1I_bGhloqY",
            use_container_width=True,
        )

        sample_path = Path(artifacts_input) / SAMPLE_FLOWS_FILE
        feature_cols = engine.feature_schema.get("feature_cols", [])

        if sample_path.exists():
            sample_df = pd.read_csv(sample_path)
            st.subheader("1. Sample Records from CICIDS2017 Test Set")

            preview_cols = [
                c
                for c in [
                    SRC_IP_COL,
                    DST_IP_COL,
                    "Destination Port",
                    "Protocol",
                    "Flow Duration",
                    "Total Fwd Packets",
                    LABEL_COL,
                ]
                if c in sample_df.columns
            ]
            st.dataframe(
                sample_df[preview_cols] if preview_cols else sample_df.head(20),
                use_container_width=True,
                height=240,
            )

            row_idx = st.number_input(
                "Pick a row index to inspect, edit, and predict",
                min_value=0,
                max_value=max(len(sample_df) - 1, 0),
                value=0,
            )
            base_row = sample_df.iloc[int(row_idx)].to_dict()
        else:
            st.info(f"No `{SAMPLE_FLOWS_FILE}` found; using default flow values.")
            feature_stats = engine.feature_schema.get("feature_stats", {})
            base_row = {
                SRC_IP_COL: "192.168.10.50",
                DST_IP_COL: "172.16.0.1",
                **{f: float(feature_stats.get(f, {}).get("median", 0.0)) for f in feature_cols},
            }

        has_real_label = LABEL_COL in base_row and pd.notna(base_row[LABEL_COL])
        true_int, true_text = (
            _decode_true_label(base_row[LABEL_COL]) if has_real_label else (None, "Unknown")
        )

        st.subheader("2. Edit Flow Values (Optional)")
        key_cols = [
            c
            for c in [SRC_IP_COL, DST_IP_COL] + feature_cols[:6]
            if c in base_row or c in (SRC_IP_COL, DST_IP_COL)
        ]
        quick_df = pd.DataFrame([{c: base_row.get(c, 0.0) for c in key_cols}])
        edited_quick = st.data_editor(quick_df, use_container_width=True, num_rows="fixed")

        full_row = dict(base_row)
        for c in key_cols:
            full_row[c] = edited_quick.iloc[0][c]

        with st.expander(f"Edit All {len(feature_cols)} Flow Features"):
            cols = st.columns(4)
            for idx, feat in enumerate(feature_cols):
                if feat in key_cols:
                    continue
                full_row[feat] = cols[idx % 4].number_input(
                    feat,
                    value=float(full_row.get(feat, 0.0)),
                    format="%.4f",
                    key=f"edit_{row_idx if sample_path.exists() else 0}_{feat}",
                )

        input_df = pd.DataFrame([full_row])

        if st.button("Predict & Compare All 8 Models", type="primary", use_container_width=True):
            comp_outputs = engine.compare_all(input_df)
            comp_rows = []
            for o in comp_outputs:
                p = float(o["probabilities"][0])
                c = int(o["predictions"][0])
                comp_rows.append(
                    {
                        "Model": o["model_name"],
                        "Family": MODEL_FAMILY[o["model_key"]],
                        "Prediction": "Malicious (1)" if c == 1 else "Normal (0)",
                        "Attack Probability": p,
                        "Matches Real Answer": (
                            "Yes" if (true_int is not None and c == true_int) else
                            ("No" if true_int is not None else "N/A")
                        ),
                        "Latency (ms)": round(o["latency_ms"], 2),
                    }
                )
            comp_df = pd.DataFrame(comp_rows)

            mal_votes = sum(int(o["predictions"][0]) for o in comp_outputs)
            consensus = 1 if mal_votes >= (len(comp_outputs) / 2) else 0
            consensus_text = "Malicious (1)" if consensus == 1 else "Normal (0)"
            avg_prob = float(np.mean([float(o["probabilities"][0]) for o in comp_outputs]))

            gnn_out = next((o for o in comp_outputs if o["model_key"] in ("gcn", "graphsage", "gat")), comp_outputs[0])
            unseen = bool(gnn_out["unseen_src_mask"][0] or gnn_out["unseen_dst_mask"][0])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Consensus Prediction", consensus_text, f"{mal_votes}/{len(comp_outputs)} Malicious votes")
            m2.metric("Avg Attack Probability", f"{avg_prob:.2%}")
            if true_int is not None:
                match_str = "Match" if consensus == true_int else "Mismatch"
                m3.metric("Real Dataset Answer", true_text, delta=match_str)
            else:
                m3.metric("Real Dataset Answer", "N/A (Custom)")
            m4.metric("Host Context", "Unseen Host" if unseen else "Known Host")

            st.dataframe(comp_df, use_container_width=True)

            append_history(
                [
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "src_ip": str(full_row.get(SRC_IP_COL, "N/A")),
                        "dst_ip": str(full_row.get(DST_IP_COL, "N/A")),
                        "consensus_prediction": "Malicious" if consensus == 1 else "Normal",
                        "malicious_votes": f"{mal_votes}/{len(comp_outputs)}",
                        "avg_attack_prob": round(avg_prob, 4),
                        "real_label": true_text,
                        "unseen_host": unseen,
                    }
                ]
            )

            col_v1, col_v2 = st.columns(2)
            with col_v1:
                fig_bar = px.bar(
                    comp_df,
                    x="Attack Probability",
                    y="Model",
                    color="Family",
                    orientation="h",
                    range_x=[0, 1],
                    text_auto=".2%",
                    template="plotly_white",
                    color_discrete_map={"Traditional ML": "#2563EB", "GNN": "#EA580C"},
                    title="Attack Probability Across All 8 Models",
                )
                fig_bar.update_layout(
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font={"color": "#111827"},
                    height=420,
                    margin={"l": 15, "r": 15, "t": 45, "b": 15},
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with col_v2:
                fig_graph = build_host_graph_figure(
                    input_df,
                    gnn_out["probabilities"],
                    gnn_out["predictions"],
                    gnn_out["unseen_src_mask"],
                    gnn_out["unseen_dst_mask"],
                )
                st.plotly_chart(fig_graph, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Evaluation & Power BI Report (Google Drive View)
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Power BI Report (Google Drive)")
        eval_path = Path(artifacts_input) / EVALUATION_CSV_FILE

        if eval_path.exists():
            eval_df = pd.read_csv(eval_path)
            best_f1_row = eval_df.loc[eval_df["f1_score"].idxmax()]
            best_pr_row = eval_df.loc[eval_df["pr_auc"].idxmax()]
            fastest_row = eval_df.loc[eval_df["inference_latency_ms_per_sample"].idxmin()]
            smallest_row = eval_df.loc[eval_df["model_size_kb"].idxmin()]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Best F1-Score", f"{best_f1_row['f1_score']:.4f}", best_f1_row["model_name"])
            k2.metric("Best PR-AUC", f"{best_pr_row['pr_auc']:.4f}", best_pr_row["model_name"])
            k3.metric(
                "Fastest Inference",
                f"{fastest_row['inference_latency_ms_per_sample']:.4f} ms/flow",
                fastest_row["model_name"],
            )
            k4.metric("Smallest Model", f"{smallest_row['model_size_kb']:.1f} KB", smallest_row["model_name"])

        drive_preview_url = "https://drive.google.com/file/d/17K5jh0IJ0y039ohsg8l5olPOxfHwamza/preview"
        drive_view_url = "https://drive.google.com/file/d/17K5jh0IJ0y039ohsg8l5olPOxfHwamza/view?usp=sharing"
        st.link_button("Open Power BI Report in Google Drive", drive_view_url)
        st.components.v1.iframe(drive_preview_url, height=720, scrolling=True)

        if eval_path.exists():
            with st.expander("View Raw Evaluation Metrics Table"):
                st.dataframe(eval_df, use_container_width=True)

        # Hyperparameter Tuning Comparison (Baseline vs. Optuna Tuned)
        st.markdown("---")
        st.subheader("Optuna Hyperparameter Tuning — Baseline vs. Modified Values")
        cfgs = engine.model_configs
        if cfgs:
            hp_rows = []
            # Traditional ML baselines vs tuned
            ml_baselines = {
                "random_forest": {"n_estimators": 100, "max_depth": 20, "min_samples_split": 5},
                "xgboost": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1},
            }
            for m_key, base_vals in ml_baselines.items():
                tuned_vals = cfgs.get(m_key, {}).get("tuned_params", {})
                if tuned_vals:
                    for p_name, b_val in base_vals.items():
                        if p_name in tuned_vals:
                            hp_rows.append({
                                "Model": MODEL_DISPLAY_NAMES[m_key],
                                "Family": "Traditional ML",
                                "Hyperparameter": p_name,
                                "Baseline": float(b_val),
                                "Optuna Tuned": float(tuned_vals[p_name]),
                            })

            # GNN baselines vs tuned
            gnn_base = {"hidden_dim": 64, "num_layers": 2, "dropout": 0.2, "lr": 0.001, "weight_decay": 0.0001}
            for m_key in ("graphsage", "gat"):
                m_cfg = cfgs.get(m_key, {})
                if m_cfg:
                    for p_name, b_val in gnn_base.items():
                        if p_name in m_cfg:
                            hp_rows.append({
                                "Model": MODEL_DISPLAY_NAMES[m_key],
                                "Family": "GNN",
                                "Hyperparameter": p_name,
                                "Baseline": float(b_val),
                                "Optuna Tuned": float(m_cfg[p_name]),
                            })

            if hp_rows:
                hp_df = pd.DataFrame(hp_rows)
                search_bounds = {
                    "n_estimators": (50.0, 500.0),
                    "max_depth": (3.0, 32.0),
                    "min_samples_split": (2.0, 50.0),
                    "learning_rate": (0.01, 0.3),
                    "subsample": (0.6, 1.0),
                    "colsample_bytree": (0.6, 1.0),
                    "min_child_weight": (1.0, 10.0),
                    "hidden_dim": (32.0, 128.0),
                    "num_layers": (1.0, 3.0),
                    "dropout": (0.1, 0.5),
                    "lr": (0.0003, 0.005),
                    "weight_decay": (0.00001, 0.01),
                }

                tuned_models_list = hp_df["Model"].unique().tolist()
                chosen_hp_model = st.selectbox(
                    "Select Optuna-Tuned Model to Inspect",
                    tuned_models_list,
                )
                sub_hp = hp_df[hp_df["Model"] == chosen_hp_model].reset_index(drop=True)

                # Clean KPI metric cards (max 3 per row so small values never truncate)
                cols_per_row = 3
                for start in range(0, len(sub_hp), cols_per_row):
                    row_slice = sub_hp.iloc[start : start + cols_per_row].reset_index(drop=True)
                    m_cols = st.columns(cols_per_row)
                    for idx, row in row_slice.iterrows():
                        b_v, t_v = row["Baseline"], row["Optuna Tuned"]
                        diff = t_v - b_v
                        val_str = f"{t_v:.5g}"
                        delta_str = f"{diff:+.5g} (was {b_v:.5g})"
                        m_cols[idx].metric(row["Hyperparameter"], val_str, delta=delta_str)

                # Normalized [0, 1] Radar chart over each hyperparameter's search range
                cats = sub_hp["Hyperparameter"].tolist()
                base_norm, tuned_norm = [], []
                for _, row in sub_hp.iterrows():
                    lo, hi = search_bounds.get(row["Hyperparameter"], (0.0, max(row["Baseline"], row["Optuna Tuned"], 1.0)))
                    span = max(hi - lo, 1e-12)
                    base_norm.append(float(np.clip((row["Baseline"] - lo) / span, 0.0, 1.0)))
                    tuned_norm.append(float(np.clip((row["Optuna Tuned"] - lo) / span, 0.0, 1.0)))

                cats_closed = cats + [cats[0]]
                base_closed = base_norm + [base_norm[0]]
                tuned_closed = tuned_norm + [tuned_norm[0]]
                base_raw_closed = sub_hp["Baseline"].tolist() + [sub_hp["Baseline"].iloc[0]]
                tuned_raw_closed = sub_hp["Optuna Tuned"].tolist() + [sub_hp["Optuna Tuned"].iloc[0]]

                fig_radar = go.Figure()
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=base_closed,
                        theta=cats_closed,
                        fill="toself",
                        name="Baseline",
                        line={"color": "#94A3B8", "width": 2, "dash": "dash"},
                        fillcolor="rgba(148, 163, 184, 0.2)",
                        customdata=base_raw_closed,
                        hovertemplate="%{theta}<br>Baseline: %{customdata:.4g}<extra></extra>",
                    )
                )
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=tuned_closed,
                        theta=cats_closed,
                        fill="toself",
                        name="Optuna Tuned",
                        line={"color": "#2563EB", "width": 3},
                        fillcolor="rgba(37, 99, 235, 0.22)",
                        customdata=tuned_raw_closed,
                        hovertemplate="%{theta}<br>Optuna Tuned: %{customdata:.4g}<extra></extra>",
                    )
                )
                fig_radar.update_layout(
                    polar={
                        "radialaxis": {"visible": True, "range": [0, 1], "tickvals": [0, 0.5, 1], "ticktext": ["Min", "Mid", "Max"]},
                        "bgcolor": "white",
                    },
                    paper_bgcolor="white",
                    font={"color": "#111827"},
                    title=f"{chosen_hp_model} — Hyperparameter Profile (Normalized to Search Range)",
                    height=440,
                    margin={"l": 40, "r": 40, "t": 55, "b": 30},
                )
                st.plotly_chart(fig_radar, use_container_width=True)

                with st.expander("View All Tuned Models Hyperparameter Table"):
                    disp_hp = hp_df[["Model", "Family", "Hyperparameter", "Baseline", "Optuna Tuned"]].copy()
                    disp_hp["Baseline"] = disp_hp["Baseline"].map(lambda v: f"{v:.5g}")
                    disp_hp["Optuna Tuned"] = disp_hp["Optuna Tuned"].map(lambda v: f"{v:.5g}")
                    st.dataframe(disp_hp, use_container_width=True)

            # Non-tuned (baseline) models hyperparameter table
            non_tuned_rows = []
            ml_key_params = {
                "logistic_regression": ["C", "max_iter", "solver", "class_weight"],
                "gaussian_nb": ["var_smoothing"],
                "decision_tree": ["criterion", "max_depth", "min_samples_split", "class_weight"],
            }
            for m_key, param_names in ml_key_params.items():
                if m_key in engine.models and hasattr(engine.models[m_key], "get_params"):
                    p_dict = engine.models[m_key].get_params()
                    for p_name in param_names:
                        if p_name in p_dict:
                            val = p_dict[p_name]
                            val_str = f"{val:.5g}" if isinstance(val, float) else str(val)
                            non_tuned_rows.append({
                                "Model": MODEL_DISPLAY_NAMES[m_key],
                                "Family": "Traditional ML",
                                "Hyperparameter": p_name,
                                "Baseline Value": val_str,
                            })

            gcn_cfg = cfgs.get("gcn", {})
            if gcn_cfg:
                for p_name in ["hidden_dim", "num_layers", "dropout", "lr", "weight_decay"]:
                    if p_name in gcn_cfg:
                        val = gcn_cfg[p_name]
                        val_str = f"{val:.5g}" if isinstance(val, float) else str(val)
                        non_tuned_rows.append({
                            "Model": MODEL_DISPLAY_NAMES["gcn"],
                            "Family": "GNN",
                            "Hyperparameter": p_name,
                            "Baseline Value": val_str,
                        })

            if non_tuned_rows:
                with st.expander("View Non-Tuned (Baseline) Models Hyperparameter Table"):
                    st.dataframe(pd.DataFrame(non_tuned_rows), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: Prediction History
    # ------------------------------------------------------------------
    with tab_history:
        st.subheader("Prediction History")
        hist_df = load_history()
        if hist_df.empty:
            st.info("No predictions recorded yet.")
        else:
            st.dataframe(hist_df, use_container_width=True)
            if st.button("Clear History"):
                st.session_state["pred_history"] = hist_df.iloc[0:0]
                if HISTORY_FILE.exists():
                    HISTORY_FILE.unlink()
                st.rerun()


if __name__ == "__main__":
    main()
