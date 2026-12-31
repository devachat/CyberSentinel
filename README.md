# CyberSentinel — Binary Network Intrusion Detection on CICIDS2017

**CyberSentinel** is an end-to-end network intrusion detection system built on the **CICIDS2017** (`TrafficLabelling`) dataset for binary flow classification (`0 = Normal / Benign`, `1 = Malicious / Attack`). It covers the complete ML/GNN lifecycle: automated dataset ingestion from Hugging Face, full-dataset exploratory data analysis (EDA) with Power BI summary exports, leakage-free cleaning and scaling, host-flow graph construction with cold-start unseen-host handling, training and benchmarking of **eight models** (**five Traditional ML** models and **three Edge-Aware Graph Neural Networks**), targeted **Optuna** hyperparameter optimization, 12-metric evaluation on untouched test data, **Power BI** analytical dashboards, and a **Streamlit** web application for live multi-model comparison and graph visualization.

---

## Table of Contents

1. [How the Project Works (End-to-End Execution)](#1-how-the-project-works-end-to-end-execution)
2. [System Architecture & Colab–Drive–Local Workflow](#2-system-architecture--colabdrivelocal-workflow)
3. [Models Implemented](#3-models-implemented)
4. [Leakage-Free Data Engineering & EDA](#4-leakage-free-data-engineering--eda)
5. [Host-Flow Graph Construction & Unseen-Host Handling](#5-host-flow-graph-construction--unseen-host-handling)
6. [Training, Shortlisting & Optuna Strategy](#6-training-shortlisting--optuna-strategy)
7. [Experimental Results (329,879 Untouched Test Flows)](#7-experimental-results-329879-untouched-test-flows)
8. [Streamlit Application & Power BI Integration](#8-streamlit-application--power-bi-integration)
9. [Repository Structure](#9-repository-structure)
10. [Running Locally & Hosting Online](#10-running-locally--hosting-online)

---

## 1. How the Project Works (End-to-End Execution)

1. **Data Ingestion & Full-Dataset EDA (`notebooks/01_CICIDS2017_EDA.ipynb`):**
   - Downloads `GeneratedLabelledFlows.zip` (`TrafficLabelling` CSVs) from Hugging Face (`bencorn/CICIDS2017`) into Google Drive.
   - Loads each daily CSV, normalizes headers, downcasts `float64 → float32` and `int64 → int32` to stay within Colab RAM, replaces `±inf` with `NaN`, drops incomplete/duplicate rows and constant/duplicate columns, and encodes `Label` as `0 = Normal / Benign` and `1 = Malicious / Attack`.
   - Computes full-dataset EDA summaries (`eda_per_file_stats.csv`, `eda_attack_distribution.csv`, `eda_top_correlations.csv`, `eda_protocol_ports.csv`) and saves `cicids2017_cleaned_binary.parquet` to Drive.

2. **Leakage-Free Splitting & Scaling (`src/preprocessing.py`):**
   - `CICIDS2017_Colab_Training.ipynb` loads the cleaned parquet and splits it into **70% Train / 15% Validation / 15% Test** (stratified).
   - `FlowPreprocessor` fits `SimpleImputer(strategy="median")` + `StandardScaler()` **exclusively on the training split** (excluding IP/port/timestamp identifiers) and persists `preprocessor.joblib` and `feature_schema.json`.

3. **Host-Flow Graph Construction (`src/graph_builder.py`):**
   - `HostGraphContext.build_from_train()` builds a directed host graph from training flows only: unique IPs are nodes (with label-free degree and mean incoming/outgoing flow statistics), and standardized flows are edge features (`graph_context.pt`).
   - Validation, test, and live query flows are attached onto this historical graph via `build_query_graph()`, which assigns cold-start zero embeddings (`known_host_flag = 0.0`) to any unseen IP.

4. **Training, Shortlisting & Optuna Tuning (`src/pipeline.py`, `src/models_ml.py`, `src/models_gnn.py`):**
   - Runs a `25,000`-flow pilot first, then trains baseline versions of all 8 models on the full training set (skipping already-saved models when `force_retrain=False`).
   - GNNs train on 100% of training edges per epoch using `65,536`-edge mini-batches (`_iter_edge_minibatches`) with `BCEWithLogitsLoss(pos_weight)` and early stopping.
   - Ranks all 8 models on validation `0.5 * F1 + 0.5 * PR-AUC`, shortlists the **top 2 Traditional ML + top 2 GNN** models, tunes only those 4 with **Optuna**, and evaluates all 8 final models on the untouched test set (`artifacts/evaluation_results.csv`).

5. **Live Inference & Visualization (`src/inference.py`, `app.py`, `powerbi/Report.pbix`):**
   - `NIDSInferenceEngine` loads all persisted artifacts (`preprocessor.joblib`, `graph_context.pt`, `.joblib`, `.json`, `.pt`).
   - When a user picks or edits a flow in Streamlit and clicks **Predict & Compare All 8 Models**, `engine.compare_all()` transforms the flow, runs all 5 ML models + 3 GNNs, compares the consensus prediction against the real dataset label, renders per-model attack probabilities and an interactive host-connection graph, and embeds the Power BI report PDF from Google Drive.

---

## 2. System Architecture & Colab–Drive–Local Workflow

Heavy dataset processing and model training run on **Google Colab (T4 GPU)** with **Google Drive** acting as persistent storage, while the trained artifacts are served locally or in the cloud via **Streamlit** and **Power BI**. Both Colab and Streamlit import from the shared `src/` package to guarantee identical preprocessing and graph construction (zero train–serve skew).

```mermaid
flowchart LR
    HF["Hugging Face (bencorn/CICIDS2017)"] -->|"GeneratedLabelledFlows.zip"| GD_RAW["Google Drive: TrafficLabelling CSVs"]
    GD_RAW --> EDA["Colab: 01_CICIDS2017_EDA.ipynb"]
    EDA -->|"Cleaned dataset"| GD_PROC["Google Drive: cicids2017_cleaned_binary.parquet"]
    EDA -->|"Summary CSVs"| GD_ART["Google Drive: artifacts/"]
    GD_PROC --> TRAIN["Colab T4 GPU: CICIDS2017_Colab_Training.ipynb + src/"]
    TRAIN -->|"Models, Scaler, Graph Context, Metrics"| GD_ART
    GD_ART -->|"Download artifacts/"| ST["Streamlit App (app.py + src/inference.py)"]
    GD_ART -->|"evaluation_results.csv + eda_*.csv"| PBI["Power BI Desktop (powerbi/Report.pbix)"]
    PBI -->|"Export PDF to Google Drive"| ST
```

### Google Drive Directory Layout (During Colab Execution)

```text
My Drive/CICIDS2017_NIDS/
├── project/                  # Uploaded src/ and notebooks/ from cybersentinel
├── TrafficLabelling/         # Raw CICIDS2017 flow CSVs downloaded in Colab
├── processed/                # Cleaned binary parquet exported by 01_CICIDS2017_EDA.ipynb
├── artifacts_pilot/          # 25,000-flow pilot verification artifacts
└── artifacts/                # Final 8 models, preprocessor, schema, graph context, metrics CSVs
```

---

## 3. Models Implemented

| Family | Model | Persistence Format | Key Characteristics |
| :--- | :--- | :--- | :--- |
| Traditional ML | Logistic Regression | Joblib (`.joblib`) | Linear baseline (`class_weight="balanced"`, `max_iter=1000`) |
| Traditional ML | Gaussian Naive Bayes | Joblib (`.joblib`) | Probabilistic baseline (`var_smoothing`) |
| Traditional ML | Decision Tree | Joblib (`.joblib`) | Non-linear rule-based tree (`class_weight="balanced"`) |
| Traditional ML | Random Forest | Joblib (`.joblib`) | Bagged tree ensemble (`class_weight="balanced"`) |
| Traditional ML | XGBoost | Native JSON (`.json`) | Histogram gradient boosting (`scale_pos_weight`, early stopping) |
| GNN | Graph Convolutional Network (GCN) | PyTorch `state_dict` (`.pt`) | Degree-normalized edge-aware message passing |
| GNN | GraphSAGE | PyTorch `state_dict` (`.pt`) | Inductive mean-aggregation of neighbor + edge embeddings |
| GNN | Graph Attention Network (GAT) | PyTorch `state_dict` (`.pt`) | Multi-head attention over `(src, dst, edge)` representations |

---

## 4. Leakage-Free Data Engineering & EDA

Raw CICIDS2017 `TrafficLabelling` CSVs contain whitespace-padded headers, `±inf` values (e.g., `Flow Bytes/s` when duration is zero), `NaN` rows, exact duplicates, and identical columns (e.g., `Fwd Header Length.1`).

```mermaid
flowchart TD
    A["Load 8 Daily CSVs (float32 / int32 downcast per file)"] --> B["Strip Column Whitespace & Normalize IPs"]
    B --> C["Replace +-inf with NaN & Drop Incomplete Rows"]
    C --> D["Drop Exact Duplicate Rows (Pre-Split)"]
    D --> E["Drop Zero-Variance & Duplicate Columns"]
    E --> F["Stratified Split: 70% Train / 15% Val / 15% Test"]
    F --> G["Fit SimpleImputer + StandardScaler ONLY on Train"]
    G --> H["Transform Train, Val, Test & Save preprocessor.joblib"]
```

- **Identifier Exclusion for Tabular ML:** `Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Destination Port`, `Protocol`, and `Timestamp` are excluded from ML feature matrices so models learn behavioral flow signatures rather than memorizing testbed IPs.
- **Full-Dataset EDA:** `01_CICIDS2017_EDA.ipynb` computes per-file counts, attack-family distributions, column-by-column target correlations, skewness, and protocol/port breakdowns across 100% of the cleaned dataset without exceeding free Colab's 12.7 GB RAM.

### Role of `01_CICIDS2017_EDA.ipynb` vs. `src/preprocessing.py`

| Step | `01_CICIDS2017_EDA.ipynb` (Notebook) | `src/preprocessing.py` (Python Module) |
| :--- | :--- | :--- |
| Basic cleaning (read CSVs, remove `inf`/`NaN`/duplicates, set `0`/`1` label) | **Yes** | **Yes** *(backup only)* |
| Charts & Power BI EDA CSVs (`eda_*.csv`) | **Yes** *(only here)* | No |
| Split data (`70/15/15`) & Scale (`StandardScaler` on Train only) | No | **Yes** *(only here)* |

- **No Double Cleaning:** When `cicids2017_cleaned_binary.parquet` (from the EDA notebook) exists on Drive, `CICIDS2017_Colab_Training.ipynb` **skips** `load_cicids2017()` and loads the clean parquet directly. The cleaning logic inside `src/preprocessing.py` only runs as a fallback if someone skips the EDA notebook and starts from raw CSVs.

---

## 5. Host-Flow Graph Construction & Unseen-Host Handling

While Traditional ML models classify each flow independently, the three GNNs operate on a **host-flow graph** built by `src/graph_builder.py`:

```mermaid
flowchart LR
    TR["Training Flows Only"] --> CTX["HostGraphContext (graph_context.pt)"]
    CTX -->|"Nodes = Unique IPs (deg + mean flow stats)"| NX["Known Host Embeddings (known_flag = 1.0)"]
    CTX -->|"Up to 50,000 representative edges"| HE["Historical Graph Edges"]
    Q["Query / Live Flows"] -->|"Attach new edges"|QG["Combined Query Graph"]
    NX --> QG
    HE --> QG
    UN["Unseen IP Address"] -->|"Cold-start zero vector (known_flag = 0.0)"| QG
    QG --> GNN["FlowGNN (GCN / GraphSAGE / GAT)"]
    GNN --> OUT["Attack Probability + unseen_src_mask / unseen_dst_mask"]
```

- **Zero Label Leakage:** Host node features (`log1p(out_deg)`, `log1p(in_deg)`, degree ratio, `known_host_flag`, mean outgoing/incoming standardized edge features) are computed exclusively from training flows.
- **Mini-Batch GPU Training & Chunked Inference:** `_iter_edge_minibatches(batch_size=65_536)` iterates over 100% of training edges each epoch in GPU-safe batches, and `predict_gnn_proba(chunk_size=100_000)` evaluates 100% of validation/test edges in chunks.
- **Unseen Hosts:** Any IP not seen during training receives a cold-start zero node embedding (`known_host_flag = 0.0`) and is explicitly flagged in inference outputs.

### GNN Architectures: How They Work & Supporting Research Papers

All three GNNs in `src/models_gnn.py` share the unified `FlowGNN` backbone: node and edge encoders project `node_x` and `edge_attr` into `hidden_dim`, `num_layers` residual message-passing layers update host embeddings, and an **edge-classification MLP head** concatenates `[h_src, h_dst, target_e]` to predict whether each flow edge is Normal (`0`) or Malicious (`1`) using `BCEWithLogitsLoss(pos_weight)`.

1. **Graph Convolutional Network (GCN — `EdgeGCNLayer`)**
   - **Supporting Paper:** Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks*. ICLR 2017 ([arXiv:1609.02907](https://arxiv.org/abs/1609.02907)).
   - **What It Is:** A localized first-order approximation of spectral graph convolutions that smooths node representations across graph neighborhoods.
   - **How It Works Here:** Each host aggregates bidirectional messages from connected hosts and their flow edge features (`ReLU(W_n h_u + W_e e_{uv})`), weighted by symmetric degree normalization (`1 / sqrt(d_u * d_v)`), combined with a learned self-projection (`W_self h_v`), `LayerNorm`, `ReLU`, and `Dropout`.

2. **GraphSAGE (`EdgeGraphSAGELayer`)**
   - **Supporting Papers:**
     - Hamilton, W. L., Ying, R., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs*. NeurIPS 2017 ([arXiv:1706.02216](https://arxiv.org/abs/1706.02216)).
     - Lo, W. W., Layeghy, S., Sarhan, M., Gallagher, M., & Portmann, M. (2022). *E-GraphSAGE: A Graph Neural Network based Intrusion Detection System for IoT*. IEEE/IFIP NOMS 2022 ([arXiv:2103.16329](https://arxiv.org/abs/2103.16329)).
   - **What It Is:** An **inductive** GNN framework that learns neighbor-aggregation functions instead of fixed per-node embeddings, extended by **E-GraphSAGE** specifically for flow-based network intrusion detection using edge attributes.
   - **How It Works Here:** Computes the element-wise **mean** of neighbor + edge messages (`ReLU(W_n h_u + W_e e_{uv})`) and concatenates it with the host's own representation `[h_v || agg]` before projecting through `W_update`, `LayerNorm`, `ReLU`, and `Dropout`. Because aggregation is inductive, it generalizes cleanly to new/unseen hosts at inference time.

3. **Graph Attention Network (GAT — `EdgeGATLayer`)**
   - **Supporting Paper:** Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). *Graph Attention Networks*. ICLR 2018 ([arXiv:1710.10903](https://arxiv.org/abs/1710.10903)).
   - **What It Is:** An attention-based GNN that replaces fixed degree-based weights with learned, data-dependent **multi-head self-attention** coefficients over neighbors.
   - **How It Works Here:** Across `heads=4` parallel attention heads, each edge computes an attention score from `[W_n h_src || W_n h_dst || W_e e_{uv}]` using `LeakyReLU`, normalizes scores per destination node via `_scatter_softmax`, and aggregates weighted neighbor embeddings—allowing the model to focus on the most suspicious flows while down-weighting benign background traffic.

---

## 6. Training, Shortlisting & Optuna Strategy

```mermaid
flowchart TD
    P["Step 1: Pilot Experiment (25,000 stratified flows)"] --> B["Step 2: Train Baselines for All 8 Models (Skip Cached)"]
    B --> V["Step 3: Score All 8 on Validation (0.5 * F1 + 0.5 * PR-AUC)"]
    V --> S["Step 4: Shortlist Top 2 Traditional ML + Top 2 GNN"]
    S --> O["Step 5: Optuna TPE Hyperparameter Tuning on Shortlisted 4"]
    O --> E["Step 6: Final Evaluation of All 8 Models on Untouched Test Set"]
    E --> X["Export evaluation_results.csv, model_configs.json & sample_flows.csv"]
```

---

## 7. Experimental Results (329,879 Untouched Test Flows)

Actual experimental results from `artifacts/evaluation_results.csv` (`279,405` Normal + `50,474` Malicious test flows):

| Model | Family | Tuned | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | FNR | Latency (ms/flow) | Size (KB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GraphSAGE | GNN | True | 0.9996 | 0.9976 | 1.0000 | 0.9988 | 1.0000 | 1.0000 | 0.0004 | 0.0000 | 0.0155 | 556.6 |
| GAT | GNN | True | 0.9996 | 0.9975 | 1.0000 | 0.9988 | 1.0000 | 1.0000 | 0.0005 | 0.0000 | 0.0116 | 152.6 |
| GCN | GNN | False | 0.9996 | 0.9973 | 1.0000 | 0.9987 | 1.0000 | 1.0000 | 0.0005 | 0.0000 | 0.0117 | 203.6 |
| XGBoost | Traditional ML | True | 0.9992 | 0.9954 | 0.9991 | 0.9973 | 1.0000 | 1.0000 | 0.0008 | 0.0009 | 0.0020 | 2375.5 |
| Decision Tree | Traditional ML | False | 0.9990 | 0.9949 | 0.9989 | 0.9969 | 0.9996 | 0.9988 | 0.0009 | 0.0011 | 0.0002 | 89.0 |
| Random Forest | Traditional ML | True | 0.9989 | 0.9956 | 0.9971 | 0.9964 | 1.0000 | 0.9999 | 0.0008 | 0.0029 | 0.0131 | 24624.9 |
| Logistic Regression | Traditional ML | False | 0.9447 | 0.7453 | 0.9706 | 0.8431 | 0.9924 | 0.9689 | 0.0599 | 0.0294 | 0.0004 | 1.3 |
| Gaussian Naive Bayes | Traditional ML | False | 0.3217 | 0.1832 | 0.9932 | 0.3094 | 0.6311 | 0.1971 | 0.7997 | 0.0068 | 0.0012 | 2.7 |

```mermaid
xychart-beta
    title "Test F1-Score Across All 8 Models"
    x-axis ["LogReg", "GaussNB", "DecTree", "RandFor", "XGBoost", "GCN", "GraphSAGE", "GAT"]
    y-axis "F1-Score" 0 --> 1.05
    bar [0.8431, 0.3094, 0.9969, 0.9964, 0.9973, 0.9987, 0.9988, 0.9988]
```

### Key Observations
- **Tree Ensembles & GNNs vs. Linear/Naive Models:** Non-linear models (Decision Tree, Random Forest, XGBoost, GCN, GraphSAGE, GAT) achieve >99.6% F1, whereas Gaussian Naive Bayes (`0.3094` F1) and Logistic Regression (`0.8431` F1) struggle with correlated, multi-modal flow distributions.
- **Latency vs. Accuracy Trade-off:** **XGBoost** (`0.9973` F1) runs ~7.5x faster at inference (`0.0020 ms/flow`) than **GraphSAGE** (`0.9988` F1, `0.0155 ms/flow`).
- **Graph Topology Note:** On a stratified random split of CICIDS2017, GNNs benefit from recurring testbed attacker/victim host IPs (`0` false negatives). Under unseen-attacker splits, GNNs fall back to edge flow features and cold-start embeddings.

---

## 8. Streamlit Application & Power BI Integration

### Streamlit (`app.py`)
- **Dataset & Prediction:** Browse sample test records, edit any flow features, run **Predict & Compare All 8 Models** simultaneously, verify predictions against the real dataset label, inspect per-model attack probabilities, and visualize host connections as an interactive Plotly/NetworkX graph.
- **Evaluation & Power BI:** Displays top-level KPI cards, embeds the exported Power BI report PDF via Google Drive, and provides an expandable raw metrics table.
- **History:** Logs predictions with timestamps, consensus votes, attack probabilities, and unseen-host flags.

### Power BI (`powerbi/Report.pbix`)
Built from `artifacts/evaluation_results.csv` and the four `artifacts/eda_*.csv` summaries (`eda_per_file_stats.csv`, `eda_attack_distribution.csv`, `eda_top_correlations.csv`, `eda_protocol_ports.csv`) across two pages: **Dataset EDA** and **Model Evaluation**.

---

## 9. Repository Structure

```text
cybersentinel/
├── .streamlit/
│   └── config.toml                         # Clean light theme configuration
├── artifacts/                              # Trained models, preprocessor, schema, graph context, metrics CSVs
├── notebooks/
│   ├── 01_CICIDS2017_EDA.ipynb             # Full-dataset Colab EDA & Power BI CSV export
│   └── CICIDS2017_Colab_Training.ipynb     # Pilot + full Colab GPU training & Optuna tuning
├── powerbi/
│   └── Report.pbix                         # Power BI Desktop report
├── src/
│   ├── config.py                           # Paths, model registry, artifact filenames, split ratios
│   ├── preprocessing.py                    # Leakage-free cleaning, splitting, scaling & schema export
│   ├── graph_builder.py                    # HostGraphContext & unseen-host cold-start handling
│   ├── models_ml.py                        # 5 Traditional ML models + Optuna tuning + Joblib/JSON I/O
│   ├── models_gnn.py                       # Pure-PyTorch GCN, GraphSAGE, GAT + mini-batching + Optuna
│   ├── evaluation.py                       # 12 evaluation metrics + Power BI CSV export
│   ├── pipeline.py                         # End-to-end training, shortlisting & test evaluation
│   └── inference.py                        # Unified inference engine for Streamlit
├── tests/
│   └── test_pipeline.py                    # End-to-end synthetic pilot verification suite
├── app.py                                  # Integrated Streamlit web application
├── md.md                                   # Detailed interview preparation & Q&A guide
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Excludes caches, raw datasets, secrets & runtime logs
└── README.md                               # Project documentation
```

---

## 10. Running Locally & Hosting Online

### Run Locally
```powershell
pip install -r requirements.txt
python -m pytest -v
python -m streamlit run app.py
```

### Host Online (Free)
- **Hugging Face Spaces (Recommended, 16 GB free RAM):** Create a new Space with **Streamlit** SDK and push this repository (including `artifacts/`, ~49.5 MB total).
- **Streamlit Community Cloud:** Push this repository to GitHub, sign in at `share.streamlit.io`, select `app.py`, and deploy.
