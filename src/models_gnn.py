"""Edge-aware Graph Neural Networks (GCN, GraphSAGE, GAT) in pure PyTorch."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score

from src.config import ARTIFACTS_DIR, MODEL_ARTIFACT_FILES, RANDOM_SEED
from src.graph_builder import GraphData

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _scatter_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable segment softmax grouped by destination node."""
    # scores: [E, H], dst: [E]
    max_per_node = torch.full((num_nodes, scores.shape[1]), -1e9, device=scores.device, dtype=scores.dtype)
    idx = dst.unsqueeze(1).expand_as(scores)
    max_per_node.scatter_reduce_(0, idx, scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - max_per_node[dst])
    sum_per_node = torch.zeros((num_nodes, scores.shape[1]), device=scores.device, dtype=scores.dtype)
    sum_per_node.index_add_(0, dst, exp_scores)
    return exp_scores / sum_per_node[dst].clamp(min=1e-12)


class EdgeGCNLayer(nn.Module):
    """Degree-normalized edge-aware Graph Convolutional layer."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin_node = nn.Linear(hidden_dim, hidden_dim)
        self.lin_edge = nn.Linear(hidden_dim, hidden_dim)
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor
    ) -> torch.Tensor:
        num_nodes = h.shape[0]
        src, dst = edge_index[0], edge_index[1]

        # Symmetric bidirectional normalization
        all_src = torch.cat([src, dst], dim=0)
        all_dst = torch.cat([dst, src], dim=0)
        all_edge = torch.cat([edge_emb, edge_emb], dim=0)

        deg = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        deg.index_add_(0, all_dst, torch.ones(all_dst.shape[0], device=h.device, dtype=h.dtype))
        deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
        norm_weight = deg_inv_sqrt[all_src] * deg_inv_sqrt[all_dst]

        msg = F.relu(self.lin_node(h[all_src]) + self.lin_edge(all_edge))
        msg = msg * norm_weight.unsqueeze(1)

        agg = torch.zeros_like(h)
        agg.index_add_(0, all_dst, msg)

        out = self.norm(self.lin_self(h) + agg)
        return self.dropout(F.relu(out))


class EdgeGraphSAGELayer(nn.Module):
    """Inductive E-GraphSAGE mean-aggregation layer."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin_node = nn.Linear(hidden_dim, hidden_dim)
        self.lin_edge = nn.Linear(hidden_dim, hidden_dim)
        self.lin_update = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor
    ) -> torch.Tensor:
        num_nodes = h.shape[0]
        src, dst = edge_index[0], edge_index[1]

        all_src = torch.cat([src, dst], dim=0)
        all_dst = torch.cat([dst, src], dim=0)
        all_edge = torch.cat([edge_emb, edge_emb], dim=0)

        msg = F.relu(self.lin_node(h[all_src]) + self.lin_edge(all_edge))
        agg = torch.zeros_like(h)
        agg.index_add_(0, all_dst, msg)

        deg = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        deg.index_add_(0, all_dst, torch.ones(all_dst.shape[0], device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp(min=1.0).unsqueeze(1)

        combined = torch.cat([h, agg], dim=1)
        out = self.norm(self.lin_update(combined))
        return self.dropout(F.relu(out))


class EdgeGATLayer(nn.Module):
    """Multi-head edge-aware Graph Attention layer."""

    def __init__(self, hidden_dim: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.heads = heads
        self.head_dim = hidden_dim // heads

        self.lin_node = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_edge = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.att = nn.Parameter(torch.empty(heads, self.head_dim * 3))
        nn.init.xavier_uniform_(self.att)

        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor
    ) -> torch.Tensor:
        num_nodes = h.shape[0]
        src, dst = edge_index[0], edge_index[1]

        all_src = torch.cat([src, dst], dim=0)
        all_dst = torch.cat([dst, src], dim=0)
        all_edge = torch.cat([edge_emb, edge_emb], dim=0)

        h_proj = self.lin_node(h).view(num_nodes, self.heads, self.head_dim)
        e_proj = self.lin_edge(all_edge).view(-1, self.heads, self.head_dim)

        cat = torch.cat([h_proj[all_src], h_proj[all_dst], e_proj], dim=-1)  # [2E, H, 3*D_h]
        scores = F.leaky_relu((cat * self.att.unsqueeze(0)).sum(dim=-1), negative_slope=0.2)
        alpha = _scatter_softmax(scores, all_dst, num_nodes)
        alpha = self.dropout(alpha)

        weighted = h_proj[all_src] * alpha.unsqueeze(-1)
        agg = torch.zeros((num_nodes, self.heads, self.head_dim), device=h.device, dtype=h.dtype)
        agg.index_add_(0, all_dst, weighted)
        agg = agg.reshape(num_nodes, self.heads * self.head_dim)

        out = self.norm(self.lin_self(h) + agg)
        return self.dropout(F.elu(out))


class FlowGNN(nn.Module):
    """Unified edge-classification GNN supporting GCN, GraphSAGE, and GAT backbones."""

    def __init__(
        self,
        arch: str,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.heads = heads

        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        layers: list[nn.Module] = []
        for _ in range(num_layers):
            if arch == "gcn":
                layers.append(EdgeGCNLayer(hidden_dim, dropout=dropout))
            elif arch == "graphsage":
                layers.append(EdgeGraphSAGELayer(hidden_dim, dropout=dropout))
            elif arch == "gat":
                layers.append(EdgeGATLayer(hidden_dim, heads=heads, dropout=dropout))
            else:
                raise ValueError(f"Unknown GNN architecture: {arch}")
        self.convs = nn.ModuleList(layers)

        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, graph: GraphData, target_idx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.node_enc(graph.node_x)
        e = self.edge_enc(graph.edge_attr)

        for conv in self.convs:
            h = h + conv(h, graph.edge_index, e)

        if target_idx is None:
            target_edges = graph.edge_index[:, graph.target_edge_mask]
            target_e = e[graph.target_edge_mask]
        else:
            target_edges = graph.edge_index[:, target_idx]
            target_e = e[target_idx]

        h_src = h[target_edges[0]]
        h_dst = h[target_edges[1]]

        edge_repr = torch.cat([h_src, h_dst, target_e], dim=-1)
        return self.edge_head(edge_repr).squeeze(-1)


def _iter_edge_minibatches(
    graph: GraphData, batch_size: int = 65_536, shuffle: bool = True
):
    """Yield mini-batch GraphData slices over target edges to bound GPU/CPU memory."""
    num_edges = int(graph.edge_index.shape[1])
    if num_edges <= batch_size:
        yield graph
        return

    perm = torch.randperm(num_edges) if shuffle else torch.arange(num_edges)
    for start in range(0, num_edges, batch_size):
        idx = perm[start : start + batch_size]
        yield GraphData(
            node_x=graph.node_x,
            edge_index=graph.edge_index[:, idx],
            edge_attr=graph.edge_attr[idx],
            y=graph.y[idx] if graph.y is not None else None,
            target_edge_mask=graph.target_edge_mask[idx],
        )


def _to_device(graph: GraphData, device: torch.device) -> GraphData:
    return GraphData(
        node_x=graph.node_x.to(device),
        edge_index=graph.edge_index.to(device),
        edge_attr=graph.edge_attr.to(device),
        y=graph.y.to(device) if graph.y is not None else None,
        target_edge_mask=graph.target_edge_mask.to(device),
        unseen_src_mask=graph.unseen_src_mask,
        unseen_dst_mask=graph.unseen_dst_mask,
    )


def save_gnn_model(
    model: FlowGNN, model_name: str, artifacts_dir: Path | str = ARTIFACTS_DIR
) -> Path:
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / MODEL_ARTIFACT_FILES[model_name]
    torch.save(model.state_dict(), path)
    return path


def load_gnn_model(
    model_name: str,
    config: dict[str, Any],
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    device: str | torch.device = "cpu",
) -> FlowGNN:
    model = FlowGNN(
        arch=config["arch"],
        node_dim=config["node_dim"],
        edge_dim=config["edge_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        heads=config.get("heads", 4),
    )
    path = Path(artifacts_dir) / MODEL_ARTIFACT_FILES[model_name]
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def train_gnn_model(
    model_name: str,
    train_graph: GraphData,
    val_graph: GraphData,
    params: dict[str, Any] | None = None,
    epochs: int = 40,
    patience: int = 8,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    force_retrain: bool = False,
    existing_config: dict[str, Any] | None = None,
) -> tuple[FlowGNN, float, dict[str, Any]]:
    """Train a GNN with early stopping on validation PR-AUC+F1, or reload cached weights."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(artifacts_dir)
    artifact_path = out_dir / MODEL_ARTIFACT_FILES[model_name]

    if artifact_path.exists() and not force_retrain and existing_config is not None:
        model = load_gnn_model(model_name, existing_config, out_dir, device="cpu")
        return model, 0.0, existing_config

    torch.manual_seed(RANDOM_SEED)
    p = dict(params or {})
    hidden_dim = int(p.get("hidden_dim", 64))
    num_layers = int(p.get("num_layers", 2))
    dropout = float(p.get("dropout", 0.2))
    heads = int(p.get("heads", 4))
    lr = float(p.get("lr", 1e-3))
    weight_decay = float(p.get("weight_decay", 1e-4))

    if model_name == "gat" and hidden_dim % heads != 0:
        hidden_dim = (hidden_dim // heads) * heads or heads

    model = FlowGNN(
        arch=model_name,
        node_dim=int(train_graph.node_x.shape[1]),
        edge_dim=int(train_graph.edge_attr.shape[1]),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        heads=heads,
    ).to(device)

    assert train_graph.y is not None and val_graph.y is not None
    pos_count = max(int((train_graph.y == 1).sum().item()), 1)
    neg_count = max(int((train_graph.y == 0).sum().item()), 1)
    pos_weight = torch.tensor([neg_count / pos_count], device=device, dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    y_val_np = val_graph.y.detach().cpu().numpy()

    t0 = time.perf_counter()
    for _epoch in range(epochs):
        model.train()
        for mb in _iter_edge_minibatches(train_graph, batch_size=65_536, shuffle=True):
            mb_dev = _to_device(mb, device)
            assert mb_dev.y is not None
            optimizer.zero_grad()
            logits = model(mb_dev)
            loss = criterion(logits, mb_dev.y.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        val_probs = predict_gnn_proba(model, val_graph, device=str(device))
        val_preds = (val_probs >= 0.5).astype(int)
        f1 = f1_score(y_val_np, val_preds, zero_division=0)
        pr_auc = average_precision_score(y_val_np, val_probs)
        score = 0.5 * f1 + 0.5 * pr_auc

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.cpu()
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    config = {
        "arch": model_name,
        "node_dim": int(train_graph.node_x.shape[1]),
        "edge_dim": int(train_graph.edge_attr.shape[1]),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "heads": heads,
        "lr": lr,
        "weight_decay": weight_decay,
    }
    save_gnn_model(model, model_name, out_dir)
    return model, train_time, config


@torch.no_grad()
def predict_gnn_proba(
    model: FlowGNN, graph: GraphData, device: str = "cpu", chunk_size: int = 100_000
) -> np.ndarray:
    """Predict attack probability for target_edge_mask edges in graph (chunked for large graphs)."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    target_indices = torch.nonzero(graph.target_edge_mask, as_tuple=False).squeeze(-1)
    if graph.edge_index.shape[1] <= chunk_size + 50_000:
        g_dev = _to_device(graph, dev)
        logits = model(g_dev)
        return np.asarray(torch.sigmoid(logits).cpu().numpy(), dtype=np.float32)

    hist_mask = ~graph.target_edge_mask
    hist_edges = graph.edge_index[:, hist_mask]
    hist_attr = graph.edge_attr[hist_mask]

    probs_list: list[np.ndarray] = []
    for start in range(0, len(target_indices), chunk_size):
        q_idx = target_indices[start : start + chunk_size]
        q_edges = graph.edge_index[:, q_idx]
        q_attr = graph.edge_attr[q_idx]
        sub_mask = torch.cat(
            [
                torch.zeros(hist_edges.shape[1], dtype=torch.bool),
                torch.ones(len(q_idx), dtype=torch.bool),
            ]
        )
        sub_g = _to_device(
            GraphData(
                node_x=graph.node_x,
                edge_index=torch.cat([hist_edges, q_edges], dim=1),
                edge_attr=torch.cat([hist_attr, q_attr], dim=0),
                y=None,
                target_edge_mask=sub_mask,
            ),
            dev,
        )
        logits = model(sub_g)
        probs_list.append(torch.sigmoid(logits).cpu().numpy())

    return np.asarray(np.concatenate(probs_list), dtype=np.float32)


def tune_gnn_model_optuna(
    model_name: str,
    train_graph: GraphData,
    val_graph: GraphData,
    n_trials: int = 10,
    epochs: int = 25,
    patience: int = 6,
    timeout: int | None = 300,
) -> tuple[dict[str, Any], float]:
    """Run targeted Optuna hyperparameter search on a shortlisted GNN model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert train_graph.y is not None and val_graph.y is not None

    pos_count = max(int((train_graph.y == 1).sum().item()), 1)
    neg_count = max(int((train_graph.y == 0).sum().item()), 1)
    pos_weight = torch.tensor([neg_count / pos_count], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    y_val_np = val_graph.y.detach().cpu().numpy()

    def objective(trial: optuna.Trial) -> float:
        torch.manual_seed(RANDOM_SEED)
        heads = trial.suggest_categorical("heads", [2, 4]) if model_name == "gat" else 4
        hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
        num_layers = trial.suggest_int("num_layers", 1, 3)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)

        model = FlowGNN(
            arch=model_name,
            node_dim=int(train_graph.node_x.shape[1]),
            edge_dim=int(train_graph.edge_attr.shape[1]),
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            heads=heads,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_val = -1.0
        no_imp = 0
        for ep in range(epochs):
            model.train()
            for mb in _iter_edge_minibatches(train_graph, batch_size=65_536, shuffle=True):
                mb_dev = _to_device(mb, device)
                assert mb_dev.y is not None
                optimizer.zero_grad()
                loss = criterion(model(mb_dev), mb_dev.y.float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            probs = predict_gnn_proba(model, val_graph, device=str(device))
            preds = (probs >= 0.5).astype(int)
            score = 0.5 * f1_score(y_val_np, preds, zero_division=0) + 0.5 * average_precision_score(
                y_val_np, probs
            )
            trial.report(score, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
            if score > best_val:
                best_val = score
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return best_val

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study.best_params, float(study.best_value)
