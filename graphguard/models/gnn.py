"""Optional PyTorch Geometric node classifiers; training loss is restricted to train nodes."""
from __future__ import annotations
import numpy as np

try:
    import torch
    from torch import nn
    from torch_geometric.nn import GCNConv, SAGEConv, GATConv
except (ImportError, OSError) as exc:  # PyTorch may also fail to load native DLLs on some machines
    torch = None
    _IMPORT_ERROR = exc


def pyg_available() -> bool:
    return torch is not None


def _require_pyg():
    if not pyg_available():
        raise RuntimeError("GNN models require PyTorch and PyTorch Geometric. Install project dependencies with `pip install -e .`.") from _IMPORT_ERROR


def _model_class(kind: str):
    _require_pyg()
    class GNN(nn.Module):
        def __init__(self, in_channels, hidden=64, dropout=.35):
            super().__init__()
            if kind == "GCN":
                self.layers = nn.ModuleList([GCNConv(in_channels, hidden), GCNConv(hidden, hidden)])
            elif kind == "GraphSAGE":
                self.layers = nn.ModuleList([SAGEConv(in_channels, hidden), SAGEConv(hidden, hidden)])
            elif kind == "GAT":
                self.layers = nn.ModuleList([GATConv(in_channels, hidden // 4, heads=4, dropout=dropout),
                                             GATConv(hidden, hidden, heads=1, concat=False, dropout=dropout)])
            else:
                raise ValueError(f"Unknown GNN kind: {kind}")
            self.head = nn.Linear(hidden, 1)
            self.dropout = dropout
        def forward(self, x, edge_index):
            for layer in self.layers:
                x = layer(x, edge_index)
                x = torch.relu(x)
                x = torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
            return self.head(x).squeeze(-1)
    return GNN


def fit_gnn(kind, x, edge_index, y, train_idx, val_idx, seed=42, epochs=120, patience=18):
    _require_pyg()
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
    edges = torch.tensor(np.asarray(edge_index), dtype=torch.long, device=device)
    labels = torch.tensor(np.asarray(y), dtype=torch.float32, device=device)
    train = torch.tensor(np.asarray(train_idx), dtype=torch.long, device=device)
    val = torch.tensor(np.asarray(val_idx), dtype=torch.long, device=device)
    model = _model_class(kind)(features.shape[1]).to(device)
    pos = labels[train].sum().clamp(min=1)
    neg = torch.tensor(float(len(train)), device=device) - pos
    criterion = nn.BCEWithLogitsLoss(pos_weight=(neg / pos).clamp(max=50))
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=1e-4)
    best, best_state, stale = float("inf"), None, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = criterion(model(features, edges)[train], labels[train]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(features, edges)[val], labels[val])) if len(val) else float(loss)
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience: break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(features, edges)).cpu().numpy()
    return model, probs, {"validation_loss": best, "device": str(device)}
