"""Causal-time entity graph construction with past-to-future edges only."""
from __future__ import annotations
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from .data import ENTITY_COLUMNS, parse_time


def build_temporal_edges(frame: pd.DataFrame, time_column: str | None = None,
                         relation_columns=ENTITY_COLUMNS, max_neighbors: int = 5,
                         lookback_days: int = 90) -> np.ndarray:
    """Return [2, E] indices (past node -> current node), never using target labels."""
    if max_neighbors < 1 or lookback_days < 1:
        raise ValueError("max_neighbors and lookback_days must be positive")
    rels = [c for c in relation_columns if c in frame]
    if not rels:
        return np.empty((2, 0), dtype=np.int64)
    if time_column and time_column in frame:
        times = parse_time(frame[time_column], time_column).astype("int64").to_numpy()
        order = np.argsort(times, kind="stable")
    else:
        order = np.arange(len(frame))
        times = np.arange(len(frame), dtype=np.int64) * 1_000_000_000
    window_ns = lookback_days * 24 * 3600 * 1_000_000_000
    history = {c: defaultdict(lambda: deque(maxlen=max_neighbors)) for c in rels}
    entity_values = {c: frame[c].to_numpy() for c in rels}
    edges: set[tuple[int, int]] = set()
    for node in order:
        now = int(times[node])
        for col in rels:
            value = entity_values[col][node]
            if pd.isna(value):
                continue
            q = history[col][value]
            while q and now - q[0][1] > window_ns:
                q.popleft()
            for prior, _ in q:
                if prior != node:
                    edges.add((int(prior), int(node)))
        for col in rels:
            value = entity_values[col][node]
            if not pd.isna(value):
                history[col][value].append((int(node), now))
    if not edges:
        return np.empty((2, 0), dtype=np.int64)
    ordered_edges = sorted(edges)
    return np.asarray(ordered_edges, dtype=np.int64).T


def edge_summary(edge_index: np.ndarray, n_nodes: int) -> dict:
    indegree = np.bincount(edge_index[1], minlength=n_nodes) if edge_index.size else np.zeros(n_nodes, dtype=int)
    return {"nodes": int(n_nodes), "edges": int(edge_index.shape[1]),
            "isolated_nodes": int((indegree == 0).sum()), "mean_in_degree": float(indegree.mean())}
