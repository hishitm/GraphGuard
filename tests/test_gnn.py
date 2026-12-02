import numpy as np
import pytest
from graphguard.data import generate_synthetic, prepare_data
from graphguard.graph import build_temporal_edges
from graphguard.models.gnn import fit_gnn, pyg_available


@pytest.mark.skipif(not pyg_available(), reason="PyTorch Geometric optional research extra is not installed")
@pytest.mark.parametrize("architecture", ["GCN", "GraphSAGE", "GAT"])
def test_gnn_architectures_train_and_score_nodes(architecture):
    data = prepare_data(generate_synthetic(300, 17))
    edges = build_temporal_edges(data.frame, data.time_column)
    _, probabilities, details = fit_gnn(architecture, data.x, edges, data.y, data.train_idx,
                                        data.val_idx, seed=17, epochs=4, patience=2)
    assert probabilities.shape == data.y.shape
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert details["device"] in {"cpu", "cuda"}
