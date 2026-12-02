import numpy as np
from graphguard.data import generate_synthetic, prepare_data
from graphguard.graph import build_temporal_edges


def test_edges_are_past_to_future_and_never_self_loops():
    data = prepare_data(generate_synthetic(200, 11))
    edges = build_temporal_edges(data.frame, data.time_column)
    assert edges.shape[0] == 2
    assert (edges[0] < edges[1]).all()
    assert not (edges[0] == edges[1]).any()


def test_labels_do_not_change_graph():
    d = prepare_data(generate_synthetic(160, 12))
    a = build_temporal_edges(d.frame, d.time_column)
    changed = d.frame.copy()
    changed[d.label_column] = 1 - changed[d.label_column]
    b = build_temporal_edges(changed, d.time_column)
    np.testing.assert_array_equal(a, b)
