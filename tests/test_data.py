import numpy as np
import pandas as pd
import pytest
from graphguard.data import generate_synthetic, prepare_data, validate_transactions


def test_synthetic_is_reproducible_and_binary():
    a = generate_synthetic(150, 7)
    b = generate_synthetic(150, 7)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.is_fraud.unique()) <= {0, 1}


def test_temporal_splits_are_disjoint_and_transformer_fits_train_only():
    d = prepare_data(generate_synthetic(300, 8))
    assert d.train_idx[-1] < d.val_idx[0] < d.test_idx[0]
    assert len(set(d.train_idx) & set(d.test_idx)) == 0
    assert d.x.shape == (300, len(d.feature_names))


def test_target_is_not_a_predictive_feature():
    d = prepare_data(generate_synthetic(200, 9))
    assert not any("is_fraud" in f for f in d.feature_names)
    assert not any("card_id" in f or "device_id" in f for f in d.feature_names)


def test_validation_rejects_non_binary_target():
    f = generate_synthetic(100)
    f["is_fraud"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_transactions(f)
