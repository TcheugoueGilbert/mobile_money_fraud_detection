import numpy as np
import pandas as pd
import pytest

from momofraud.features import (FEATURES, OnlineFeatureEngine, build_feature_frame, static_features)


def test_static_features_balance_errors():
    f = static_features([1], [0], [100.0], [100.0], [0.0], [0.0], [0.0])
    assert f["err_orig"][0] == 0.0            # consistent sender update
    assert f["err_dest"][0] == 100.0          # recipient NOT credited -> suspicious
    assert f["orig_emptied"][0] == 1.0
    assert f["dest_empty_before"][0] == 1.0


def test_hour_of_day_and_night_flag():
    f = static_features([1, 25, 23], [0, 0, 0], [1, 1, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert f["hour_of_day"].tolist() == [0, 0, 22]
    assert f["is_night"].tolist() == [1.0, 1.0, 1.0]


def test_engine_is_causal_first_event_has_no_history():
    e = OnlineFeatureEngine(24)
    first = e.observe(10, 111, 500.0)
    assert first[0] == 0 and first[1] == 0 and first[2] == 0 and first[3] == 744.0


def test_engine_counts_and_decay():
    e = OnlineFeatureEngine(half_life_hours=24)
    e.observe(10, 7, 100.0)
    f = e.observe(34, 7, 50.0)                # exactly one half-life later
    assert f[0] == 1                           # one prior transaction
    assert f[1] == pytest.approx(0.5, rel=1e-6)    # decayed to half
    assert f[2] == pytest.approx(50.0, rel=1e-6)
    assert f[3] == 24


def test_engine_does_not_leak_current_event():
    e = OnlineFeatureEngine()
    a = e.observe(5, 1, 100.0)
    b = OnlineFeatureEngine().observe(5, 1, 100.0)
    assert a == b


def test_build_frame_shape_and_columns():
    df = pd.DataFrame({
        "step": [1, 1, 2], "type": [0, 1, 1], "amount": [10.0, 20.0, 30.0],
        "oldbalanceOrg": [10.0, 20.0, 50.0], "newbalanceOrig": [0.0, 0.0, 20.0],
        "oldbalanceDest": [0.0, 5.0, 5.0], "newbalanceDest": [0.0, 25.0, 35.0],
        "dest_id": [1, 2, 2]})
    X = build_feature_frame(df)
    assert list(X.columns) == FEATURES and len(X) == 3
    assert X["dest_prior_count"].tolist() == [0, 0, 1]
    assert np.isfinite(X.to_numpy()).all()
