import numpy as np
import pandas as pd
import pytest

from churn import config
from churn.data import RAW_COLUMNS, clean, make_synthetic, split


def test_synthetic_has_the_raw_schema():
    frame = make_synthetic(n_rows=200)
    assert list(frame.columns) == RAW_COLUMNS
    assert len(frame) == 200


def test_synthetic_is_deterministic():
    left = make_synthetic(n_rows=100, seed=7)
    right = make_synthetic(n_rows=100, seed=7)
    pd.testing.assert_frame_equal(left, right)


def test_clean_coerces_blank_total_charges_and_encodes_target():
    cleaned = clean(make_synthetic(n_rows=500))

    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert not cleaned["TotalCharges"].isna().any()
    assert set(cleaned[config.TARGET].unique()) <= {0, 1}
    assert config.ID_COLUMN not in cleaned.columns


def test_clean_strips_whitespace_from_categories():
    frame = make_synthetic(n_rows=50)
    frame.loc[0, "Contract"] = "  Two year  "
    assert clean(frame).loc[0, "Contract"] == "Two year"


def test_clean_rejects_frames_without_total_charges():
    with pytest.raises(KeyError):
        clean(make_synthetic(n_rows=10).drop(columns=["TotalCharges"]))


def test_split_is_stratified_and_deterministic(dataset):
    features, target = dataset
    x_train, x_test, y_train, y_test = split(features, target)

    assert len(x_train) + len(x_test) == len(features)
    assert np.isclose(y_train.mean(), y_test.mean(), atol=0.05)
    assert list(split(features, target)[1].index) == list(x_test.index)
