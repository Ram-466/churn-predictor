"""Shared fixtures. Tests never touch the network: they use synthetic data."""

from __future__ import annotations

import pytest

from churn.data import clean, make_synthetic, split
from churn.model_io import ModelBundle
from churn import config
from churn.train import build_pipeline


@pytest.fixture(scope="session")
def synthetic_frame():
    return clean(make_synthetic(n_rows=1200))


@pytest.fixture(scope="session")
def dataset(synthetic_frame):
    return synthetic_frame[config.FEATURES], synthetic_frame[config.TARGET]


@pytest.fixture(scope="session")
def fitted_bundle(dataset):
    features, target = dataset
    x_train, _, y_train, _ = split(features, target)
    pipeline = build_pipeline("logistic_regression").fit(x_train, y_train)
    return ModelBundle(
        pipeline=pipeline,
        model_name="logistic_regression",
        features=list(config.FEATURES),
        trained_at="2026-01-01T00:00:00+00:00",
    )
