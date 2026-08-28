import numpy as np
import pytest

from churn import config
from churn.data import split
from churn.evaluate import compute_metrics, threshold_sweep
from churn.features import build_preprocessor
from churn.model_io import load_model, save_model
from churn.train import MODELS, build_pipeline, train_model


def test_preprocessor_expands_categoricals(dataset):
    features, _ = dataset
    matrix = build_preprocessor().fit_transform(features)

    assert matrix.shape[0] == len(features)
    assert matrix.shape[1] > len(config.FEATURES)  # one-hot expansion
    assert not np.isnan(matrix).any()


def test_pipeline_handles_unseen_categories(fitted_bundle, dataset):
    features, _ = dataset
    row = features.iloc[[0]].copy()
    row["PaymentMethod"] = "Carrier pigeon"  # never seen during training

    probability = fitted_bundle.pipeline.predict_proba(row)[0, 1]
    assert 0.0 <= probability <= 1.0


@pytest.mark.parametrize("model_name", sorted(MODELS))
def test_every_candidate_beats_chance(model_name, dataset):
    features, target = dataset
    x_train, x_test, y_train, y_test = split(features, target)

    pipeline = build_pipeline(model_name).fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test)[:, 1]

    assert compute_metrics(y_test, probabilities)["roc_auc"] > 0.6


def test_build_pipeline_rejects_unknown_model():
    with pytest.raises(KeyError):
        build_pipeline("crystal_ball")


def test_train_model_selects_a_candidate_and_reports_cv(dataset):
    features, target = dataset
    bundle, cv_results = train_model(
        features, target, model_names=("logistic_regression", "random_forest"), folds=3
    )

    assert bundle.model_name in cv_results
    assert bundle.metrics["cv_roc_auc"] == max(
        result["roc_auc_mean"] for result in cv_results.values()
    )
    assert bundle.features == list(config.FEATURES)


def test_model_round_trips_through_disk(fitted_bundle, dataset, tmp_path):
    features, _ = dataset
    path = save_model(fitted_bundle, tmp_path / "model.joblib")
    reloaded = load_model(path)

    assert reloaded.model_name == fitted_bundle.model_name
    np.testing.assert_allclose(
        reloaded.pipeline.predict_proba(features.head(20)),
        fitted_bundle.pipeline.predict_proba(features.head(20)),
    )


def test_load_model_gives_an_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run `make train`"):
        load_model(tmp_path / "missing.joblib")


def test_threshold_sweep_recall_decreases_as_threshold_rises(fitted_bundle, dataset):
    features, target = dataset
    probabilities = fitted_bundle.pipeline.predict_proba(features)[:, 1]
    recalls = [row["recall"] for row in threshold_sweep(target, probabilities)]

    assert recalls == sorted(recalls, reverse=True)
