"""Train the churn model: compare candidates by CV, fit the winner, save it.

Run with ``python -m churn.train`` (see ``--help`` for options).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from . import config
from .data import load_dataset, split
from .features import build_preprocessor
from .model_io import ModelBundle, save_model

log = logging.getLogger(__name__)

MODELS = {
    "logistic_regression": lambda: LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=config.RANDOM_STATE
    ),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    ),
    "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        early_stopping=True,
        random_state=config.RANDOM_STATE,
    ),
}

DEFAULT_MODELS = tuple(MODELS)


def build_pipeline(model_name: str) -> Pipeline:
    """Preprocessing + classifier as one fitted-together estimator."""
    if model_name not in MODELS:
        raise KeyError(f"Unknown model {model_name!r}; choose from {sorted(MODELS)}")
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("classifier", MODELS[model_name]()),
        ]
    )


def compare_models(
    features: pd.DataFrame,
    target: pd.Series,
    model_names: tuple[str, ...] = DEFAULT_MODELS,
    folds: int = config.CV_FOLDS,
) -> dict[str, dict[str, float]]:
    """Cross-validated ROC AUC for each candidate, on the training split only."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    results: dict[str, dict[str, float]] = {}
    for name in model_names:
        scores = cross_val_score(
            build_pipeline(name), features, target, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        results[name] = {"roc_auc_mean": float(scores.mean()), "roc_auc_std": float(scores.std())}
        log.info("%-24s cv roc_auc = %.4f (+/- %.4f)", name, scores.mean(), scores.std())
    return results


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
    model_names: tuple[str, ...] = DEFAULT_MODELS,
    folds: int = config.CV_FOLDS,
) -> tuple[ModelBundle, dict[str, dict[str, float]]]:
    """Select the best candidate by CV, refit it on all training rows."""
    cv_results = compare_models(features, target, model_names, folds)
    best_name = max(cv_results, key=lambda name: cv_results[name]["roc_auc_mean"])
    log.info("best model: %s", best_name)

    pipeline = build_pipeline(best_name).fit(features, target)
    bundle = ModelBundle(
        pipeline=pipeline,
        model_name=best_name,
        features=list(config.FEATURES),
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        metrics={"cv_roc_auc": cv_results[best_name]["roc_auc_mean"], "cv_folds": folds},
    )
    return bundle, cv_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the churn model.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=list(DEFAULT_MODELS),
        help="candidate models to compare",
    )
    parser.add_argument("--folds", type=int, default=config.CV_FOLDS, help="CV folds")
    parser.add_argument(
        "--refresh-data", action="store_true", help="re-download the raw dataset"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    features, target = load_dataset(force_download=args.refresh_data)
    x_train, _, y_train, _ = split(features, target)
    log.info("training rows: %d | churn rate: %.3f", len(x_train), y_train.mean())

    bundle, cv_results = train_model(x_train, y_train, tuple(args.models), args.folds)

    path = save_model(bundle)
    config.CV_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CV_RESULTS_PATH.write_text(json.dumps(cv_results, indent=2) + "\n")

    print(f"\nSaved {bundle.model_name} to {path}")
    print(f"CV results written to {config.CV_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
