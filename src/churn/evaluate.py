"""Evaluate the saved model on the held-out test split and write a report.

Run with ``python -m churn.evaluate``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this runs in CI and over SSH
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config  # noqa: E402
from .data import load_dataset, split  # noqa: E402
from .model_io import ModelBundle, load_model  # noqa: E402

log = logging.getLogger(__name__)


def compute_metrics(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float = config.DECISION_THRESHOLD
) -> dict[str, float]:
    """Threshold-free ranking metrics plus the usual point metrics."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
    }


def threshold_sweep(
    y_true: pd.Series, probabilities: np.ndarray, steps: int = 9
) -> list[dict[str, float]]:
    """Precision/recall trade-off, so the threshold can be picked on business cost."""
    return [
        {
            "threshold": round(float(t), 2),
            **{
                key: value
                for key, value in compute_metrics(y_true, probabilities, t).items()
                if key in {"precision", "recall", "f1"}
            },
        }
        for t in np.linspace(0.1, 0.9, steps)
    ]


def write_plots(
    bundle: ModelBundle,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    probabilities: np.ndarray,
    report_dir: Path = config.REPORT_DIR,
) -> list[Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions = (probabilities >= config.DECISION_THRESHOLD).astype(int)

    figure, axis = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, predictions), display_labels=["stayed", "churned"]
    ).plot(ax=axis, colorbar=False, cmap="Blues")
    axis.set_title(f"Confusion matrix ({bundle.model_name})")
    figure.tight_layout()
    confusion_path = report_dir / "confusion_matrix.png"
    figure.savefig(confusion_path, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(4.5, 4))
    RocCurveDisplay.from_predictions(y_test, probabilities, ax=axis, name=bundle.model_name)
    axis.plot([0, 1], [0, 1], "--", linewidth=1, color="grey")
    axis.set_title("ROC curve (held-out test set)")
    figure.tight_layout()
    roc_path = report_dir / "roc_curve.png"
    figure.savefig(roc_path, dpi=150)
    plt.close(figure)

    return [confusion_path, roc_path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the saved churn model.")
    parser.add_argument(
        "--threshold", type=float, default=config.DECISION_THRESHOLD, help="decision threshold"
    )
    parser.add_argument("--no-plots", action="store_true", help="skip figure generation")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    bundle = load_model()
    features, target = load_dataset()
    _, x_test, _, y_test = split(features, target)
    probabilities = bundle.pipeline.predict_proba(x_test)[:, 1]

    metrics = compute_metrics(y_test, probabilities, args.threshold)
    report = {
        "model": bundle.model_name,
        "trained_at": bundle.trained_at,
        "test_rows": int(len(x_test)),
        "test_churn_rate": float(y_test.mean()),
        "metrics": metrics,
        "threshold_sweep": threshold_sweep(y_test, probabilities),
    }

    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n")
    (config.REPORT_DIR / "classification_report.txt").write_text(
        classification_report(
            y_test,
            (probabilities >= args.threshold).astype(int),
            target_names=["stayed", "churned"],
        )
    )
    if not args.no_plots:
        write_plots(bundle, x_test, y_test, probabilities)

    print(f"\nModel: {bundle.model_name}  (test rows: {len(x_test)})")
    for name, value in metrics.items():
        print(f"  {name:<18} {value:.4f}")
    print(f"\nReport written to {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
