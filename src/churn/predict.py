"""Batch and single-record inference.

Examples
--------
    python -m churn.predict --example
    python -m churn.predict --json customer.json
    python -m churn.predict --csv new_customers.csv --output scored.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from . import config
from .model_io import ModelBundle, load_model

EXAMPLE_CUSTOMER: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 94.4,
    "TotalCharges": 188.8,
}


def to_frame(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a dataframe with exactly the columns the pipeline expects."""
    frame = pd.DataFrame(list(records))
    missing = [column for column in config.FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {', '.join(missing)}")
    return frame[config.FEATURES]


def predict_records(
    records: Iterable[Mapping[str, Any]],
    bundle: ModelBundle | None = None,
    threshold: float = config.DECISION_THRESHOLD,
) -> list[dict[str, Any]]:
    """Score records and return one result dict per input row."""
    bundle = bundle or load_model()
    frame = to_frame(records)
    probabilities = bundle.pipeline.predict_proba(frame)[:, 1]
    return [
        {
            "churn_probability": round(float(probability), 4),
            "will_churn": bool(probability >= threshold),
            "risk_band": risk_band(float(probability)),
        }
        for probability in probabilities
    ]


def risk_band(probability: float) -> str:
    if probability >= 0.66:
        return "high"
    if probability >= 0.33:
        return "medium"
    return "low"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score customers for churn risk.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--json", type=Path, help="JSON file: one object or a list of objects")
    source.add_argument("--csv", type=Path, help="CSV file with one customer per row")
    source.add_argument("--example", action="store_true", help="score a built-in example")
    parser.add_argument("--output", type=Path, help="write CSV results here (with --csv)")
    parser.add_argument("--threshold", type=float, default=config.DECISION_THRESHOLD)
    args = parser.parse_args(argv)

    if args.example:
        records: list[Mapping[str, Any]] = [EXAMPLE_CUSTOMER]
    elif args.json:
        payload = json.loads(args.json.read_text())
        records = payload if isinstance(payload, list) else [payload]
    else:
        records = pd.read_csv(args.csv).to_dict(orient="records")

    results = predict_records(records, threshold=args.threshold)

    if args.output:
        pd.concat([pd.DataFrame(records), pd.DataFrame(results)], axis=1).to_csv(
            args.output, index=False
        )
        print(f"Wrote {len(results)} scored rows to {args.output}")
    else:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
