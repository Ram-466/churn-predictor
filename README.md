# Churn Predictor

End-to-end machine learning on the [Telco customer churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 19 features): raw data → preprocessing pipeline → model selection → evaluation report → a FastAPI service that scores customers over HTTP.

Small on purpose. The whole pipeline trains in about 9 seconds on a laptop, and every stage is a separate, testable module.

[![CI](https://github.com/Ram-466/churn-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Ram-466/churn-predictor/actions/workflows/ci.yml)

---

## Quickstart

```bash
make setup      # virtualenv + dependencies
make train      # cross-validate candidates, save the best model
make evaluate   # metrics + plots on the held-out test set
make test       # 30 tests
make api        # serve at http://127.0.0.1:8000/docs
```

No arguments needed anywhere — the dataset downloads and caches itself on first use.

## Results

Measured on a stratified 20% held-out test set (1,409 customers, 26.5% churn rate), at the default 0.5 threshold:

| Metric | Value |
|---|---|
| ROC AUC | **0.842** |
| Average precision | 0.633 |
| Accuracy | 0.738 |
| Precision (churn) | 0.504 |
| Recall (churn) | 0.783 |
| F1 (churn) | 0.614 |

Model selection, by 5-fold CV ROC AUC on the training split:

| Candidate | CV ROC AUC |
|---|---|
| **Logistic regression** (selected) | **0.846 ± 0.012** |
| Random forest | 0.844 ± 0.008 |
| Hist gradient boosting | 0.843 ± 0.009 |

All three land within one standard deviation of each other, so the pipeline picks the simplest and fastest of them. That is the interesting result here: on this dataset, boosting buys nothing over a well-preprocessed linear model.

<p align="center">
  <img src="reports/roc_curve.png" width="45%" alt="ROC curve">
  <img src="reports/confusion_matrix.png" width="45%" alt="Confusion matrix">
</p>

### Why recall over precision

The class weights are balanced, which pushes the model toward catching churners (0.78 recall) at the cost of precision (0.50). For a retention campaign that is usually the right trade: missing a leaver costs a customer, while a false alarm costs one discount offer.

`reports/metrics.json` includes a full threshold sweep so the cut-off can be re-picked against real campaign costs:

| Threshold | Precision | Recall |
|---|---|---|
| 0.3 | 0.430 | 0.928 |
| 0.5 (default) | 0.504 | 0.783 |
| 0.7 | 0.602 | 0.602 |

## The API

```bash
make api
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,
       "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
       "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
       "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
       "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
       "MonthlyCharges":94.4,"TotalCharges":188.8}'
```

```json
{"churn_probability": 0.8974, "will_churn": true, "risk_band": "high"}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness, plus which model is loaded and when it was trained |
| `POST /predict` | Score one customer |
| `POST /predict/batch` | Score up to 1,000 customers in one call |
| `GET /docs` | Interactive OpenAPI docs |

Every field is validated by Pydantic against the categories seen in training, so a typo like `"Contract": "Lifetime"` comes back as a 422 rather than a silent misprediction. If no model has been trained yet, `/health` reports `degraded` and `/predict` returns 503 instead of crashing.

## Scoring from the command line

```bash
python -m churn.predict --example                        # built-in sample customer
python -m churn.predict --json customer.json             # one record or a list
python -m churn.predict --csv new.csv --output scored.csv # batch scoring
```

## How it works

```
data.py      download + cache the CSV, coerce types, encode the target
features.py  ColumnTransformer: impute + scale numerics, impute + one-hot categoricals
train.py     5-fold CV over 3 candidates → refit the winner → save the bundle
evaluate.py  held-out metrics, threshold sweep, ROC + confusion matrix plots
predict.py   batch/single scoring with risk bands
api.py       FastAPI wrapper around the same predict path
```

Three decisions worth calling out:

**Preprocessing lives inside the pipeline.** Imputation, scaling and one-hot encoding are fitted as part of the estimator, so the exact same transformations run at serving time. There is no separate feature script to drift out of sync, and no train/serve skew.

**`TotalCharges` is not a number in the raw file.** It arrives as text with blank cells for customers whose tenure is 0. They are coerced to `0.0` — nothing has been billed yet — rather than dropped.

**Unseen categories are survivable.** `OneHotEncoder(handle_unknown="ignore")` means a new payment method in production yields an all-zero block for that field instead of a crash.

**The saved artifact carries its own metadata.** `ModelBundle` stores the fitted pipeline alongside the model name, feature list and training timestamp, so `/health` can report exactly what is answering requests.

## Tests

30 tests, all offline — they train on a deterministic synthetic dataset with the same schema, so CI never depends on the download.

```bash
make test
```

They cover the cleaning rules (blank `TotalCharges`, whitespace, target encoding), split determinism and stratification, that every candidate model beats chance, that unseen categories don't crash inference, model round-tripping through disk, threshold monotonicity, and the API's happy path, validation errors and no-model-loaded 503.

## Project layout

```
src/churn/       config, data, features, train, evaluate, predict, api, model_io
tests/           5 test modules + shared fixtures
reports/         metrics.json, cv_results.json, classification report, plots
.github/         CI: pytest on 3.11 and 3.12, then a full train → evaluate → predict run
```

## Offline behaviour

If the dataset download fails, `data.py` generates a schema-compatible synthetic dataset with a realistic churn signal so the pipeline still runs end to end. Anything trained that way is a smoke test, not a result — the numbers above all come from the real dataset.

> Note for python.org Python installs: the download trusts `certifi`'s CA bundle explicitly, which avoids the `CERTIFICATE_VERIFY_FAILED` error you would otherwise get before running `Install Certificates.command`.

## License

MIT
