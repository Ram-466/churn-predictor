"""Loading, downloading and cleaning of the Telco churn dataset.

The real dataset is fetched once and cached under ``data/raw/``. If the
machine is offline, a deterministic synthetic dataset with the same schema is
generated instead, so every stage of the pipeline still runs end to end.
"""

from __future__ import annotations

import logging
import ssl
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

log = logging.getLogger(__name__)

RAW_COLUMNS = [config.ID_COLUMN] + config.FEATURES + [config.TARGET]

# Value spaces used by the synthetic fallback; they mirror the real dataset.
CATEGORY_LEVELS: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def _ssl_context() -> ssl.SSLContext:
    """Trust certifi's CA bundle.

    Python installed from python.org ships without system root certificates
    until ``Install Certificates.command`` is run, which otherwise makes this
    download fail with CERTIFICATE_VERIFY_FAILED.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:  # pragma: no cover - certifi is a declared dependency
        return ssl.create_default_context()


def download(url: str = config.DATA_URL, dest: Path = config.RAW_CSV, timeout: int = 30) -> Path:
    """Download the raw CSV to ``dest`` and return the path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading dataset from %s", url)
    with urllib.request.urlopen(url, timeout=timeout, context=_ssl_context()) as response:  # noqa: S310
        payload = response.read()
    dest.write_bytes(payload)
    log.info("saved %d bytes to %s", len(payload), dest)
    return dest


def make_synthetic(n_rows: int = 3000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Generate a schema-compatible synthetic dataset with a learnable signal."""
    rng = np.random.default_rng(seed)

    frame = pd.DataFrame(
        {name: rng.choice(levels, size=n_rows) for name, levels in CATEGORY_LEVELS.items()}
    )
    frame[config.ID_COLUMN] = [f"{i:04d}-SYNTH" for i in range(n_rows)]
    frame["SeniorCitizen"] = rng.binomial(1, 0.16, size=n_rows)
    frame["tenure"] = rng.integers(0, 73, size=n_rows)
    frame["MonthlyCharges"] = np.round(rng.uniform(18.0, 120.0, size=n_rows), 2)
    frame["TotalCharges"] = np.round(
        frame["tenure"] * frame["MonthlyCharges"] * rng.uniform(0.9, 1.1, size=n_rows), 2
    )

    # Churn odds driven by the same factors that matter in the real dataset.
    logit = (
        -1.0
        - 0.045 * frame["tenure"]
        + 0.022 * frame["MonthlyCharges"]
        + 1.1 * (frame["Contract"] == "Month-to-month")
        - 0.6 * (frame["Contract"] == "Two year")
        + 0.7 * (frame["InternetService"] == "Fiber optic")
        - 0.5 * (frame["TechSupport"] == "Yes")
        + 0.4 * (frame["PaymentMethod"] == "Electronic check")
        + 0.3 * frame["SeniorCitizen"]
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    frame[config.TARGET] = np.where(rng.random(n_rows) < probability, "Yes", "No")

    # Mimic the blank TotalCharges cells found in the real file.
    blanks = rng.choice(n_rows, size=max(1, n_rows // 400), replace=False)
    frame["TotalCharges"] = frame["TotalCharges"].astype(object)
    frame.loc[blanks, "TotalCharges"] = " "

    return frame[RAW_COLUMNS]


def load_raw(
    path: Path = config.RAW_CSV,
    allow_download: bool = True,
    force_download: bool = False,
) -> pd.DataFrame:
    """Return the raw dataframe, downloading (or synthesising) it if needed."""
    if force_download or not path.exists():
        if allow_download:
            try:
                download(dest=path)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                log.warning("download failed (%s); falling back to synthetic data", exc)
                path.parent.mkdir(parents=True, exist_ok=True)
                make_synthetic().to_csv(path, index=False)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            make_synthetic().to_csv(path, index=False)

    return pd.read_csv(path)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce raw columns into model-ready types and drop unusable rows.

    ``TotalCharges`` arrives as text with blanks for brand-new customers, and
    the target arrives as ``Yes``/``No``.
    """
    frame = frame.copy()
    frame.columns = [column.strip() for column in frame.columns]

    for column in frame.columns:
        # pandas 2 reads these as object, pandas 3 as str; handle both.
        if pd.api.types.is_string_dtype(frame[column]):
            frame[column] = frame[column].str.strip()

    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    # A blank TotalCharges only happens at tenure 0, where nothing was billed yet.
    frame["TotalCharges"] = frame["TotalCharges"].fillna(0.0)

    if config.TARGET in frame.columns:
        frame[config.TARGET] = frame[config.TARGET].map({"Yes": 1, "No": 0})
        frame = frame.dropna(subset=[config.TARGET])
        frame[config.TARGET] = frame[config.TARGET].astype(int)

    return frame.drop(columns=[config.ID_COLUMN], errors="ignore")


def load_dataset(**kwargs) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` ready for the sklearn pipeline."""
    frame = clean(load_raw(**kwargs))
    return frame[config.FEATURES], frame[config.TARGET]


def split(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split, deterministic for a given random state."""
    return train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target,
    )
