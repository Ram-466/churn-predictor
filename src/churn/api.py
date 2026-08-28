"""FastAPI service exposing the trained model.

    uvicorn churn.api:app --reload      # docs at http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .model_io import ModelBundle, load_model
from .predict import EXAMPLE_CUSTOMER, predict_records

_bundle: ModelBundle | None = None


def get_bundle() -> ModelBundle:
    """Load the model once and reuse it across requests."""
    global _bundle
    if _bundle is None:
        _bundle = load_model()
    return _bundle


def set_bundle(bundle: ModelBundle | None) -> None:
    """Inject a model directly (used by the tests)."""
    global _bundle
    _bundle = bundle


class Customer(BaseModel):
    """One customer record, mirroring the raw dataset's columns."""

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, description="months with the company")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_CUSTOMER]}}


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_band: Literal["low", "medium", "high"]


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:  # warm the model at startup, but let /health report a missing one
        get_bundle()
    except FileNotFoundError:  # pragma: no cover - depends on artifacts on disk
        pass
    yield


app = FastAPI(
    title="Churn Predictor",
    description="Predicts the probability that a telecom customer churns.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness plus which model is loaded."""
    try:
        bundle = get_bundle()
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False, "detail": "no trained model found"}
    return {
        "status": "ok",
        "model_loaded": True,
        "model": bundle.model_name,
        "trained_at": bundle.trained_at,
        "threshold": config.DECISION_THRESHOLD,
    }


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    return Prediction(**_score([customer])[0])


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(request: BatchRequest) -> list[Prediction]:
    return [Prediction(**result) for result in _score(request.customers)]


def _score(customers: list[Customer]) -> list[dict[str, Any]]:
    try:
        bundle = get_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return predict_records([customer.model_dump() for customer in customers], bundle=bundle)
