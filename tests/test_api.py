import pytest
from fastapi.testclient import TestClient

from churn import api
from churn.predict import EXAMPLE_CUSTOMER


@pytest.fixture()
def client(fitted_bundle):
    api.set_bundle(fitted_bundle)
    with TestClient(api.app) as test_client:
        yield test_client
    api.set_bundle(None)


def test_health_reports_the_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model"] == "logistic_regression"


def test_predict_returns_a_scored_customer(client):
    response = client.post("/predict", json=EXAMPLE_CUSTOMER)
    assert response.status_code == 200

    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}


def test_predict_batch_scores_every_customer(client):
    response = client.post("/predict/batch", json={"customers": [EXAMPLE_CUSTOMER] * 4})
    assert response.status_code == 200
    assert len(response.json()) == 4


def test_invalid_category_is_rejected(client):
    payload = {**EXAMPLE_CUSTOMER, "Contract": "Lifetime"}
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_field_is_rejected(client):
    payload = {key: value for key, value in EXAMPLE_CUSTOMER.items() if key != "MonthlyCharges"}
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422


def test_predict_without_a_model_returns_503(monkeypatch):
    api.set_bundle(None)
    monkeypatch.setattr(
        api, "load_model", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no model"))
    )
    with TestClient(api.app) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is False
        assert test_client.post("/predict", json=EXAMPLE_CUSTOMER).status_code == 503
