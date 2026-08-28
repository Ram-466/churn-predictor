import pandas as pd
import pytest

from churn.predict import EXAMPLE_CUSTOMER, predict_records, risk_band, to_frame


def test_to_frame_orders_columns_and_drops_extras():
    frame = to_frame([{**EXAMPLE_CUSTOMER, "customerID": "0001-ABCDE"}])
    assert "customerID" not in frame.columns
    assert list(frame.columns) == list(to_frame([EXAMPLE_CUSTOMER]).columns)


def test_to_frame_reports_missing_features():
    incomplete = {key: value for key, value in EXAMPLE_CUSTOMER.items() if key != "tenure"}
    with pytest.raises(ValueError, match="tenure"):
        to_frame([incomplete])


def test_predict_records_returns_one_result_per_row(fitted_bundle):
    results = predict_records([EXAMPLE_CUSTOMER] * 3, bundle=fitted_bundle)

    assert len(results) == 3
    for result in results:
        assert 0.0 <= result["churn_probability"] <= 1.0
        assert result["risk_band"] in {"low", "medium", "high"}
        assert result["will_churn"] is (result["churn_probability"] >= 0.5)


def test_threshold_changes_the_decision(fitted_bundle):
    lenient = predict_records([EXAMPLE_CUSTOMER], bundle=fitted_bundle, threshold=0.01)[0]
    strict = predict_records([EXAMPLE_CUSTOMER], bundle=fitted_bundle, threshold=0.99)[0]

    assert lenient["will_churn"] is True
    assert strict["will_churn"] is False


@pytest.mark.parametrize(
    "probability,expected", [(0.05, "low"), (0.4, "medium"), (0.9, "high")]
)
def test_risk_band_boundaries(probability, expected):
    assert risk_band(probability) == expected
