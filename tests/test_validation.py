"""
Unit tests for validation.py — the "degrade gracefully on malformed
input" logic. No model or server needed.
"""
from app.validation import validate_prediction_input

FEATURES = ["tenure_months", "monthly_charges"]


def test_valid_payload_passes():
    result = validate_prediction_input(
        {"features": {"tenure_months": 12, "monthly_charges": 49.99}}, FEATURES,
    )
    assert result.is_valid
    assert result.cleaned_features == [12.0, 49.99]


def test_missing_features_key_fails():
    result = validate_prediction_input({}, FEATURES)
    assert not result.is_valid
    assert "features" in result.errors[0]


def test_missing_individual_feature_fails():
    result = validate_prediction_input({"features": {"tenure_months": 12}}, FEATURES)
    assert not result.is_valid
    assert "monthly_charges" in result.errors[0]


def test_unexpected_feature_fails():
    result = validate_prediction_input(
        {"features": {"tenure_months": 12, "monthly_charges": 10, "extra": 1}}, FEATURES,
    )
    assert not result.is_valid
    assert "extra" in result.errors[0]


def test_non_numeric_feature_fails():
    result = validate_prediction_input(
        {"features": {"tenure_months": "twelve", "monthly_charges": 10}}, FEATURES,
    )
    assert not result.is_valid
    assert "numeric" in result.errors[0]


def test_boolean_value_rejected_as_non_numeric():
    # bool is a subclass of int in Python — must be explicitly rejected
    result = validate_prediction_input(
        {"features": {"tenure_months": True, "monthly_charges": 10}}, FEATURES,
    )
    assert not result.is_valid


if __name__ == "__main__":
    test_valid_payload_passes()
    test_missing_features_key_fails()
    test_missing_individual_feature_fails()
    test_unexpected_feature_fails()
    test_non_numeric_feature_fails()
    test_boolean_value_rejected_as_non_numeric()
    print("All tests passed.")
