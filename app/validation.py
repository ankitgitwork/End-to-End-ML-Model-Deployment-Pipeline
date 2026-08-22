"""
Input validation for the /predict endpoint. The service should degrade
gracefully on malformed requests — return a clear 400 with what's wrong
— rather than crashing or returning a garbage prediction from bad input.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[str]
    cleaned_features: Optional[List[float]] = None


def validate_prediction_input(
    payload: Dict[str, Any], expected_features: List[str],
) -> ValidationResult:
    errors = []

    if not isinstance(payload, dict):
        return ValidationResult(False, ["Request body must be a JSON object"])

    features = payload.get("features")
    if features is None:
        return ValidationResult(False, ["Missing required field: 'features'"])

    if not isinstance(features, dict):
        return ValidationResult(False, ["'features' must be a JSON object of name -> value"])

    missing = [f for f in expected_features if f not in features]
    if missing:
        errors.append(f"Missing required feature(s): {', '.join(missing)}")

    unexpected = [f for f in features if f not in expected_features]
    if unexpected:
        errors.append(f"Unexpected feature(s): {', '.join(unexpected)}")

    if errors:
        return ValidationResult(False, errors)

    cleaned = []
    for name in expected_features:
        value = features[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"Feature '{name}' must be numeric, got {type(value).__name__}")
            continue
        if value != value:  # NaN check
            errors.append(f"Feature '{name}' is NaN")
            continue
        cleaned.append(float(value))

    if errors:
        return ValidationResult(False, errors)

    return ValidationResult(True, [], cleaned)
