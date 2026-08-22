"""
FastAPI REST API serving the churn-risk model:
  POST /predict            - run inference (cache-first), logs every request
  GET  /health               - liveness + model/cache/db status
  GET  /models                - list registered model versions
  GET  /monitoring/drift       - feature-drift report vs. training baseline
  GET  /docs                    - interactive Swagger UI (auto-generated)

Pydantic models give request/response validation and the auto-generated
OpenAPI docs "for free" -- no separate frontend needed to demo the API.
Cache and DB are both optional at runtime -- the API keeps serving
predictions even if Redis or Postgres are down, just without
caching/auditing until they recover.
"""
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.cache import PredictionCache
from app.db import PredictionLogger
from app.drift_monitor import DriftMonitor
from app.model_registry import ModelRegistry
from app.validation import validate_prediction_input

app = FastAPI(
    title="Churn Risk Prediction API",
    description=(
        "Serves a versioned RandomForest churn-risk classifier with "
        "Redis caching, PostgreSQL audit logging, and basic feature-drift "
        "monitoring. See the [GitHub repo](https://github.com/ankitgitwork/End-to-End-ML-Model-Deployment-Pipeline) "
        "for the full training/deployment pipeline."
    ),
    version="1.0",
)

_registry = ModelRegistry()
_cache = PredictionCache()
_logger = PredictionLogger()
_drift = DriftMonitor()

_model = None
_metadata = None


def _ensure_model_loaded():
    global _model, _metadata
    if _model is None:
        _model, _metadata = _registry.load()
    return _model, _metadata


class PredictRequest(BaseModel):
    features: Dict[str, float] = Field(
        ..., description="Feature name -> value. Required: tenure_months, "
        "monthly_charges, total_charges, num_support_tickets, contract_length_months",
        examples=[{
            "tenure_months": 4, "monthly_charges": 89.5, "total_charges": 358.0,
            "num_support_tickets": 3, "contract_length_months": 1,
        }],
    )


class PredictResponse(BaseModel):
    prediction: int
    churn_probability: float
    model_version: str
    cached: bool


class HealthResponse(BaseModel):
    status: str
    model_version: Optional[str]
    cache_available: bool
    db_available: bool


class ModelsResponse(BaseModel):
    versions: List[str]
    latest: Optional[str]


@app.get("/health", response_model=HealthResponse)
def health():
    model_loaded = True
    version = None
    try:
        _, meta = _ensure_model_loaded()
        version = meta.version
    except FileNotFoundError:
        model_loaded = False

    return HealthResponse(
        status="ok" if model_loaded else "no_model_registered",
        model_version=version,
        cache_available=_cache.available,
        db_available=_logger.available,
    )


@app.get("/models", response_model=ModelsResponse)
def list_models():
    return ModelsResponse(versions=_registry.list_versions(), latest=_registry.latest_version())


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        model, metadata = _ensure_model_loaded()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="No trained model available. Run model_training.py first.")

    result = validate_prediction_input({"features": request.features}, metadata.feature_names)
    if not result.is_valid:
        raise HTTPException(status_code=400, detail={"error": "Invalid input", "details": result.errors})

    _drift.record(dict(zip(metadata.feature_names, result.cleaned_features)))

    cached = _cache.get(metadata.version, result.cleaned_features)
    if cached is not None:
        _logger.log(metadata.version, request.features, cached, served_from_cache=True)
        return PredictResponse(**cached, model_version=metadata.version, cached=True)

    prediction = model.predict([result.cleaned_features])[0]
    probability = model.predict_proba([result.cleaned_features])[0].tolist()

    response = {
        "prediction": int(prediction),
        "churn_probability": round(probability[1], 4),
    }

    _cache.set(metadata.version, result.cleaned_features, response)
    _logger.log(metadata.version, request.features, response, served_from_cache=False)

    return PredictResponse(**response, model_version=metadata.version, cached=False)


@app.get("/monitoring/drift")
def drift_report():
    """Compares recent live request feature distributions against the
    training-time baseline (population stability index per feature)."""
    try:
        _, metadata = _ensure_model_loaded()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="No trained model available.")
    return _drift.report(metadata.feature_names)
