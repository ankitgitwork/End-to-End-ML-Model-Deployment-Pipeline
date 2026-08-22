"""
Integration test for the FastAPI app using FastAPI's TestClient -- trains
a real tiny model into a temp registry, points the app at it, and
exercises /health, /predict (valid + invalid input), /models, and
/monitoring/drift. Redis/Postgres are unreachable in this environment,
so this also exercises the graceful-degradation fallback paths for real.
"""
import shutil
import tempfile

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.model_registry import ModelRegistry
from app.model_training import train_and_register, FEATURE_NAMES


@pytest.fixture
def client():
    tmp_dir = tempfile.mkdtemp()

    # Point the registry at a temp dir and train a real small model into it
    import app.config as config_module
    config_module.settings.models_dir = tmp_dir
    main_module._registry = ModelRegistry(models_dir=tmp_dir)
    main_module._model = None
    main_module._metadata = None

    train_and_register()

    with TestClient(main_module.app) as c:
        yield c

    shutil.rmtree(tmp_dir)


def test_health_reports_model_loaded(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_version"] is not None


def test_models_endpoint_lists_versions(client):
    resp = client.get("/models")
    body = resp.json()
    assert len(body["versions"]) >= 1
    assert body["latest"] in body["versions"]


def test_predict_valid_input_returns_prediction(client):
    features = {name: 10.0 for name in FEATURE_NAMES}
    resp = client.post("/predict", json={"features": features})
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert "churn_probability" in body
    assert "model_version" in body


def test_predict_missing_feature_returns_400(client):
    resp = client.post("/predict", json={"features": {"tenure_months": 5}})
    assert resp.status_code == 400
    assert "details" in resp.json()["detail"]


def test_predict_non_json_body_returns_422(client):
    # FastAPI/Pydantic returns 422 for a body that doesn't match the
    # declared schema (Flask's manual check returned 400 for this case --
    # 422 Unprocessable Entity is the more standard code for schema
    # validation failures, which Pydantic gives us automatically).
    resp = client.post("/predict", data="not json", headers={"Content-Type": "text/plain"})
    assert resp.status_code == 422


def test_drift_endpoint_reports_insufficient_data_initially(client):
    resp = client.get("/monitoring/drift")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "insufficient_data"


def test_drift_endpoint_reports_after_enough_requests(client):
    features = {name: 10.0 for name in FEATURE_NAMES}
    for _ in range(35):
        client.post("/predict", json={"features": features})
    resp = client.get("/monitoring/drift")
    body = resp.json()
    assert body["status"] == "ok"
    assert body["requests_recorded"] >= 30
    assert "overall_drift" in body
