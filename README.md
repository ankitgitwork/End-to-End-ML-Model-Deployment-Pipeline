# End-to-End ML Model Deployment Pipeline

**🔗 Live demo:** _add your Render URL here after deploying — then try `<url>/docs` for the interactive Swagger UI_

A reproducible, scalable ML serving pipeline: trains and tunes a
Scikit-Learn classifier, containerizes the full inference pipeline with
Docker, exposes it via a FastAPI REST API (with auto-generated interactive
docs), logs every request/prediction to PostgreSQL for auditing, caches
frequent queries in Redis to cut redundant inference calls, monitors live
traffic for feature drift against the training distribution, and validates
input so the service degrades gracefully on malformed requests instead of
failing silently. CI/CD via GitHub Actions runs the test suite and a Docker
build+smoke-test on every push.

## Demo task

The model predicts customer churn risk from 5 account features (tenure,
monthly charges, support ticket count, etc.) on synthetic data — standing
in for whatever real classification/regression task this pipeline would
serve in production. The engineering here — versioning, caching, logging,
validation, drift monitoring, containerization, CI/CD — is what carries
over regardless of the underlying model.

## Architecture

```
   client ──▶ POST /predict ──▶ ┌───────────────┐
                                  │  Validation    │  reject malformed input
                                  │  (Pydantic +   │  with a clear 400/422,
                                  │   schema check)│  don't crash or mispredict
                                  └───────┬───────┘
                                          ▼
                                  ┌───────────────┐
                                  │  Drift monitor │  records feature values,
                                  │  (PSI vs.      │  compares live traffic
                                  │   baseline)    │  distribution to training
                                  └───────┬───────┘
                                          ▼
                                  ┌───────────────┐
                                  │  Redis cache   │  identical inputs within
                                  │  (hash lookup) │  TTL served without
                                  └───────┬───────┘  re-running inference
                              cache miss  │
                                          ▼
                                  ┌───────────────┐
                                  │  ModelRegistry │  loads the versioned
                                  │  (joblib +     │  Scikit-Learn model +
                                  │   metadata)    │  its metadata
                                  └───────┬───────┘
                                          ▼
                                  ┌───────────────┐
                                  │  Inference     │  RandomForestClassifier
                                  └───────┬───────┘  .predict / .predict_proba
                                          ▼
                     ┌────────────────────┴────────────────────┐
                     ▼                                           ▼
             cache result in Redis                    log to PostgreSQL
             (for next identical query)                (features, prediction,
                                                          model version, ts)
                     └────────────────────┬────────────────────┘
                                          ▼
                                    JSON response
```

- **Training & versioning**: `app/model_training.py` trains a
  `RandomForestClassifier`, evaluates it (accuracy/precision/recall/F1),
  and hands it to `ModelRegistry` (`app/model_registry.py`), which saves
  the model + metadata under a timestamped version and tracks the
  "latest" pointer — so the API always knows exactly which version
  served a given prediction, and multiple versions can coexist on disk.
- **Validation**: `app/validation.py` checks the request has exactly the
  expected numeric features before touching the model — missing,
  extra, non-numeric, or `NaN` values all return a clear 400 with the
  specific problem, not a stack trace. Pydantic models in `app/main.py`
  add a first layer of schema validation on top (wrong types return 422).
- **Drift monitoring**: `app/drift_monitor.py` records the feature values
  of every live `/predict` request and, once enough traffic has come in,
  compares their distribution against the training-time baseline using
  the Population Stability Index (PSI) — a standard drift metric. Exposed
  via `GET /monitoring/drift`, flagging each feature as `none` / `moderate`
  / `significant` drift.
- **Caching**: `app/cache.py` hashes `(model_version, features)` into a
  Redis key with a TTL, so repeated identical queries skip inference
  entirely. If Redis is unreachable, caching is silently disabled — a
  performance hit, not an outage.
- **Auditing**: `app/db.py` logs every request (features, prediction,
  model version, cache hit/miss, timestamp) to PostgreSQL. If Postgres
  is unreachable, it falls back to a local JSON-lines file — auditing
  degrades gracefully instead of blocking predictions.
- **Serving**: `app/main.py` is the FastAPI app tying it together —
  `/predict`, `/health` (reports model/cache/DB status), `/models`
  (lists registered versions), `/monitoring/drift`, and interactive
  docs at `/docs` generated automatically from the Pydantic models.
- **CI/CD**: `.github/workflows/ci.yml` runs the full test suite, then
  builds the Docker image and smoke-tests it (boots the container, hits
  `/health`) on every push to `main` and every pull request.
- **Containerization**: the `Dockerfile` trains a model at build time so
  the image is self-contained, and `docker-compose.yml` wires up the API
  with real Postgres and Redis services for local, one-command testing
  of the full stack.

## Project structure

```
ml-deployment-pipeline/
├── .github/workflows/
│   └── ci.yml                # test + Docker build/smoke-test on push
├── app/
│   ├── config.py              # all connection strings / tunables
│   ├── model_training.py       # trains + registers the classifier
│   ├── model_registry.py       # versioned save/load of model artifacts
│   ├── validation.py           # request schema validation
│   ├── drift_monitor.py        # PSI-based feature drift detection
│   ├── cache.py                 # Redis caching (graceful degradation)
│   ├── db.py                     # PostgreSQL logging (graceful degradation)
│   └── main.py                   # FastAPI app
├── tests/
│   ├── test_validation.py
│   ├── test_model_registry.py
│   └── test_api.py               # FastAPI TestClient integration tests
├── Dockerfile
├── docker-compose.yml              # API + Postgres + Redis, one command
├── render.yaml                       # Render deployment config
├── models/                            # versioned model artifacts (gitignored)
├── logs/                              # local fallback log (gitignored)
└── requirements.txt
```

## Setup (local, no Docker)

```bash
git clone https://github.com/ankitgitwork/End-to-End-ML-Model-Deployment-Pipeline.git
cd End-to-End-ML-Model-Deployment-Pipeline
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Train and register a model:**
```bash
python -m app.model_training
```

**Run the API:**
```bash
uvicorn app.main:app --reload
```
Redis and PostgreSQL are optional locally — without them, `/health`
reports `cache_available: false` / `db_available: false`, and the API
still serves predictions (just without caching/auditing).

Then open **http://localhost:8000/docs** for the interactive Swagger UI.

## Setup (full stack with Docker)

```bash
docker-compose up --build
```
This builds the API image (training a model at build time), and starts
real PostgreSQL and Redis containers alongside it — the API talks to
both automatically via the environment variables set in
`docker-compose.yml`.

## Usage

```bash
curl http://localhost:5000/health

curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"tenure_months": 3, "monthly_charges": 95,
       "total_charges": 285, "num_support_tickets": 4,
       "contract_length_months": 1}}'
# {"prediction": 1, "churn_probability": 0.92, "model_version": "v...", "cached": false}

curl http://localhost:5000/models

curl http://localhost:5000/monitoring/drift
```

**AWS deployment**: the Docker image is deployable as-is to ECS/Fargate,
Elastic Beanstalk, or an EC2 instance running Docker — point
`POSTGRES_DSN` at RDS and `REDIS_URL` at ElastiCache for managed,
production-grade backing services instead of the local containers.

## Running tests

```bash
pytest tests/
```
All 16 tests run without Redis or PostgreSQL available — `test_api.py`
exercises the real graceful-degradation fallback paths, not mocks.

## Tech stack

Python · Scikit-Learn · FastAPI · Pydantic · Docker · GitHub Actions ·
PostgreSQL (psycopg2) · Redis · pytest

## License

MIT
