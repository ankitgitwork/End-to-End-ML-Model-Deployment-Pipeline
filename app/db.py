"""
Logs incoming requests and prediction results to PostgreSQL for
auditing and analysis — which model version served which input, what
it predicted, and whether it was served from cache. Falls back to a
local JSON-lines file if Postgres is unreachable, so the API keeps
serving predictions even when the audit database is down (auditability
degrades; availability doesn't).
"""
import json
import os
from datetime import datetime, timezone
from typing import Optional

import psycopg2
import psycopg2.extras

from app.config import settings

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_log (
    id SERIAL PRIMARY KEY,
    model_version TEXT NOT NULL,
    features JSONB NOT NULL,
    prediction JSONB NOT NULL,
    served_from_cache BOOLEAN NOT NULL DEFAULT FALSE,
    requested_at TIMESTAMPTZ NOT NULL
);
"""


class PredictionLogger:
    def __init__(self):
        self._available = False
        self._conn = None
        self._connect()

        if not self._available:
            os.makedirs(settings.fallback_log_dir, exist_ok=True)
            self._fallback_path = os.path.join(
                settings.fallback_log_dir, settings.fallback_log_file,
            )

    def _connect(self):
        try:
            self._conn = psycopg2.connect(settings.postgres_dsn, connect_timeout=2)
            self._conn.autocommit = True
            with self._conn.cursor() as cur:
                cur.execute(CREATE_TABLE_SQL)
            self._available = True
        except psycopg2.OperationalError:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def log(
        self,
        model_version: str,
        features: dict,
        prediction: dict,
        served_from_cache: bool = False,
    ):
        timestamp = datetime.now(timezone.utc)

        if self._available:
            try:
                with self._conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO prediction_log
                            (model_version, features, prediction, served_from_cache, requested_at)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (
                            model_version,
                            psycopg2.extras.Json(features),
                            psycopg2.extras.Json(prediction),
                            served_from_cache,
                            timestamp,
                        ),
                    )
                return
            except psycopg2.OperationalError:
                self._available = False
                os.makedirs(settings.fallback_log_dir, exist_ok=True)
                self._fallback_path = os.path.join(
                    settings.fallback_log_dir, settings.fallback_log_file,
                )

        entry = {
            "model_version": model_version,
            "features": features,
            "prediction": prediction,
            "served_from_cache": served_from_cache,
            "requested_at": timestamp.isoformat(),
        }
        with open(self._fallback_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
