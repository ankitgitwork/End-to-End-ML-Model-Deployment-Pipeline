"""
Central configuration for the ML deployment pipeline. All connection
strings and tunables live here, sourced from environment variables so
the same code runs unmodified in Docker/AWS with different config.
"""
import os
from dataclasses import dataclass


@dataclass
class Settings:
    # --- Model registry ---
    models_dir: str = os.getenv("MODELS_DIR", "./models")

    # --- PostgreSQL logging ---
    postgres_dsn: str = os.getenv(
        "POSTGRES_DSN", "postgresql://postgres:postgres@localhost:5432/ml_pipeline"
    )
    fallback_log_dir: str = os.getenv("FALLBACK_LOG_DIR", "./logs")
    fallback_log_file: str = os.getenv("FALLBACK_LOG_FILE", "predictions.jsonl")

    # --- Redis caching ---
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "300"))

    # --- API ---
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "5000"))
    max_payload_features: int = int(os.getenv("MAX_PAYLOAD_FEATURES", "50"))


settings = Settings()
