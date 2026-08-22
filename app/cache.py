"""
Redis caching for prediction results: identical feature payloads within
the TTL window are served from cache instead of re-running inference,
cutting redundant model calls and reducing response latency for
frequent/repeated queries.

If Redis is unreachable, the cache is transparently disabled rather
than failing requests — caching is a performance optimization, not a
correctness requirement, so its absence should degrade latency, not
availability.
"""
import hashlib
import json
from typing import Optional

import redis

from app.config import settings


class PredictionCache:
    def __init__(self):
        self._available = False
        try:
            self._client = redis.from_url(settings.redis_url, socket_connect_timeout=1.5)
            self._client.ping()
            self._available = True
        except redis.RedisError:
            self._client = None

    @property
    def available(self) -> bool:
        return self._available

    @staticmethod
    def _key(model_version: str, features: list) -> str:
        payload = json.dumps({"version": model_version, "features": features}, sort_keys=True)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        return f"prediction:{digest}"

    def get(self, model_version: str, features: list) -> Optional[dict]:
        if not self._available:
            return None
        try:
            raw = self._client.get(self._key(model_version, features))
            return json.loads(raw) if raw else None
        except redis.RedisError:
            self._available = False
            return None

    def set(self, model_version: str, features: list, result: dict):
        if not self._available:
            return
        try:
            self._client.setex(
                self._key(model_version, features),
                settings.cache_ttl_seconds,
                json.dumps(result),
            )
        except redis.RedisError:
            self._available = False
