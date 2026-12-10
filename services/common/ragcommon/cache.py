"""Thin, failure-tolerant Redis cache. If Redis is down the services keep working
(cache misses), they just lose the speed-up — caching must never become a hard dependency."""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import redis.asyncio as aioredis

from .config import SERVICE_NAME, env_bool, env_str
from .metrics import CACHE_EVENTS

log = logging.getLogger(__name__)


def cache_key(namespace: str, *parts: Any) -> str:
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]
    return f"{namespace}:{digest}"


class Cache:
    def __init__(self, name: str) -> None:
        self.name = name
        self.enabled = env_bool("CACHE_ENABLED", True)
        url = env_str("REDIS_URL", "redis://redis:6379/0")
        self._redis = aioredis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5) if self.enabled else None

    async def get(self, key: str) -> Any | None:
        if not self._redis:
            return None
        try:
            raw = await self._redis.get(key)
        except Exception as exc:
            CACHE_EVENTS.labels(SERVICE_NAME, self.name, "error").inc()
            log.warning("cache get failed", extra={"cache": self.name, "error": str(exc)})
            return None
        CACHE_EVENTS.labels(SERVICE_NAME, self.name, "hit" if raw is not None else "miss").inc()
        return json.loads(raw) if raw is not None else None

    async def set(self, key: str, value: Any, ttl: int) -> None:
        if not self._redis:
            return
        try:
            await self._redis.set(key, json.dumps(value), ex=ttl)
        except Exception as exc:
            CACHE_EVENTS.labels(SERVICE_NAME, self.name, "error").inc()
            log.warning("cache set failed", extra={"cache": self.name, "error": str(exc)})

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()
