"""Resilient service-to-service HTTP client.

* Per-call timeouts (connect + total).
* Bounded retries with exponential backoff and jitter for connection errors, timeouts,
  429 and 5xx. Retries go back through the load balancer, so a dead replica is skipped.
* Propagates X-Request-ID so one query can be followed across every service in Loki.
"""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

import httpx

from .config import SERVICE_NAME, env_float, env_int
from .logging import request_id_var
from .metrics import UPSTREAM_CALLS, UPSTREAM_RETRIES

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class UpstreamError(Exception):
    def __init__(self, target: str, message: str, status: int | None = None, retry_after: str | None = None) -> None:
        super().__init__(f"{target}: {message}")
        self.target = target
        self.status = status
        self.retry_after = retry_after   # upstream's Retry-After, to pass on to the client


class ServiceClient:
    def __init__(
        self,
        base_url: str,
        target: str,
        timeout: float | None = None,
        max_retries: int | None = None,
        backoff_base: float | None = None,
    ) -> None:
        self.target = target
        self.max_retries = max_retries if max_retries is not None else env_int("HTTP_MAX_RETRIES", 2)
        self.backoff_base = backoff_base if backoff_base is not None else env_float("HTTP_BACKOFF_BASE", 0.2)
        total = timeout if timeout is not None else env_float("HTTP_TIMEOUT", 10.0)
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(total, connect=min(2.0, total)),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def post_json(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        return await self._request("POST", path, json=payload, timeout=timeout)

    async def get_json(self, path: str, timeout: float | None = None) -> dict[str, Any]:
        return await self._request("GET", path, timeout=timeout)

    async def _request(self, method: str, path: str, timeout: float | None = None, **kwargs: Any) -> dict[str, Any]:
        headers = {"X-Request-ID": request_id_var.get()}
        last_error: str = "unknown error"
        last_status: int | None = None
        retry_after: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.request(
                    method, path, headers=headers, timeout=timeout or httpx.USE_CLIENT_DEFAULT, **kwargs
                )
                if resp.status_code < 400:
                    UPSTREAM_CALLS.labels(SERVICE_NAME, self.target, "ok").inc()
                    return resp.json()
                last_status = resp.status_code
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                retry_after = resp.headers.get("retry-after")
                if resp.status_code not in RETRYABLE_STATUS:
                    UPSTREAM_CALLS.labels(SERVICE_NAME, self.target, "client_error").inc()
                    raise UpstreamError(self.target, last_error, resp.status_code)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                last_status, retry_after = None, None
            if attempt < self.max_retries:
                UPSTREAM_RETRIES.labels(SERVICE_NAME, self.target).inc()
                delay = self.backoff_base * (2 ** attempt) * (0.5 + random.random())
                log.warning(
                    "upstream call failed, retrying",
                    extra={"target": self.target, "attempt": attempt + 1, "error": last_error, "delay_s": round(delay, 3)},
                )
                await asyncio.sleep(delay)
        UPSTREAM_CALLS.labels(SERVICE_NAME, self.target, "error").inc()
        raise UpstreamError(self.target, f"failed after {self.max_retries + 1} attempts: {last_error}", last_status,
                            retry_after)
