"""FastAPI wiring shared by all HTTP services: request-ID middleware, request metrics,
structured access logging, /metrics, /health and a readiness hook."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import SERVICE_NAME
from .logging import request_id_var
from .metrics import HTTP_IN_FLIGHT, HTTP_LATENCY, HTTP_REQUESTS

log = logging.getLogger("access")

_SKIP_LOG = {"/metrics", "/health", "/ready"}


def instrument(app: FastAPI, readiness: Callable[[], Awaitable[dict]] | None = None) -> None:
    @app.middleware("http")
    async def _observe(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        route = request.url.path
        start = time.perf_counter()
        HTTP_IN_FLIGHT.labels(SERVICE_NAME).inc()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        except Exception:
            log.exception("unhandled error", extra={"route": route})
            return JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        finally:
            elapsed = time.perf_counter() - start
            HTTP_IN_FLIGHT.labels(SERVICE_NAME).dec()
            # Use the matched route template to keep label cardinality bounded.
            matched = request.scope.get("route")
            route_label = getattr(matched, "path", route)
            HTTP_REQUESTS.labels(SERVICE_NAME, request.method, route_label, str(status)).inc()
            HTTP_LATENCY.labels(SERVICE_NAME, request.method, route_label).observe(elapsed)
            if route not in _SKIP_LOG:
                log.info(
                    "request completed",
                    extra={"method": request.method, "route": route_label, "status": status,
                           "duration_ms": round(elapsed * 1000, 2)},
                )
            request_id_var.reset(token)

    @app.get("/metrics", include_in_schema=False)
    async def _metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health", tags=["ops"])
    async def _health() -> dict:
        return {"status": "ok", "service": SERVICE_NAME}

    @app.get("/ready", tags=["ops"])
    async def _ready() -> Response:
        if readiness is None:
            return JSONResponse({"status": "ready"})
        try:
            details = await readiness()
            return JSONResponse({"status": "ready", **details})
        except Exception as exc:  # readiness must never crash the process
            return JSONResponse({"status": "not_ready", "error": str(exc)[:300]}, status_code=503)
