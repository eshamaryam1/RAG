"""Prometheus metrics shared by all services.

Naming: rag_<area>_<what>_<unit>. Every service exposes the generic HTTP metrics below
plus its own stage metrics. Default process collectors (CPU seconds, RSS memory) give
per-replica resource usage without depending on cAdvisor.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Info

# Buckets tuned for RAG: sub-10ms cache hits up to ~60s slow LLM calls.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 30.0, 60.0)

HTTP_REQUESTS = Counter(
    "rag_http_requests_total", "HTTP requests handled", ["service", "method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "rag_http_request_duration_seconds", "HTTP request latency", ["service", "method", "route"],
    buckets=LATENCY_BUCKETS,
)
HTTP_IN_FLIGHT = Gauge("rag_http_in_flight_requests", "Requests currently being processed", ["service"])

UPSTREAM_CALLS = Counter(
    "rag_upstream_calls_total", "Outbound calls to other services", ["service", "target", "outcome"]
)
UPSTREAM_RETRIES = Counter("rag_upstream_retries_total", "Retries of outbound calls", ["service", "target"])

CACHE_EVENTS = Counter("rag_cache_events_total", "Cache lookups", ["service", "cache", "result"])

BUILD_INFO = Info("rag_service", "Service build/config information")
