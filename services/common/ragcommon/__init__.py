"""Shared building blocks for every RAGOps service.

Kept deliberately small: config loading, structured JSON logging with request IDs,
Prometheus helpers, an HTTP client with timeouts + bounded retries, and FastAPI wiring.
"""
