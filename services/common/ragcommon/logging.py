"""Structured JSON logging.

Every record carries: timestamp, level, service, request_id (from a contextvar set by
the request middleware), message and any `extra={...}` fields. A redaction filter masks
anything that looks like an API key or bearer token so credentials never reach Loki.
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
import socket
import sys
import time
from typing import Any

from .config import SERVICE_NAME, env_str

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_REDACT_PATTERNS = [
    re.compile(r"(gsk_|sk-|sk_|AIza)[A-Za-z0-9_\-]{8,}"),           # provider API keys
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),               # bearer tokens
    re.compile(r"(?i)(api[_-]?key[\"'=:\s]+)[A-Za-z0-9._\-]{8,}"),   # key=value pairs
]

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys()) | {"message", "asctime"}


def redact(text: str) -> str:
    for pattern in _REDACT_PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) if m.lastindex else "") + "***REDACTED***", text)
    return text


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self.service = service
        self.host = socket.gethostname()

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "service": self.service,
            "instance": self.host,
            "request_id": getattr(record, "request_id", None) or request_id_var.get(),
            "logger": record.name,
            "msg": redact(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and key not in payload and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["error"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(service: str | None = None) -> logging.Logger:
    service = service or SERVICE_NAME
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(env_str("LOG_LEVEL", "INFO").upper())
    # Uvicorn's access log duplicates our request log; keep its errors only.
    for noisy in ("uvicorn.access", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("uvicorn.error").handlers[:] = []
    logging.getLogger("uvicorn").handlers[:] = []
    return logging.getLogger(service)
