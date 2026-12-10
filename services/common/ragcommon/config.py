"""Environment-driven configuration helpers.

Secrets are read from Docker secrets (/run/secrets/<name>) first and fall back to
environment variables, so API keys never have to live in compose files or images.
"""
from __future__ import annotations

import os
from pathlib import Path


def env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def read_secret(name: str, env_fallback: str | None = None) -> str:
    """Read a Docker secret file, falling back to an environment variable."""
    secret_file = Path("/run/secrets") / name
    if secret_file.is_file():
        value = secret_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    file_env = os.getenv(f"{(env_fallback or name).upper()}_FILE")
    if file_env and Path(file_env).is_file():
        return Path(file_env).read_text(encoding="utf-8").strip()
    return os.getenv(env_fallback or name.upper(), "")


SERVICE_NAME = env_str("SERVICE_NAME", "unknown")
