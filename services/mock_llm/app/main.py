"""Simulated OpenAI-compatible LLM endpoint for infrastructure load / fault testing.

Real LLM APIs are rate limited (Groq free tier: tens of requests per minute), so they
cannot be used to measure how *our* services scale. This endpoint mimics an LLM's
latency profile (log-normal around MOCK_LATENCY_MS) and token usage, and supports
failure injection at runtime via POST /admin/config. Results obtained with it are
reported separately from real end-to-end RAG results.
"""
from __future__ import annotations

import asyncio
import math
import random
import re
import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ragcommon.app import instrument
from ragcommon.config import env_float
from ragcommon.logging import setup_logging

log = setup_logging("mock-llm")
app = FastAPI(title="Mock LLM (OpenAI-compatible)", version="1.0.0")
instrument(app)

cfg = {
    "latency_ms": env_float("MOCK_LATENCY_MS", 800.0),
    "jitter": env_float("MOCK_LATENCY_SIGMA", 0.35),
    "error_rate": env_float("MOCK_ERROR_RATE", 0.0),
    "rate_limit_rate": env_float("MOCK_429_RATE", 0.0),
    "down": False,
    "quota_exhausted": False,
    "quota_retry_after": 25.0,
}


class AdminConfig(BaseModel):
    latency_ms: float | None = None
    jitter: float | None = None
    error_rate: float | None = None
    rate_limit_rate: float | None = None
    down: bool | None = None
    quota_exhausted: bool | None = None
    quota_retry_after: float | None = None


@app.post("/admin/config")
async def admin(c: AdminConfig) -> dict:
    for k, v in c.model_dump(exclude_none=True).items():
        cfg[k] = v
    log.warning("mock LLM reconfigured", extra={"config": cfg})
    return cfg


@app.post("/v1/chat/completions")
async def chat(body: dict) -> JSONResponse:
    if cfg["down"]:
        await asyncio.sleep(0.05)
        return JSONResponse({"error": {"message": "service unavailable (simulated)"}}, status_code=503)
    if cfg["quota_exhausted"]:   # same shape as Groq's daily-quota 429
        return JSONResponse({"error": {"message": "Rate limit reached for model `mock` on tokens per day (TPD): "
                                                  "Limit 200000, Used 199990 (simulated)", "code": "rate_limit_exceeded"}},
                            status_code=429, headers={"retry-after": str(int(cfg["quota_retry_after"]))})
    r = random.random()
    if r < cfg["rate_limit_rate"]:
        return JSONResponse({"error": {"message": "rate limit (simulated)"}}, status_code=429, headers={"retry-after": "1"})
    if r < cfg["rate_limit_rate"] + cfg["error_rate"]:
        return JSONResponse({"error": {"message": "internal error (simulated)"}}, status_code=500)

    messages = body.get("messages", [])
    prompt = "\n".join(m.get("content", "") for m in messages)
    out_tokens = random.randint(60, 180)
    # Latency grows mildly with output length like a real decoder.
    mu = math.log(max(cfg["latency_ms"], 1.0) / 1000.0)
    delay = random.lognormvariate(mu, cfg["jitter"]) * (0.7 + out_tokens / 400)
    await asyncio.sleep(delay)

    user = messages[-1]["content"] if messages else ""
    m = re.search(r"\[1\] \(.*?\)\n(.{0,400})", user, re.S)   # header may itself contain ")"
    if m:
        answer = f"According to the policy wording, {m.group(1).strip()[:300]} [1]"
    else:
        answer = "INSUFFICIENT_CONTEXT"
    return JSONResponse({
        "id": f"mock-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "model": body.get("model", "mock"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": out_tokens,
                  "total_tokens": len(prompt) // 4 + out_tokens},
    })
