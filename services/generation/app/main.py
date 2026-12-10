"""Generation service (stateless, horizontally scalable).

Builds a grounded prompt from retrieved chunks, calls any OpenAI-compatible chat API
(Groq by default; a simulated endpoint for load tests), and returns an answer with
numbered source citations. Implements:

* bounded retries with exponential backoff, honouring Retry-After on 429;
* a per-replica concurrency limit (backpressure towards the rate-limited LLM API);
* a small circuit breaker so a dead LLM API fails fast instead of piling up requests;
* token + estimated cost accounting and LLM failure metrics.
"""
from __future__ import annotations

import asyncio
import random
import re
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field

from ragcommon.app import instrument
from ragcommon.config import env_float, env_int, env_str, read_secret
from ragcommon.logging import setup_logging
from ragcommon.metrics import BUILD_INFO, LATENCY_BUCKETS

log = setup_logging("generation")

LLM_BASE_URL = env_str("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
LLM_MODEL = env_str("LLM_MODEL", "openai/gpt-oss-20b")
LLM_PROVIDER = env_str("LLM_PROVIDER", "groq")
LLM_TIMEOUT = env_float("LLM_TIMEOUT", 30.0)
LLM_MAX_RETRIES = env_int("LLM_MAX_RETRIES", 3)
LLM_MAX_CONCURRENCY = env_int("LLM_MAX_CONCURRENCY", 16)
LLM_QUEUE_TIMEOUT = env_float("LLM_QUEUE_TIMEOUT", 10.0)
LLM_TEMPERATURE = env_float("LLM_TEMPERATURE", 0.0)
LLM_MAX_TOKENS = env_int("LLM_MAX_TOKENS", 768)
# Reasoning models (gpt-oss on Groq) spend hidden reasoning tokens out of max_tokens and the
# per-minute token quota; "low" keeps answers fast and cheap. Empty = provider default.
LLM_REASONING_EFFORT = env_str("LLM_REASONING_EFFORT", "low")
PRICE_IN = env_float("LLM_PRICE_INPUT_PER_M", 0.10)    # USD per 1M input tokens (assumed Groq on-demand rate)
PRICE_OUT = env_float("LLM_PRICE_OUTPUT_PER_M", 0.50)  # USD per 1M output tokens
CB_THRESHOLD = env_int("CIRCUIT_BREAKER_THRESHOLD", 5)
CB_COOLDOWN = env_float("CIRCUIT_BREAKER_COOLDOWN", 20.0)
LLM_MAX_RETRY_WAIT = env_float("LLM_MAX_RETRY_WAIT", 20.0)     # longer Retry-After => do not retry in-request
QUOTA_COOLDOWN = env_float("LLM_QUOTA_COOLDOWN", 300.0)        # breaker open time when a quota 429 has no Retry-After
ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"
ABSTAIN_MESSAGE = ("I could not find enough information in the indexed insurance policy documents "
                   "to answer this question reliably.")

LLM_LATENCY = Histogram("rag_llm_duration_seconds", "LLM API call latency (incl. retries)", ["model"], buckets=LATENCY_BUCKETS)
LLM_CALLS = Counter("rag_llm_requests_total", "LLM API calls", ["model", "outcome"])
LLM_RETRIES = Counter("rag_llm_retries_total", "LLM API retries", ["model", "reason"])
TOKENS = Counter("rag_llm_tokens_total", "Tokens consumed", ["model", "type"])
COST = Counter("rag_llm_cost_usd_total", "Estimated LLM API cost (USD)", ["model"])
ABSTAINED = Counter("rag_generation_abstentions_total", "Answers where the LLM abstained")
QUEUE_WAIT = Histogram("rag_llm_queue_wait_seconds", "Time waiting for an LLM concurrency slot", buckets=LATENCY_BUCKETS)
CB_OPEN = Gauge("rag_llm_circuit_open", "1 when the LLM circuit breaker is open")
REJECTED = Counter("rag_llm_rejected_total", "Requests rejected before calling the LLM", ["reason"])
# Provider quota as reported by the x-ratelimit-* response headers (Groq/OpenAI): documents
# the real rate limits of the account instead of relying on published tables.
RATELIMIT = Gauge("rag_llm_ratelimit", "Provider rate-limit headers", ["model", "kind"])
_RL_HEADERS = {"x-ratelimit-limit-requests": "limit_requests", "x-ratelimit-remaining-requests": "remaining_requests",
               "x-ratelimit-limit-tokens": "limit_tokens", "x-ratelimit-remaining-tokens": "remaining_tokens"}


def _record_ratelimit(resp: httpx.Response, model: str) -> None:
    for header, kind in _RL_HEADERS.items():
        value = resp.headers.get(header)
        if value is not None:
            try:
                RATELIMIT.labels(model, kind).set(float(value))
            except ValueError:
                pass

SYSTEM_PROMPT = f"""You are an insurance policy assistant for UBL Insurers policy wordings.
Answer the user's question using ONLY the numbered context passages provided.

Rules:
1. Every factual statement must be supported by the context. Cite passages inline as [1], [2], ...
2. If the context does not contain the information needed to answer, reply with exactly: {ABSTAIN_TOKEN}
   Do this also for questions unrelated to the insurance policies. Do not use outside knowledge.
3. If the context answers only part of the question, answer that part, cite it, and say what is not covered.
4. Be concise and specific: name the policy (motor, home, travel, personal accident) and quote limits,
   conditions or exclusions when relevant. Use short bullet points for lists.
"""


class _Breaker:
    def __init__(self) -> None:
        self.failures = 0
        self.open_until = 0.0

    def allow(self) -> bool:
        if time.monotonic() < self.open_until:
            return False
        return True

    def success(self) -> None:
        self.failures = 0
        CB_OPEN.set(0)

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= CB_THRESHOLD:
            self.open_until = time.monotonic() + CB_COOLDOWN
            CB_OPEN.set(1)
            log.error("circuit breaker opened", extra={"cooldown_s": CB_COOLDOWN, "failures": self.failures})

    def trip(self, seconds: float) -> None:
        """Open immediately for a provider-stated period (e.g. daily quota exhausted)."""
        self.open_until = time.monotonic() + seconds
        CB_OPEN.set(1)
        log.error("circuit breaker opened: provider quota exhausted", extra={"cooldown_s": round(seconds, 1)})

    def remaining(self) -> int:
        return max(1, int(self.open_until - time.monotonic()))


class QuotaExhausted(Exception):
    """429 that retrying within this request cannot fix (daily quota, or a wait beyond the retry budget)."""

    def __init__(self, wait_s: float, detail: str) -> None:
        super().__init__(detail)
        self.wait_s = wait_s


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = read_secret("llm_api_key", "LLM_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    state["client"] = httpx.AsyncClient(
        base_url=LLM_BASE_URL, headers=headers,
        timeout=httpx.Timeout(LLM_TIMEOUT, connect=5.0),
        limits=httpx.Limits(max_connections=LLM_MAX_CONCURRENCY * 2),
    )
    state["sem"] = asyncio.Semaphore(LLM_MAX_CONCURRENCY)
    state["breaker"] = _Breaker()
    state["has_key"] = bool(api_key)
    BUILD_INFO.info({"service": "generation", "model": LLM_MODEL, "provider": LLM_PROVIDER, "base_url": LLM_BASE_URL})
    log.info("generation ready", extra={"model": LLM_MODEL, "provider": LLM_PROVIDER, "api_key_configured": bool(api_key)})
    yield
    await state["client"].aclose()


app = FastAPI(title="Generation service", version="1.0.0", lifespan=lifespan)


async def _ready() -> dict:
    return {"model": LLM_MODEL, "provider": LLM_PROVIDER, "api_key_configured": state.get("has_key", False),
            "circuit_open": not state["breaker"].allow()}


instrument(app, _ready)


class Context(BaseModel):
    text: str
    doc_name: str = ""
    page: int | None = None
    section: str | None = None


class GenerateRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    contexts: list[Context] = Field(default_factory=list)
    max_tokens: int | None = Field(None, ge=16, le=2048)
    model: str | None = None


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    cited: list[int]
    model: str
    usage: dict[str, int]
    cost_usd: float
    latency_ms: float
    attempts: int


def build_messages(question: str, contexts: list[Context]) -> list[dict]:
    blocks = []
    for i, c in enumerate(contexts, 1):
        where = c.doc_name.replace("-", " ").replace(".pdf", "")
        meta = f"{where}, page {c.page}" + (f", section: {c.section}" if c.section else "")
        blocks.append(f"[{i}] ({meta})\n{c.text.strip()}")
    context_text = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    user = f"Context passages:\n\n{context_text}\n\nQuestion: {question}\n\nAnswer (with [n] citations):"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _quota_wait(resp: httpx.Response) -> float | None:
    """Seconds until a 429 can succeed, if that is longer than this request can wait."""
    try:
        wait = float(resp.headers.get("retry-after") or 0)
    except ValueError:
        wait = 0.0
    body = resp.text[:500].lower()
    daily = "per day" in body or "(tpd)" in body or "(rpd)" in body
    if daily or wait > LLM_MAX_RETRY_WAIT:
        return min(wait if wait > 0 else QUOTA_COOLDOWN, 3600.0)
    return None


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    header = resp.headers.get("retry-after")
    try:
        if header:
            return min(float(header), 20.0)
    except ValueError:
        pass
    return min(0.5 * (2 ** attempt) * (0.5 + random.random()), 10.0)


async def call_llm(messages: list[dict], model: str, max_tokens: int) -> tuple[dict, int]:
    client: httpx.AsyncClient = state["client"]
    payload = {"model": model, "messages": messages, "temperature": LLM_TEMPERATURE, "max_tokens": max_tokens}
    if LLM_REASONING_EFFORT and "gpt-oss" in model:
        payload["reasoning_effort"] = LLM_REASONING_EFFORT
    last_err = "unknown"
    for attempt in range(LLM_MAX_RETRIES + 1):
        try:
            resp = await client.post("/chat/completions", json=payload)
            _record_ratelimit(resp, model)
            if resp.status_code == 200:
                return resp.json(), attempt + 1
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code == 429 and (wait := _quota_wait(resp)) is not None:
                LLM_CALLS.labels(model, "quota_exhausted").inc()
                raise QuotaExhausted(wait, last_err)
            if resp.status_code in (429, 500, 502, 503, 504):
                reason = "rate_limited" if resp.status_code == 429 else "server_error"
                delay = _retry_after(resp, attempt)
            else:  # 400/401/404: retrying will not help
                LLM_CALLS.labels(model, "client_error").inc()
                raise HTTPException(502, f"LLM API rejected the request: {last_err}")
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            reason, last_err = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection", f"{type(exc).__name__}"
            delay = min(0.5 * (2 ** attempt) * (0.5 + random.random()), 10.0)
        if attempt < LLM_MAX_RETRIES:
            LLM_RETRIES.labels(model, reason).inc()
            log.warning("LLM call failed, retrying", extra={"attempt": attempt + 1, "reason": reason,
                                                            "error": last_err, "delay_s": round(delay, 2)})
            await asyncio.sleep(delay)
    LLM_CALLS.labels(model, "error").inc()
    raise RuntimeError(f"LLM API failed after {LLM_MAX_RETRIES + 1} attempts: {last_err}")


@app.post("/generate", response_model=GenerateResponse, tags=["generation"])
async def generate(req: GenerateRequest) -> GenerateResponse:
    model = req.model or LLM_MODEL
    breaker: _Breaker = state["breaker"]
    if not breaker.allow():
        REJECTED.labels("circuit_open").inc()
        raise HTTPException(503, "LLM API temporarily unavailable (circuit open)", headers={"Retry-After": str(breaker.remaining())})

    messages = build_messages(req.question, req.contexts)
    t_wait = time.perf_counter()
    try:
        await asyncio.wait_for(state["sem"].acquire(), timeout=LLM_QUEUE_TIMEOUT)
    except asyncio.TimeoutError:
        REJECTED.labels("overloaded").inc()
        raise HTTPException(503, "generation overloaded, retry later", headers={"Retry-After": "2"})
    QUEUE_WAIT.observe(time.perf_counter() - t_wait)

    t0 = time.perf_counter()
    try:
        data, attempts = await call_llm(messages, model, req.max_tokens or LLM_MAX_TOKENS)
        breaker.success()
    except HTTPException:
        raise
    except QuotaExhausted as exc:
        # Retrying cannot help until the provider's window resets: fail this request fast and
        # stop sending until then, instead of holding every request for the full retry budget.
        breaker.trip(exc.wait_s)
        log.error("LLM quota exhausted", extra={"error": str(exc)[:300], "model": model, "wait_s": exc.wait_s})
        raise HTTPException(503, "LLM provider quota exhausted, retry later",
                            headers={"Retry-After": str(int(exc.wait_s))}) from exc
    except Exception as exc:
        breaker.failure()
        log.error("LLM API failure", extra={"error": str(exc)[:300], "model": model})
        raise HTTPException(503, "LLM API unavailable, please retry later") from exc
    finally:
        state["sem"].release()
    latency = time.perf_counter() - t0

    text = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage") or {}
    p_tok, c_tok = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    cost = p_tok / 1e6 * PRICE_IN + c_tok / 1e6 * PRICE_OUT
    LLM_LATENCY.labels(model).observe(latency)
    LLM_CALLS.labels(model, "ok").inc()
    TOKENS.labels(model, "input").inc(p_tok)
    TOKENS.labels(model, "output").inc(c_tok)
    COST.labels(model).inc(cost)

    abstained = ABSTAIN_TOKEN in text[:200] or not req.contexts
    if abstained:
        ABSTAINED.inc()
        text = ABSTAIN_MESSAGE
    cited = sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", text) if 0 < int(n) <= len(req.contexts)})
    log.info("generation done", extra={"model": model, "prompt_tokens": p_tok, "completion_tokens": c_tok,
                                        "cost_usd": round(cost, 7), "latency_ms": round(latency * 1000, 1),
                                        "abstained": abstained, "attempts": attempts})
    return GenerateResponse(answer=text, abstained=abstained, cited=cited, model=model,
                            usage={"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
                            cost_usd=cost, latency_ms=latency * 1000, attempts=attempts)
