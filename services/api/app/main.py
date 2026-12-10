"""Query API (online pipeline orchestrator) — sits behind the nginx API gateway.

POST /query : question -> retrieval service -> abstention gate -> generation service
              -> answer + source citations + per-stage timings.
POST /ingest: upload a document; it is queued (Redis Stream) for the offline ingestion
              workers, so ingestion never blocks or slows query traffic.

Controlled backpressure: each replica admits at most MAX_INFLIGHT concurrent queries
and returns 503 + Retry-After beyond that instead of queueing without bound.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import redis.asyncio as aioredis
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, ConfigDict, Field

from ragcommon.app import instrument
from ragcommon.cache import Cache, cache_key
from ragcommon.config import env_float, env_int, env_str
from ragcommon.http import ServiceClient, UpstreamError
from ragcommon.logging import request_id_var, setup_logging
from ragcommon.metrics import BUILD_INFO, LATENCY_BUCKETS

log = setup_logging("api")

RETRIEVAL_URL = env_str("RETRIEVAL_URL", "http://gateway:8002")
GENERATION_URL = env_str("GENERATION_URL", "http://gateway:8003")
REDIS_URL = env_str("REDIS_URL", "redis://redis:6379/0")
UPLOAD_DIR = Path(env_str("UPLOAD_DIR", "/data/uploads"))
RAW_DIR = Path(env_str("RAW_DIR", "/data/raw"))
STREAM = env_str("INGEST_STREAM", "ingest:jobs")
DEFAULT_COLLECTION = env_str("QDRANT_COLLECTION", "policies")
ABSTAIN_THRESHOLD = env_float("ABSTAIN_THRESHOLD", 0.55)
MAX_INFLIGHT = env_int("MAX_INFLIGHT", 64)
ANSWER_CACHE_TTL = env_int("ANSWER_CACHE_TTL", 3600)
MAX_UPLOAD_MB = env_int("MAX_UPLOAD_MB", 50)
ALLOWED_EXT = {".pdf", ".txt", ".md"}

QUERY_LATENCY = Histogram("rag_query_duration_seconds", "End-to-end query latency", ["outcome"], buckets=LATENCY_BUCKETS)
STAGE_LATENCY = Histogram("rag_query_stage_duration_seconds", "Query latency per stage", ["stage"], buckets=LATENCY_BUCKETS)
QUERIES = Counter("rag_queries_total", "Queries by outcome", ["outcome"])
ABSTAIN_REASONS = Counter("rag_abstentions_total", "Abstentions by reason", ["reason"])
REJECTED = Counter("rag_query_rejected_total", "Queries rejected by backpressure")
INFLIGHT = Gauge("rag_query_in_flight", "Queries currently in flight on this replica")
INGEST_ENQUEUED = Counter("rag_ingest_enqueued_total", "Documents enqueued for ingestion", ["source"])
ALERTS = Counter("rag_alert_notifications_total", "Alert notifications received", ["alertname", "status"])

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retrieval"] = ServiceClient(RETRIEVAL_URL, "retrieval", timeout=env_float("RETRIEVAL_TIMEOUT", 10.0))
    # No app-level retries towards generation: it already retries the LLM API itself,
    # and stacking retries would multiply load on a rate-limited provider.
    state["generation"] = ServiceClient(GENERATION_URL, "generation", timeout=env_float("GENERATION_TIMEOUT", 60.0),
                                        max_retries=env_int("GENERATION_RETRIES", 0))
    state["redis"] = aioredis.from_url(REDIS_URL, socket_timeout=2, socket_connect_timeout=2)
    state["cache"] = Cache("answer")
    state["sem"] = asyncio.Semaphore(MAX_INFLIGHT)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_INFO.info({"service": "api", "abstain_threshold": str(ABSTAIN_THRESHOLD), "max_inflight": str(MAX_INFLIGHT)})
    yield
    for k in ("retrieval", "generation"):
        await state[k].close()
    await state["cache"].close()
    await state["redis"].aclose()


app = FastAPI(
    title="RAGOps Insurance Policy QA API",
    version="1.0.0",
    description="Retrieval-Augmented Generation over UBL Insurers policy wordings.",
    lifespan=lifespan,
)


async def _ready() -> dict:
    await state["redis"].ping()
    return {"redis": "ok"}


instrument(app, _ready)


# --------------------------------------------------------------------------- query
class QueryRequest(BaseModel):
    # Only `question` is needed; every other field overrides a server default and can be omitted.
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"question": "Does motor insurance cover damage caused by flooding?"},
        {"question": "Does home insurance cover theft? What conditions apply?", "top_k": 5, "hybrid": True,
         "use_cache": False},
    ]})

    question: str = Field(..., min_length=3, max_length=1000, description="Question about the UBL policy wordings")
    top_k: int | None = Field(None, ge=1, le=20, description="Chunks to retrieve (default 5)")
    collection: str | None = Field(None, description="Override the Qdrant collection (experiments only; default `policies`)")
    hybrid: bool | None = Field(None, description="Dense + BM25 hybrid search (default: server setting)")
    rerank: bool | None = Field(None, description="Cross-encoder reranking (slower on CPU; default off)")
    abstain_threshold: float | None = Field(None, ge=0.0, le=1.0,
                                            description="Override the similarity abstention threshold (default 0.55)")
    use_cache: bool = Field(True, description="Allow cached answers")


class Source(BaseModel):
    ref: int
    doc_name: str
    product: str | None
    page: int | None
    section: str | None
    score: float
    snippet: str


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    sources: list[Source]
    retrieved: list[dict]
    contexts: list[str]
    top_score: float
    timings_ms: dict[str, float]
    usage: dict[str, int] = {}
    cost_usd: float = 0.0
    model: str | None = None
    cached: bool = False


def _sources(chunks: list[dict], cited: list[int]) -> list[Source]:
    refs = cited or list(range(1, len(chunks) + 1))
    out = []
    for r in refs:
        c = chunks[r - 1]
        out.append(Source(ref=r, doc_name=c["doc_name"], product=c.get("product"), page=c.get("page"),
                          section=c.get("section"), score=round(c.get("rerank_score") or c["score"], 4),
                          snippet=re.sub(r"\s+", " ", c["text"])[:240]))
    return out


@app.post("/query", response_model=QueryResponse, tags=["query"])
async def query(req: QueryRequest) -> QueryResponse:
    sem: asyncio.Semaphore = state["sem"]
    if sem.locked():
        REJECTED.inc()
        QUERIES.labels("rejected").inc()
        raise HTTPException(503, "server busy, retry later", headers={"Retry-After": "1"})
    async with sem:
        INFLIGHT.inc()
        try:
            return await _answer(req)
        finally:
            INFLIGHT.dec()


async def _answer(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    rid = request_id_var.get()
    question = req.question.strip()
    threshold = ABSTAIN_THRESHOLD if req.abstain_threshold is None else req.abstain_threshold
    params = {"top_k": req.top_k, "collection": req.collection, "hybrid": req.hybrid, "rerank": req.rerank,
              "threshold": threshold}
    key = cache_key("ans", question.lower(), params)
    if req.use_cache and (hit := await state["cache"].get(key)):
        QUERIES.labels("cached").inc()
        return QueryResponse(**{**hit, "request_id": rid, "cached": True,
                                "timings_ms": {"total": (time.perf_counter() - t0) * 1000}})

    search_payload = {"query": question, "use_cache": req.use_cache}
    for k in ("top_k", "collection", "hybrid", "rerank"):
        if getattr(req, k) is not None:
            search_payload[k] = getattr(req, k)
    try:
        ret = await state["retrieval"].post_json("/search", search_payload)
    except UpstreamError as exc:
        if exc.status == 404:   # bad request parameter (unknown collection), not an outage
            raise HTTPException(404, f"collection '{req.collection}' does not exist") from exc
        QUERIES.labels("error").inc()
        QUERY_LATENCY.labels("error").observe(time.perf_counter() - t0)
        log.error("retrieval failed", extra={"error": str(exc), "stage": "retrieval"})
        raise HTTPException(503, "retrieval temporarily unavailable, please retry") from exc
    t_ret = time.perf_counter()
    chunks = ret["chunks"]
    top = float(ret.get("top_dense_score", 0.0))
    timings = {f"retrieval_{k}": v for k, v in ret.get("timings_ms", {}).items()}
    timings["retrieval"] = (t_ret - t0) * 1000
    STAGE_LATENCY.labels("retrieval").observe(t_ret - t0)
    for stage in ("embed", "qdrant", "rerank"):
        if stage in ret.get("timings_ms", {}):
            STAGE_LATENCY.labels(stage).observe(ret["timings_ms"][stage] / 1000)

    retrieved = [{"id": c["id"], "doc_name": c["doc_name"], "page": c.get("page"), "section": c.get("section"),
                  "score": c["score"], "dense_score": c.get("dense_score"), "rerank_score": c.get("rerank_score")}
                 for c in chunks]
    base = dict(request_id=rid, question=question, retrieved=retrieved, contexts=[c["text"] for c in chunks],
                top_score=top)

    # Abstention gate 1: nothing similar enough was retrieved -> do not even call the LLM.
    if not chunks or top < threshold:
        reason = "no_relevant_context"
        ABSTAIN_REASONS.labels(reason).inc()
        QUERIES.labels("abstained").inc()
        timings["total"] = (time.perf_counter() - t0) * 1000
        QUERY_LATENCY.labels("abstained").observe(timings["total"] / 1000)
        log.info("query abstained", extra={"reason": reason, "top_score": round(top, 4), "threshold": threshold,
                                           "duration_ms": round(timings["total"], 1)})
        resp = QueryResponse(**base, answer=("I could not find information about this in the indexed insurance "
                                             "policy documents, so I cannot answer it."),
                             abstained=True, abstain_reason=reason, sources=[], timings_ms=timings)
        if req.use_cache:
            await state["cache"].set(key, resp.model_dump(exclude={"cached"}), ANSWER_CACHE_TTL)
        return resp

    gen_payload = {"question": question, "contexts": [{"text": c["text"], "doc_name": c["doc_name"],
                                                       "page": c.get("page"), "section": c.get("section")}
                                                      for c in chunks]}
    try:
        gen = await state["generation"].post_json("/generate", gen_payload)
    except UpstreamError as exc:
        QUERIES.labels("error").inc()
        QUERY_LATENCY.labels("error").observe(time.perf_counter() - t0)
        log.error("generation failed", extra={"error": str(exc), "stage": "generation", "status": exc.status})
        raise HTTPException(503, "answer generation temporarily unavailable (LLM API), please retry later",
                            headers={"Retry-After": exc.retry_after or "5"}) from exc
    t_gen = time.perf_counter()
    timings["generation"] = (t_gen - t_ret) * 1000
    timings["llm"] = gen.get("latency_ms", 0.0)
    STAGE_LATENCY.labels("generation").observe(t_gen - t_ret)
    STAGE_LATENCY.labels("llm").observe(timings["llm"] / 1000)

    abstained = bool(gen["abstained"])
    outcome = "abstained" if abstained else "answered"
    if abstained:
        ABSTAIN_REASONS.labels("llm_insufficient_context").inc()
    QUERIES.labels(outcome).inc()
    timings["total"] = (time.perf_counter() - t0) * 1000
    QUERY_LATENCY.labels(outcome).observe(timings["total"] / 1000)
    log.info("query answered", extra={
        "outcome": outcome, "top_score": round(top, 4), "retrieved_doc_ids": [f"{c['doc_name']}#p{c.get('page')}" for c in chunks],
        "cited": gen.get("cited"), "tokens": gen.get("usage"), "cost_usd": gen.get("cost_usd"),
        "timings_ms": {k: round(v, 1) for k, v in timings.items()}, "duration_ms": round(timings["total"], 1),
    })
    resp = QueryResponse(**base, answer=gen["answer"], abstained=abstained,
                         abstain_reason="llm_insufficient_context" if abstained else None,
                         sources=[] if abstained else _sources(chunks, gen.get("cited", [])),
                         timings_ms=timings, usage=gen.get("usage", {}), cost_usd=gen.get("cost_usd", 0.0),
                         model=gen.get("model"))
    if req.use_cache:
        await state["cache"].set(key, resp.model_dump(exclude={"cached"}), ANSWER_CACHE_TTL)
    return resp


# --------------------------------------------------------------------------- ingestion
async def _enqueue(path: Path, filename: str, collection: str, chunk_size: int | None, overlap: float | None,
                   source: str) -> str:
    job = {"job_id": uuid.uuid4().hex, "path": str(path), "filename": filename, "collection": collection,
           "attempt": "0", "request_id": request_id_var.get(), "enqueued_at": str(time.time())}
    if chunk_size:
        job["chunk_size"] = str(chunk_size)
    if overlap is not None:
        job["chunk_overlap"] = str(overlap)
    await state["redis"].xadd(STREAM, job)
    INGEST_ENQUEUED.labels(source).inc()
    log.info("document enqueued", extra={"job_id": job["job_id"], "doc_name": filename, "collection": collection})
    return job["job_id"]


@app.post("/ingest", tags=["ingestion"], status_code=202)
async def ingest(file: UploadFile = File(...), collection: str = Form(DEFAULT_COLLECTION),
                 chunk_size: int | None = Form(None), chunk_overlap: float | None = Form(None)) -> dict:
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in ALLOWED_EXT:
        raise HTTPException(415, f"unsupported file type; allowed: {sorted(ALLOWED_EXT)}")
    data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
    sha = hashlib.sha256(data).hexdigest()
    dest = UPLOAD_DIR / f"{sha[:12]}_{name}"
    dest.write_bytes(data)
    job_id = await _enqueue(dest, name, collection, chunk_size, chunk_overlap, "upload")
    return {"status": "queued", "job_id": job_id, "doc_name": name, "sha256": sha, "collection": collection}


class ReindexRequest(BaseModel):
    collection: str = DEFAULT_COLLECTION
    chunk_size: int | None = Field(None, ge=64, le=2048)
    chunk_overlap: float | None = Field(None, ge=0.0, le=0.5)


@app.post("/ingest/reindex", tags=["ingestion"], status_code=202)
async def reindex(req: ReindexRequest) -> dict:
    """Queue every document in the dataset snapshot (data/raw) for (re)indexing into a
    collection, optionally with different chunking parameters (used by experiments)."""
    files = sorted(p for p in RAW_DIR.iterdir() if p.suffix.lower() in ALLOWED_EXT)
    jobs = [await _enqueue(p, p.name, req.collection, req.chunk_size, req.chunk_overlap, "reindex") for p in files]
    return {"status": "queued", "collection": req.collection, "documents": len(jobs), "job_ids": jobs}


@app.get("/ingest/status", tags=["ingestion"])
async def ingest_status(collection: str = DEFAULT_COLLECTION) -> dict:
    r = state["redis"]
    registry = {k.decode(): json.loads(v) for k, v in (await r.hgetall(f"registry:{collection}")).items()}
    failures = [json.loads(x) for x in await r.lrange("ingest:failures", 0, 19)]
    try:
        groups = await r.xinfo_groups(STREAM)
        pending = sum(g.get("pending", 0) for g in groups)
        lag = sum((g.get("lag") or 0) for g in groups)
    except Exception:
        pending, lag = 0, 0
    return {"collection": collection, "documents": registry, "queue": {"pending": pending, "lag": lag},
            "recent_failures": failures}


# --------------------------------------------------------------------------- alerts
@app.post("/internal/alerts", tags=["ops"], include_in_schema=False)
async def alert_webhook(request: Request) -> JSONResponse:
    """Alertmanager webhook receiver: alerts become structured log lines in Loki."""
    body = await request.json()
    for a in body.get("alerts", []):
        name = a.get("labels", {}).get("alertname", "unknown")
        ALERTS.labels(name, a.get("status", "unknown")).inc()
        log.warning("ALERT %s %s", name, a.get("status"), extra={
            "alertname": name, "alert_status": a.get("status"), "severity": a.get("labels", {}).get("severity"),
            "summary": a.get("annotations", {}).get("summary")})
    return JSONResponse({"received": len(body.get("alerts", []))})
