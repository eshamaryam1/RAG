"""Embedding service (stateless, horizontally scalable).

Serves both the offline pipeline (passage embeddings during ingestion) and the online
pipeline (query embeddings), guaranteeing identical model + preprocessing on both sides.

* Dense: BAAI/bge-small-en-v1.5 via fastembed (ONNX, CPU) -- 384 dims, 512-token window.
* Sparse: Qdrant/bm25 for hybrid search.
* Optional cross-encoder reranker endpoint.
* Redis cache for query embeddings (bonus: embedding cache).
"""
from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field

from ragcommon.app import instrument
from ragcommon.cache import Cache, cache_key
from ragcommon.config import env_bool, env_int, env_str
from ragcommon.logging import setup_logging
from ragcommon.metrics import BUILD_INFO, LATENCY_BUCKETS

log = setup_logging("embedding")

MODEL_NAME = env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
SPARSE_MODEL_NAME = env_str("SPARSE_MODEL", "Qdrant/bm25")
RERANK_MODEL_NAME = env_str("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
ENABLE_RERANKER = env_bool("ENABLE_RERANKER", True)
QUERY_PREFIX = env_str("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
MAX_BATCH = env_int("EMBED_MAX_BATCH", 256)
THREADS = env_int("EMBED_THREADS", 2)
INFER_BATCH = env_int("EMBED_INFER_BATCH", 16)  # small ONNX batches bound peak memory
CACHE_TTL = env_int("EMBED_CACHE_TTL", 86400)
# Cross-encoder scoring of 20 x 512-token pairs in one ONNX batch needs several hundred MB of
# attention buffers; small batches keep peak memory flat. Concurrency is bounded and stale work
# is shed: if a request waited longer than its caller would wait, scoring it only adds load.
RERANK_BATCH = env_int("RERANK_BATCH", 4)
RERANK_CONCURRENCY = env_int("RERANK_CONCURRENCY", 1)
RERANK_QUEUE_TIMEOUT = float(os.getenv("RERANK_QUEUE_TIMEOUT", "5"))
RERANK_MAX_CHARS = env_int("RERANK_MAX_CHARS", 1200)  # ~300 tokens: head of the chunk (header + first clauses)

EMBED_LATENCY = Histogram(
    "rag_embedding_duration_seconds", "Model inference time per request", ["kind"], buckets=LATENCY_BUCKETS
)
EMBED_TEXTS = Counter("rag_embedding_texts_total", "Texts embedded", ["kind"])
RERANK_LATENCY = Histogram("rag_rerank_duration_seconds", "Cross-encoder rerank time", buckets=LATENCY_BUCKETS)
RERANK_SHED = Counter("rag_rerank_shed_total", "Rerank requests rejected because the reranker was busy")

state: dict = {}
# ONNX inference is CPU bound; run it in a small pool so the event loop stays responsive
# for health checks while a big ingestion batch is being embedded.
executor = ThreadPoolExecutor(max_workers=THREADS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from fastembed import SparseTextEmbedding, TextEmbedding

    t0 = time.perf_counter()
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH", "/models")
    state["dense"] = TextEmbedding(MODEL_NAME, cache_dir=cache_dir, threads=THREADS)
    state["sparse"] = SparseTextEmbedding(SPARSE_MODEL_NAME, cache_dir=cache_dir)
    if ENABLE_RERANKER:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        state["reranker"] = TextCrossEncoder(RERANK_MODEL_NAME, cache_dir=cache_dir, threads=THREADS)
    state["dim"] = len(next(iter(state["dense"].embed(["warmup"]))))
    state["cache"] = Cache("embedding")
    state["rerank_sem"] = asyncio.Semaphore(RERANK_CONCURRENCY)
    BUILD_INFO.info({"service": "embedding", "model": MODEL_NAME, "dim": str(state["dim"])})
    log.info("models loaded", extra={"model": MODEL_NAME, "dim": state["dim"], "load_s": round(time.perf_counter() - t0, 2)})
    yield
    await state["cache"].close()


app = FastAPI(title="Embedding service", version="1.0.0", lifespan=lifespan)


async def _ready() -> dict:
    if "dense" not in state:
        raise RuntimeError("model not loaded")
    return {"model": MODEL_NAME, "dim": state["dim"]}


instrument(app, _ready)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    kind: Literal["query", "passage"] = "passage"
    sparse: bool = False


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class EmbedResponse(BaseModel):
    model: str
    dim: int
    vectors: list[list[float]]
    sparse_vectors: list[SparseVector] | None = None
    cached: int = 0


def _dense(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in state["dense"].embed(texts, batch_size=INFER_BATCH)]


def _sparse(texts: list[str], kind: str) -> list[dict]:
    model = state["sparse"]
    it = model.query_embed(texts) if kind == "query" else model.embed(texts)
    return [{"indices": s.indices.tolist(), "values": s.values.tolist()} for s in it]


@app.post("/embed", response_model=EmbedResponse, tags=["embedding"])
async def embed(req: EmbedRequest) -> EmbedResponse:
    if len(req.texts) > MAX_BATCH:
        raise HTTPException(413, f"batch too large (max {MAX_BATCH})")
    texts = [(QUERY_PREFIX + t if req.kind == "query" else t).strip() for t in req.texts]
    loop = asyncio.get_running_loop()
    cache: Cache = state["cache"]

    # Only short query batches are cached; passages are embedded once at ingestion.
    key = cache_key("emb", MODEL_NAME, req.kind, req.sparse, texts) if req.kind == "query" else None
    if key and (hit := await cache.get(key)):
        return EmbedResponse(**hit, cached=len(texts))

    t0 = time.perf_counter()
    vectors = await loop.run_in_executor(executor, _dense, texts)
    sparse = await loop.run_in_executor(executor, _sparse, texts, req.kind) if req.sparse else None
    EMBED_LATENCY.labels(req.kind).observe(time.perf_counter() - t0)
    EMBED_TEXTS.labels(req.kind).inc(len(texts))
    result = {"model": MODEL_NAME, "dim": state["dim"], "vectors": vectors, "sparse_vectors": sparse}
    if key:
        await cache.set(key, result, CACHE_TTL)
    return EmbedResponse(**result)


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(..., min_length=1, max_length=100)


@app.post("/rerank", tags=["embedding"])
async def rerank(req: RerankRequest) -> dict:
    if "reranker" not in state:
        raise HTTPException(501, "reranker disabled")
    loop = asyncio.get_running_loop()
    docs = [d[:RERANK_MAX_CHARS] for d in req.documents]
    sem: asyncio.Semaphore = state["rerank_sem"]
    try:
        await asyncio.wait_for(sem.acquire(), timeout=RERANK_QUEUE_TIMEOUT)
    except asyncio.TimeoutError:
        RERANK_SHED.inc()
        raise HTTPException(503, "reranker busy", headers={"Retry-After": "1"})
    try:
        t0 = time.perf_counter()
        scores = await loop.run_in_executor(
            executor, lambda: [float(s) for s in state["reranker"].rerank(req.query, docs, batch_size=RERANK_BATCH)]
        )
        RERANK_LATENCY.observe(time.perf_counter() - t0)
    finally:
        sem.release()
    return {"model": RERANK_MODEL_NAME, "scores": scores}


@app.get("/info", tags=["embedding"])
async def info() -> dict:
    return {"model": MODEL_NAME, "dim": state.get("dim"), "sparse_model": SPARSE_MODEL_NAME,
            "reranker": RERANK_MODEL_NAME if "reranker" in state else None, "query_prefix": QUERY_PREFIX}
