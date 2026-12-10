"""Retrieval service (stateless, horizontally scalable).

query -> embedding service (query embedding) -> Qdrant (dense or hybrid dense+BM25 with
RRF fusion) -> optional cross-encoder rerank -> top-k chunks with scores and citations.

Records retrieval statistics (top score, result count, empty results, per-stage latency)
and polls Qdrant collection/cluster statistics for the dashboards.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient, models

from ragcommon.app import instrument
from ragcommon.cache import Cache, cache_key
from ragcommon.config import env_bool, env_float, env_int, env_str
from ragcommon.http import ServiceClient, UpstreamError
from ragcommon.logging import setup_logging
from ragcommon.metrics import BUILD_INFO, LATENCY_BUCKETS

log = setup_logging("retrieval")

QDRANT_URL = env_str("QDRANT_URL", "http://gateway:6333")
EMBEDDING_URL = env_str("EMBEDDING_URL", "http://gateway:8001")
DEFAULT_COLLECTION = env_str("QDRANT_COLLECTION", "policies")
DEFAULT_TOP_K = env_int("TOP_K", 5)
DEFAULT_HYBRID = env_bool("HYBRID_SEARCH", False)
DEFAULT_RERANK = env_bool("RERANK", False)
RERANK_CANDIDATES = env_int("RERANK_CANDIDATES", 10)   # CPU cross-encoder cost grows with n x len^2
CACHE_TTL = env_int("RETRIEVAL_CACHE_TTL", 600)
QDRANT_TIMEOUT = env_float("QDRANT_TIMEOUT", 5.0)
STATS_INTERVAL = env_int("QDRANT_STATS_INTERVAL", 15)
READ_CONSISTENCY = env_str("QDRANT_READ_CONSISTENCY", "1")  # 1 replica answer is enough (availability)

QDRANT_LATENCY = Histogram("rag_qdrant_query_duration_seconds", "Qdrant query latency", ["mode"], buckets=LATENCY_BUCKETS)
EMBED_CALL_LATENCY = Histogram("rag_retrieval_embed_duration_seconds", "Query embedding call latency", buckets=LATENCY_BUCKETS)
RERANK_CALL_LATENCY = Histogram("rag_retrieval_rerank_duration_seconds", "Rerank call latency", buckets=LATENCY_BUCKETS)
TOP_SCORE = Histogram("rag_retrieval_top_score", "Best dense similarity per query",
                      buckets=(0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0))
RESULTS = Histogram("rag_retrieval_results", "Chunks returned per query", buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20))
EMPTY = Counter("rag_retrieval_empty_total", "Queries that returned no chunks")
ERRORS = Counter("rag_retrieval_errors_total", "Retrieval failures", ["stage"])
Q_POINTS = Gauge("rag_qdrant_points", "Points in collection", ["collection"])
Q_INDEXED = Gauge("rag_qdrant_indexed_vectors", "Indexed vectors in collection", ["collection"])
Q_SEGMENTS = Gauge("rag_qdrant_segments", "Segments in collection", ["collection"])
Q_BYTES = Gauge("rag_qdrant_estimated_vector_bytes", "Estimated dense vector storage incl. replicas", ["collection"])
Q_PEERS = Gauge("rag_qdrant_cluster_peers", "Peers in the Qdrant cluster")
Q_SHARDS_ACTIVE = Gauge("rag_qdrant_active_shard_replicas", "Active shard replicas", ["collection"])
Q_SHARDS_DEAD = Gauge("rag_qdrant_dead_shard_replicas", "Dead/partial shard replicas", ["collection"])

state: dict = {}


async def _stats_loop() -> None:
    client: AsyncQdrantClient = state["qdrant"]
    raw = httpx.AsyncClient(base_url=QDRANT_URL, timeout=5)
    while True:
        try:
            cols = await client.get_collections()
            for c in cols.collections:
                info = await client.get_collection(c.name)
                points = info.points_count or 0
                Q_POINTS.labels(c.name).set(points)
                Q_INDEXED.labels(c.name).set(info.indexed_vectors_count or 0)
                Q_SEGMENTS.labels(c.name).set(info.segments_count or 0)
                params = info.config.params
                dense = params.vectors.get("dense") if isinstance(params.vectors, dict) else params.vectors
                dim = dense.size if dense else 0
                Q_BYTES.labels(c.name).set(points * dim * 4 * (params.replication_factor or 1))
                try:
                    ci = (await raw.get(f"/collections/{c.name}/cluster")).json()["result"]
                    shards = (ci.get("local_shards") or []) + (ci.get("remote_shards") or [])
                    active = sum(1 for s in shards if str(s.get("state", "")).lower() == "active")
                    Q_SHARDS_ACTIVE.labels(c.name).set(active)
                    Q_SHARDS_DEAD.labels(c.name).set(len(shards) - active)
                except Exception:
                    pass
            try:
                cluster = (await raw.get("/cluster")).json()["result"]
                Q_PEERS.set(len(cluster.get("peers") or {}))
            except Exception:
                pass
        except Exception as exc:
            log.warning("qdrant stats poll failed", extra={"error": str(exc)[:200]})
        await asyncio.sleep(STATS_INTERVAL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["qdrant"] = AsyncQdrantClient(url=QDRANT_URL, timeout=int(QDRANT_TIMEOUT), prefer_grpc=False)
    state["embed"] = ServiceClient(EMBEDDING_URL, "embedding", timeout=env_float("EMBED_TIMEOUT", 5.0))
    # Reranking is optional: one attempt with its own budget, then fall back to vector order.
    # Retrying a timed-out rerank would only queue more CPU-heavy work on a saturated tier.
    state["rerank"] = ServiceClient(EMBEDDING_URL, "embedding", timeout=env_float("RERANK_TIMEOUT", 15.0), max_retries=0)
    state["cache"] = Cache("retrieval")
    task = asyncio.create_task(_stats_loop())
    BUILD_INFO.info({"service": "retrieval", "collection": DEFAULT_COLLECTION, "hybrid": str(DEFAULT_HYBRID)})
    yield
    task.cancel()
    await state["embed"].close()
    await state["qdrant"].close()
    await state["cache"].close()


app = FastAPI(title="Retrieval service", version="1.0.0", lifespan=lifespan)


async def _ready() -> dict:
    cols = await state["qdrant"].get_collections()
    return {"collections": [c.name for c in cols.collections]}


instrument(app, _ready)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=50)
    collection: str | None = None
    hybrid: bool | None = None
    rerank: bool | None = None
    use_cache: bool = True


class Chunk(BaseModel):
    id: str
    score: float
    dense_score: float | None = None
    rerank_score: float | None = None
    text: str
    doc_id: str
    doc_name: str
    product: str | None = None
    page: int | None = None
    page_end: int | None = None
    section: str | None = None
    chunk_index: int | None = None


class SearchResponse(BaseModel):
    collection: str
    chunks: list[Chunk]
    top_dense_score: float
    timings_ms: dict[str, float]
    mode: str
    cached: bool = False


def _to_chunk(p: models.ScoredPoint, dense_scores: dict) -> Chunk:
    pl = p.payload or {}
    return Chunk(
        id=str(p.id), score=float(p.score), dense_score=dense_scores.get(str(p.id)),
        text=pl.get("text", ""), doc_id=pl.get("doc_id", ""), doc_name=pl.get("doc_name", ""),
        product=pl.get("product"), page=pl.get("page"), page_end=pl.get("page_end"),
        section=pl.get("section"), chunk_index=pl.get("chunk_index"),
    )


@app.post("/search", response_model=SearchResponse, tags=["retrieval"])
async def search(req: SearchRequest) -> SearchResponse:
    collection = req.collection or DEFAULT_COLLECTION
    hybrid = DEFAULT_HYBRID if req.hybrid is None else req.hybrid
    rerank = DEFAULT_RERANK if req.rerank is None else req.rerank
    mode = ("hybrid" if hybrid else "dense") + ("+rerank" if rerank else "")
    cache: Cache = state["cache"]
    key = cache_key("ret", collection, req.query.strip().lower(), req.top_k, mode)
    if req.use_cache and (hit := await cache.get(key)):
        return SearchResponse(**{**hit, "cached": True})

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        emb = await state["embed"].post_json("/embed", {"texts": [req.query], "kind": "query", "sparse": hybrid})
    except UpstreamError as exc:
        ERRORS.labels("embedding").inc()
        log.error("query embedding failed", extra={"error": str(exc)})
        raise HTTPException(503, f"embedding unavailable: {exc}") from exc
    timings["embed"] = (time.perf_counter() - t0) * 1000
    EMBED_CALL_LATENCY.observe(timings["embed"] / 1000)
    dense_vec = emb["vectors"][0]

    limit = max(req.top_k, RERANK_CANDIDATES) if rerank else req.top_k
    client: AsyncQdrantClient = state["qdrant"]
    t1 = time.perf_counter()
    try:
        requests = [models.QueryRequest(query=dense_vec, using="dense", limit=limit, with_payload=True)]
        if hybrid:
            sv = emb["sparse_vectors"][0]
            requests.append(models.QueryRequest(
                prefetch=[
                    models.Prefetch(query=dense_vec, using="dense", limit=limit * 2),
                    models.Prefetch(query=models.SparseVector(**sv), using="bm25", limit=limit * 2),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=True,
            ))
        results = await client.query_batch_points(
            collection, requests=requests, consistency=int(READ_CONSISTENCY), timeout=int(QDRANT_TIMEOUT)
        )
    except Exception as exc:
        if "doesn't exist" in str(exc) or "Not found: Collection" in str(exc):
            # A client error (wrong collection name), not an outage: 404, and no retries upstream.
            log.warning("unknown collection requested", extra={"collection": collection})
            raise HTTPException(404, f"collection '{collection}' does not exist") from exc
        ERRORS.labels("qdrant").inc()
        log.error("qdrant query failed", extra={"error": str(exc)[:300], "collection": collection})
        raise HTTPException(503, f"vector store unavailable: {str(exc)[:200]}") from exc
    timings["qdrant"] = (time.perf_counter() - t1) * 1000
    QDRANT_LATENCY.labels("hybrid" if hybrid else "dense").observe(timings["qdrant"] / 1000)

    dense_points = results[0].points
    dense_scores = {str(p.id): float(p.score) for p in dense_points}
    points = results[1].points if hybrid else dense_points
    chunks = [_to_chunk(p, dense_scores) for p in points]

    if rerank and chunks:
        t2 = time.perf_counter()
        try:
            rr = await state["rerank"].post_json("/rerank", {"query": req.query, "documents": [c.text for c in chunks]})
            for c, s in zip(chunks, rr["scores"]):
                c.rerank_score = s
            chunks.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        except UpstreamError as exc:
            # Degrade gracefully: keep vector order rather than fail the query.
            ERRORS.labels("rerank").inc()
            log.warning("rerank failed, falling back to vector order", extra={"error": str(exc)})
        timings["rerank"] = (time.perf_counter() - t2) * 1000
        RERANK_CALL_LATENCY.observe(timings["rerank"] / 1000)
    chunks = chunks[: req.top_k]

    top_dense = max(dense_scores.values(), default=0.0)
    TOP_SCORE.observe(top_dense)
    RESULTS.observe(len(chunks))
    if not chunks:
        EMPTY.inc()
    timings["total"] = (time.perf_counter() - t0) * 1000
    log.info("retrieval done", extra={
        "collection": collection, "mode": mode, "top_k": req.top_k, "top_dense_score": round(top_dense, 4),
        "retrieved_doc_ids": [f"{c.doc_name}#p{c.page}" for c in chunks],
        "timings_ms": {k: round(v, 1) for k, v in timings.items()},
    })
    resp = SearchResponse(collection=collection, chunks=chunks, top_dense_score=top_dense, timings_ms=timings, mode=mode)
    if req.use_cache:
        await cache.set(key, resp.model_dump(exclude={"cached"}), CACHE_TTL)
    return resp
