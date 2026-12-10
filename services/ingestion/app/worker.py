"""Offline ingestion worker (scale with `docker compose up --scale ingestion-worker=N`).

Consumes jobs from a Redis Stream consumer group, so N workers share the queue and each
document is processed by exactly one of them (at-least-once; idempotent upserts make
redelivery harmless). Per job:

  hash file -> duplicate check -> parse (+OCR, cached) -> chunk -> embed (embedding
  service, batched) -> upsert to Qdrant with deterministic IDs -> retire old version ->
  update registry -> ACK.

Failure policy:
  * permanent (corrupt/empty/unsupported document): logged, recorded, sent to the DLQ,
    worker continues;
  * transient (embedding/Qdrant unavailable): bounded re-queue with backoff, then DLQ.
Stale messages from crashed workers are reclaimed with XAUTOCLAIM.

Documents are versioned: re-uploading a changed file under the same name indexes the
new version first and then deletes the previous version's points (no availability gap).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import socket
import time
import uuid
from pathlib import Path

import httpx
import redis.asyncio as aioredis
from redis.exceptions import ResponseError
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from qdrant_client import AsyncQdrantClient, models

from ragcommon.config import env_float, env_int, env_str
from ragcommon.http import ServiceClient, UpstreamError
from ragcommon.logging import request_id_var, setup_logging
from ragcommon.metrics import LATENCY_BUCKETS

from .chunker import chunk_document
from .parser import ParseError, load_document

log = setup_logging("ingestion")
import logging as _logging
_logging.getLogger("pypdf").setLevel(_logging.ERROR)  # pypdf warns on every odd glyph

REDIS_URL = env_str("REDIS_URL", "redis://redis:6379/0")
QDRANT_URL = env_str("QDRANT_URL", "http://gateway:6333")
EMBEDDING_URL = env_str("EMBEDDING_URL", "http://gateway:8001")
STREAM = env_str("INGEST_STREAM", "ingest:jobs")
DLQ = env_str("INGEST_DLQ", "ingest:dlq")
GROUP = env_str("INGEST_GROUP", "ingestors")
CONSUMER = f"{socket.gethostname()}-{os.getpid()}"
CACHE_DIR = Path(env_str("PARSE_CACHE_DIR", "/data/cache"))
DEFAULT_CHUNK = env_int("CHUNK_SIZE", 512)
DEFAULT_OVERLAP = env_float("CHUNK_OVERLAP", 0.10)
EMBED_BATCH = env_int("EMBED_BATCH", 16)
UPSERT_BATCH = env_int("UPSERT_BATCH", 128)
MAX_ATTEMPTS = env_int("INGEST_MAX_ATTEMPTS", 3)
SHARDS = env_int("QDRANT_SHARDS", 3)
REPLICAS = env_int("QDRANT_REPLICATION", 2)
WRITE_CONSISTENCY = env_int("QDRANT_WRITE_CONSISTENCY", 1)
METRICS_PORT = env_int("METRICS_PORT", 9100)
CLAIM_IDLE_MS = env_int("CLAIM_IDLE_MS", 300_000)

DOC_TITLES = {
    "motor": ("motor", "Motor Insurance Policy"),
    "home": ("home", "Home Insurance Policy"),
    "personal-accident": ("personal_accident", "Personal Accident Insurance Policy"),
    "domestic-air-travel": ("travel_domestic", "Domestic Air Travel Insurance Policy"),
    "scheduleex": ("travel_international", "International Air Travel Insurance Policy"),
    "international": ("travel_international", "International Air Travel Insurance Policy"),
}

DOCS = Counter("rag_ingest_documents_total", "Documents processed", ["outcome"])
CHUNKS = Counter("rag_ingest_chunks_total", "Chunks indexed")
FAILURES = Counter("rag_ingest_failures_total", "Ingestion failures", ["reason"])
STAGE = Histogram("rag_ingest_stage_duration_seconds", "Ingestion time per stage", ["stage"],
                  buckets=LATENCY_BUCKETS + (120.0, 300.0))
PAGES = Counter("rag_ingest_pages_total", "Pages parsed", ["method"])
QUEUE = Gauge("rag_ingest_queue_pending", "Jobs pending or unacknowledged in the ingestion stream")
BUSY = Gauge("rag_ingest_worker_busy", "1 while this worker is processing a job")
LAST_SUCCESS = Gauge("rag_ingest_last_success_timestamp", "Unix time of last successful document")

_stop = asyncio.Event()


def doc_meta(filename: str) -> tuple[str, str]:
    key = filename.lower()
    for needle, (product, title) in DOC_TITLES.items():
        if needle in key:
            return product, title
    return "other", Path(filename).stem.replace("-", " ").replace("_", " ").title()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Worker:
    def __init__(self) -> None:
        self.redis = aioredis.from_url(REDIS_URL, decode_responses=True)
        self.qdrant = AsyncQdrantClient(url=QDRANT_URL, timeout=60)
        self.embed = ServiceClient(EMBEDDING_URL, "embedding", timeout=120.0, max_retries=3, backoff_base=1.0)
        self.dim: int | None = None

    # ------------------------------------------------------------------ setup
    async def wait_for_dependencies(self) -> None:
        while not _stop.is_set():
            try:
                await self.redis.ping()
                info = await self.embed.get_json("/info")
                self.dim = int(info["dim"])
                await self.qdrant.get_collections()
                log.info("dependencies ready", extra={"embedding_dim": self.dim, "consumer": CONSUMER})
                return
            except Exception as exc:
                log.info("waiting for dependencies", extra={"error": str(exc)[:200]})
                await asyncio.sleep(3)

    async def ensure_group(self) -> None:
        try:
            await self.redis.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def wait_for_peers(self) -> None:
        """Shards are placed on the peers known at creation time, so wait until every
        Qdrant node has joined the Raft cluster before creating a collection."""
        want = env_int("QDRANT_MIN_PEERS", SHARDS)
        async with httpx.AsyncClient(base_url=QDRANT_URL, timeout=5) as c:
            for _ in range(60):
                try:
                    peers = (await c.get("/cluster")).json()["result"].get("peers", {})
                    if len(peers) >= want:
                        return
                    log.info("waiting for qdrant peers", extra={"peers": len(peers), "want": want})
                except Exception as exc:
                    log.info("cluster status unavailable", extra={"error": str(exc)[:120]})
                await asyncio.sleep(2)
        log.warning("proceeding with fewer qdrant peers than requested", extra={"want": want})

    async def ensure_collection(self, name: str) -> None:
        if await self.qdrant.collection_exists(name):
            return
        await self.wait_for_peers()
        try:
            await self.qdrant.create_collection(
                collection_name=name,
                vectors_config={"dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                shard_number=SHARDS,
                replication_factor=REPLICAS,
                write_consistency_factor=WRITE_CONSISTENCY,
                on_disk_payload=True,
            )
            for field, schema in (("doc_name", models.PayloadSchemaType.KEYWORD),
                                  ("doc_id", models.PayloadSchemaType.KEYWORD),
                                  ("product", models.PayloadSchemaType.KEYWORD),
                                  ("version", models.PayloadSchemaType.INTEGER)):
                await self.qdrant.create_payload_index(name, field, field_schema=schema, wait=True)
            log.info("collection created", extra={"collection": name, "shards": SHARDS, "replication": REPLICAS})
        except Exception as exc:
            # Another worker may have created it concurrently.
            if not await self.qdrant.collection_exists(name):
                raise
            log.info("collection already created by another worker", extra={"collection": name, "error": str(exc)[:120]})

    # ------------------------------------------------------------------ processing
    async def process(self, job: dict) -> str:
        path = Path(job["path"])
        filename = job.get("filename") or path.name
        collection = job.get("collection") or "policies"
        chunk_size = int(job.get("chunk_size") or DEFAULT_CHUNK)
        overlap = float(job.get("chunk_overlap") or DEFAULT_OVERLAP)
        if not path.is_file():
            raise ParseError(f"file not found: {path}")

        t0 = time.perf_counter()
        sha = file_sha256(path)
        registry_key = f"registry:{collection}"
        prev_raw = await self.redis.hget(registry_key, filename)
        prev = json.loads(prev_raw) if prev_raw else None
        if prev and prev["sha256"] == sha:
            DOCS.labels("duplicate").inc()
            log.info("duplicate document skipped", extra={"doc_name": filename, "sha256": sha[:12], "collection": collection})
            return "duplicate"
        # Same bytes already indexed under a different file name -> also a duplicate.
        if await self.redis.sismember(f"hashes:{collection}", sha):
            DOCS.labels("duplicate").inc()
            log.info("duplicate content skipped (different name)", extra={"doc_name": filename, "sha256": sha[:12]})
            return "duplicate"
        version = (prev["version"] + 1) if prev else 1

        t = time.perf_counter()
        pages = await asyncio.to_thread(load_document, path, CACHE_DIR, sha)
        STAGE.labels("parse").observe(time.perf_counter() - t)
        for p in pages:
            PAGES.labels("ocr" if p.ocr else "text").inc()

        product, title = doc_meta(filename)
        t = time.perf_counter()
        chunks = await asyncio.to_thread(chunk_document, pages, title, chunk_size, overlap)
        STAGE.labels("chunk").observe(time.perf_counter() - t)
        if not chunks:
            raise ParseError("no chunks produced")

        await self.ensure_collection(collection)
        doc_id = sha[:16]
        t = time.perf_counter()
        points: list[models.PointStruct] = []
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i:i + EMBED_BATCH]
            emb = await self.embed.post_json("/embed", {"texts": [c.text for c in batch], "kind": "passage", "sparse": True})
            for c, dense, sparse in zip(batch, emb["vectors"], emb["sparse_vectors"]):
                pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}/{sha}/{chunk_size}/{overlap}/{c.index}"))
                points.append(models.PointStruct(
                    id=pid,
                    vector={"dense": dense, "bm25": models.SparseVector(**sparse)},
                    payload={"text": c.text, "doc_id": doc_id, "doc_name": filename, "doc_title": title,
                             "product": product, "page": c.page, "page_end": c.page_end, "section": c.section,
                             "chunk_index": c.index, "tokens": c.tokens, "version": version, "sha256": sha,
                             "chunk_size": chunk_size, "chunk_overlap": overlap},
                ))
        STAGE.labels("embed").observe(time.perf_counter() - t)

        t = time.perf_counter()
        for i in range(0, len(points), UPSERT_BATCH):
            await self.qdrant.upsert(collection, points=points[i:i + UPSERT_BATCH], wait=True)
        STAGE.labels("upsert").observe(time.perf_counter() - t)

        if prev:  # retire the previous version only after the new one is searchable
            await self.qdrant.delete(collection, points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="doc_name", match=models.MatchValue(value=filename)),
                models.FieldCondition(key="version", range=models.Range(lt=version)),
            ])), wait=True)
            await self.redis.srem(f"hashes:{collection}", prev["sha256"])

        elapsed = time.perf_counter() - t0
        record = {"sha256": sha, "version": version, "chunks": len(chunks), "pages": len(pages),
                  "ocr_pages": sum(p.ocr for p in pages), "chunk_size": chunk_size, "chunk_overlap": overlap,
                  "indexed_at": time.time(), "seconds": round(elapsed, 2), "doc_id": doc_id}
        await self.redis.hset(registry_key, filename, json.dumps(record))
        await self.redis.sadd(f"hashes:{collection}", sha)
        CHUNKS.inc(len(chunks))
        DOCS.labels("indexed" if version == 1 else "reindexed").inc()
        STAGE.labels("total").observe(elapsed)
        LAST_SUCCESS.set(time.time())
        log.info("document indexed", extra={"doc_name": filename, "collection": collection, "version": version,
                                            "chunks": len(chunks), "pages": len(pages), "ocr_pages": record["ocr_pages"],
                                            "duration_ms": round(elapsed * 1000, 1),
                                            "chunks_per_s": round(len(chunks) / elapsed, 2)})
        return "indexed"

    async def handle(self, msg_id: str, job: dict) -> None:
        request_id_var.set(job.get("request_id") or job.get("job_id") or msg_id)
        BUSY.set(1)
        try:
            await self.process(job)
        except ParseError as exc:
            await self._fail(job, "invalid_document", str(exc), permanent=True)
        except (UpstreamError, OSError, ConnectionError, asyncio.TimeoutError) as exc:
            await self._fail(job, "dependency_unavailable", str(exc), permanent=False)
        except Exception as exc:  # unknown errors: retry boundedly, never crash the worker
            log.exception("unexpected ingestion error")
            await self._fail(job, "unexpected", f"{type(exc).__name__}: {exc}", permanent=False)
        finally:
            await self.redis.xack(STREAM, GROUP, msg_id)
            BUSY.set(0)

    async def _fail(self, job: dict, reason: str, error: str, permanent: bool) -> None:
        attempt = int(job.get("attempt", "0")) + 1
        FAILURES.labels(reason).inc()
        record = {"doc_name": job.get("filename"), "reason": reason, "error": error[:500], "attempt": attempt,
                  "at": time.time(), "job_id": job.get("job_id")}
        if not permanent and attempt < MAX_ATTEMPTS:
            log.warning("ingestion failed, re-queueing", extra={**record, "doc_name": job.get("filename")})
            await asyncio.sleep(min(2 ** attempt, 30))
            await self.redis.xadd(STREAM, {**job, "attempt": str(attempt)})
            return
        DOCS.labels("failed").inc()
        log.error("ingestion failed permanently", extra=record)
        await self.redis.xadd(DLQ, {**job, "attempt": str(attempt), "reason": reason, "error": error[:500]})
        await self.redis.lpush("ingest:failures", json.dumps(record))
        await self.redis.ltrim("ingest:failures", 0, 199)

    # ------------------------------------------------------------------ loop
    async def update_queue_gauge(self) -> None:
        try:
            groups = await self.redis.xinfo_groups(STREAM)
            QUEUE.set(sum(int(g.get("pending", 0)) + int(g.get("lag") or 0) for g in groups if g["name"] == GROUP))
        except Exception:
            pass

    async def run(self) -> None:
        await self.wait_for_dependencies()
        await self.ensure_group()
        last_claim = 0.0
        while not _stop.is_set():
            await self.update_queue_gauge()
            if time.time() - last_claim > 60:
                last_claim = time.time()
                try:
                    _, claimed, *_ = await self.redis.xautoclaim(STREAM, GROUP, CONSUMER, CLAIM_IDLE_MS, "0-0", count=10)
                    for msg_id, job in claimed:
                        log.warning("reclaimed stale job", extra={"msg_id": msg_id, "doc_name": job.get("filename")})
                        await self.handle(msg_id, job)
                except Exception as exc:
                    log.warning("xautoclaim failed", extra={"error": str(exc)[:200]})
            try:
                resp = await self.redis.xreadgroup(GROUP, CONSUMER, {STREAM: ">"}, count=1, block=5000)
            except Exception as exc:
                log.warning("queue read failed", extra={"error": str(exc)[:200]})
                await asyncio.sleep(2)
                continue
            for _, messages in resp or []:
                for msg_id, job in messages:
                    await self.handle(msg_id, job)
        log.info("worker stopped")


async def main() -> None:
    start_http_server(METRICS_PORT)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _stop.set)
        except NotImplementedError:
            pass
    Path("/tmp/healthy").write_text("ok")
    await Worker().run()


if __name__ == "__main__":
    asyncio.run(main())
