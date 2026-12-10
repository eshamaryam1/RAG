"""Seed the ingestion queue with every document in a directory.

Runs once at `docker compose up` (service `ingestion-seed`). Because the workers skip
documents whose hash is already registered, re-running it is harmless: it only indexes
new or changed files (incremental indexing).
"""
from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from pathlib import Path

import redis.asyncio as aioredis

from ragcommon.config import env_str
from ragcommon.logging import setup_logging

log = setup_logging("ingestion-seed")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=env_str("RAW_DIR", "/data/raw"))
    ap.add_argument("--collection", default=env_str("QDRANT_COLLECTION", "policies"))
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--chunk-overlap", type=float)
    args = ap.parse_args()

    r = aioredis.from_url(env_str("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)
    for _ in range(30):
        try:
            await r.ping()
            break
        except Exception:
            await asyncio.sleep(2)
    stream = env_str("INGEST_STREAM", "ingest:jobs")
    files = sorted(p for p in Path(args.dir).iterdir() if p.suffix.lower() in {".pdf", ".txt", ".md"})
    for p in files:
        job = {"job_id": uuid.uuid4().hex, "path": str(p), "filename": p.name, "collection": args.collection,
               "attempt": "0", "enqueued_at": str(time.time())}
        if args.chunk_size:
            job["chunk_size"] = str(args.chunk_size)
        if args.chunk_overlap is not None:
            job["chunk_overlap"] = str(args.chunk_overlap)
        await r.xadd(stream, job)
        log.info("enqueued", extra={"doc_name": p.name, "collection": args.collection})
    log.info("seeding complete", extra={"documents": len(files)})
    await r.aclose()


if __name__ == "__main__":
    asyncio.run(main())
