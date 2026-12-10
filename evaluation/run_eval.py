"""Automated RAG evaluation.

Runs every question of dataset.jsonl through the live API (cache disabled), then scores
answerable questions with the Ragas metrics (llm_judge.py) and unanswerable/irrelevant
questions on correct abstention. Retrieval hit-rate against the manually annotated
source references is computed without any LLM. Latency comes from the API's own
instrumentation (per-stage timings in the response).

    docker compose --profile eval run --rm evaluator \
        python run_eval.py --config baseline --workers 4

Outputs results/<config>/per_question.jsonl and results/<config>/summary.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from llm_judge import Judge

HERE = Path(__file__).parent
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions_limitations"}
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def read_secret() -> str:
    f = Path("/run/secrets/llm_api_key")
    if f.is_file() and f.read_text().strip():
        return f.read_text().strip()
    return os.getenv("LLM_API_KEY", "")


def load_dataset(path: Path, limit: int | None, categories: set[str] | None,
                 ids: set[str] | None = None) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if ids:
        rows = [r for r in rows if r["id"] in ids]
    if categories:
        rows = [r for r in rows if r["category"] in categories]
    return rows[:limit] if limit else rows


def source_hit(item: dict, retrieved: list[dict]) -> tuple[float | None, float | None]:
    """(doc hit, doc+page hit) of the retrieved chunks against annotated sources."""
    refs = item.get("sources") or []
    if not refs:
        return None, None
    docs_needed = {r["doc"] for r in refs}
    got_docs = {r["doc_name"] for r in retrieved}
    doc_hit = len(docs_needed & got_docs) / len(docs_needed)
    page_hit = 0.0
    for r in refs:
        pages = set(r.get("pages") or [])
        if any(c["doc_name"] == r["doc"] and (not pages or (c.get("page") in pages)) for c in retrieved):
            page_hit += 1
    return doc_hit, page_hit / len(refs)


async def ask(client: httpx.AsyncClient, item: dict, params: dict, sem: asyncio.Semaphore, pace: float) -> dict:
    async with sem:
        body = {"question": item["question"], "use_cache": False, **params}
        t0 = time.perf_counter()
        for attempt in range(4):
            try:
                r = await client.post("/query", json=body)
            except httpx.HTTPError as exc:
                r, err = None, repr(exc)
            if r is not None and r.status_code == 200:
                data = r.json()
                data["client_latency_ms"] = (time.perf_counter() - t0) * 1000
                if pace:
                    await asyncio.sleep(pace)
                return data
            err = f"HTTP {r.status_code}: {r.text[:200]}" if r is not None else err
            await asyncio.sleep(5 * (attempt + 1))
        return {"error": err, "client_latency_ms": (time.perf_counter() - t0) * 1000}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline", help="name of this configuration (results folder)")
    ap.add_argument("--api-url", default=os.getenv("API_URL", "http://gateway:80"))
    ap.add_argument("--embed-url", default=os.getenv("EMBED_URL", "http://gateway:8001"))
    ap.add_argument("--dataset", default=str(HERE / "dataset.jsonl"))
    ap.add_argument("--collection")
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.getenv("EVAL_WORKERS", "4")),
                    help="parallel evaluation workers (queries and judge calls)")
    ap.add_argument("--pace", type=float, default=float(os.getenv("EVAL_PACE_S", "0")),
                    help="seconds each worker sleeps after a query (respect LLM rate limits)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--categories", help="comma-separated subset of categories")
    ap.add_argument("--ids", help="comma-separated question ids, or @file with one id per line")
    ap.add_argument("--no-judge", action="store_true", help="skip LLM judge (retrieval/abstention/latency only)")
    ap.add_argument("--judge-only", action="store_true",
                    help="re-score the saved answers of --config without querying the system again")
    ap.add_argument("--cache-only", action="store_true",
                    help="with --judge-only: use only verdicts already in the judge cache (no API calls); "
                         "unjudged questions are counted in judge_errors")
    ap.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b"))
    ap.add_argument("--judge-base-url", default=os.getenv("JUDGE_BASE_URL", "https://api.groq.com/openai/v1"))
    ap.add_argument("--judge-rpm", type=int, default=int(os.getenv("JUDGE_RPM", "25")))
    ap.add_argument("--judge-tpm", type=int, default=int(os.getenv("JUDGE_TPM", "7500")))
    args = ap.parse_args()

    ids = None
    if args.ids:
        raw = Path(args.ids[1:]).read_text(encoding="utf-8") if args.ids.startswith("@") else args.ids
        ids = {x.strip() for x in raw.replace(",", "\n").splitlines() if x.strip() and not x.startswith("#")}
    items = load_dataset(Path(args.dataset), args.limit, set(args.categories.split(",")) if args.categories else None, ids)
    params: dict = {}
    if args.collection:
        params["collection"] = args.collection
    if args.top_k:
        params["top_k"] = args.top_k
    if args.rerank:
        params["rerank"] = True
    if args.hybrid:
        params["hybrid"] = True
    out_dir = HERE / "results" / args.config
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{args.config}] {len(items)} questions, params={params}, workers={args.workers}")

    # ---- 1. query the live system (or reload saved answers with --judge-only)
    if args.judge_only:
        responses, wall, params = load_saved(out_dir, items)
        print(f"[{args.config}] re-judging {len(responses)} saved answers")
    else:
        sem = asyncio.Semaphore(args.workers)
        async with httpx.AsyncClient(base_url=args.api_url, timeout=180) as client:
            t0 = time.time()
            responses = await asyncio.gather(*(ask(client, it, params, sem, args.pace) for it in items))
            wall = time.time() - t0
        print(f"[{args.config}] answered in {wall:.1f}s")
        # persist answers before judging: a judge failure must never cost a second generation pass
        (out_dir / "responses.json").write_text(json.dumps(
            {"wall": wall, "params": params, "responses": {it["id"]: r for it, r in zip(items, responses)}},
            ensure_ascii=False), encoding="utf-8")

    # ---- 2. judge
    judge = None
    if not args.no_judge:
        judge = Judge(args.judge_base_url, read_secret(), args.judge_model, args.judge_rpm, args.judge_tpm, args.embed_url,
                      cache_only=args.cache_only)
    jsem = asyncio.Semaphore(args.workers)

    async def evaluate(item: dict, resp: dict) -> dict:
        rec = {"id": item["id"], "category": item["category"], "question": item["question"],
               "reference": item["reference_answer"], "sources": item.get("sources"), "config": args.config}
        if "error" in resp:
            rec.update(error=resp["error"], latency_ms=resp["client_latency_ms"])
            return rec
        retrieved = resp.get("retrieved", [])
        doc_hit, page_hit = source_hit(item, retrieved)
        rec.update(answer=resp["answer"], abstained=resp["abstained"], abstain_reason=resp.get("abstain_reason"),
                   top_score=resp.get("top_score"), retrieved=retrieved, contexts=resp.get("contexts", []),
                   latency_ms=resp["timings_ms"].get("total"), timings_ms=resp["timings_ms"],
                   client_latency_ms=resp["client_latency_ms"], usage=resp.get("usage"), cost_usd=resp.get("cost_usd"),
                   doc_hit=doc_hit, page_hit=page_hit)
        if item["category"] in ANSWERABLE:
            rec["false_abstention"] = bool(resp["abstained"])
            if judge:
                async with jsem:
                    try:
                        scores = await judge.score(item["question"], item["reference_answer"], resp["answer"],
                                                   resp.get("contexts", []))
                        if resp["abstained"]:  # an abstention on an answerable question earns no answer credit
                            scores.update(faithfulness=None, answer_relevancy=0.0, answer_correctness=0.0)
                        rec.update(scores)
                    except Exception as exc:
                        rec["judge_error"] = str(exc)[:300]
        else:
            rec["correct_abstention"] = bool(resp["abstained"])
        return rec

    records = await asyncio.gather(*(evaluate(it, r) for it, r in zip(items, responses)))
    if judge:
        await judge.close()

    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarise(records, args, params, wall)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def load_saved(out_dir: Path, items: list[dict]) -> tuple[list[dict], float, dict]:
    """Answers of a previous run: responses.json, or rebuilt from per_question.jsonl."""
    f = out_dir / "responses.json"
    if f.exists():
        saved = json.loads(f.read_text(encoding="utf-8"))
        by_id, wall, params = saved["responses"], saved["wall"], saved["params"]
    else:
        summ = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        wall, params, by_id = summ.get("wall_time_s", 0.0), summ.get("params", {}), {}
        for line in (out_dir / "per_question.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" in r:
                by_id[r["id"]] = {"error": r["error"], "client_latency_ms": r.get("latency_ms")}
            else:
                by_id[r["id"]] = {k: r.get(k) for k in ("answer", "abstained", "abstain_reason", "top_score", "retrieved",
                                                         "contexts", "timings_ms", "client_latency_ms", "usage", "cost_usd")}
    items[:] = [it for it in items if it["id"] in by_id]   # judge exactly the questions that were answered
    if not items:
        raise SystemExit("no saved answers for the selected questions; run without --judge-only first")
    return [by_id[it["id"]] for it in items], wall, params


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def _pct(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


def summarise(records: list[dict], args, params: dict, wall: float) -> dict:
    ok = [r for r in records if "error" not in r]
    ans = [r for r in ok if r["category"] in ANSWERABLE]
    unans = [r for r in ok if r["category"] == "unanswerable"]
    irrel = [r for r in ok if r["category"] == "irrelevant"]
    lat = [r["latency_ms"] for r in ok]
    by_cat = {}
    for cat in sorted({r["category"] for r in ok}):
        rs = [r for r in ok if r["category"] == cat]
        by_cat[cat] = {"n": len(rs), **{m: _mean([r.get(m) for r in rs]) for m in METRICS},
                       "abstention_rate": _mean([float(r["abstained"]) for r in rs])}
    return {
        "config": args.config, "params": params, "judge_model": None if args.no_judge else args.judge_model,
        "n_questions": len(records), "n_errors": len(records) - len(ok), "wall_time_s": round(wall, 1),
        "ragas": {m: _mean([r.get(m) for r in ans]) for m in METRICS},
        "retrieval": {"doc_hit_rate": _mean([r.get("doc_hit") for r in ans]),
                      "page_hit_rate": _mean([r.get("page_hit") for r in ans])},
        "abstention": {
            "unanswerable_correct": _mean([float(r["correct_abstention"]) for r in unans]),
            "irrelevant_correct": _mean([float(r["correct_abstention"]) for r in irrel]),
            "answerable_false_abstention": _mean([float(r["false_abstention"]) for r in ans]),
        },
        "latency_ms": {"mean": _mean(lat), "p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95),
                       "retrieval_mean": _mean([r["timings_ms"].get("retrieval") for r in ok]),
                       "llm_mean": _mean([r["timings_ms"].get("llm") for r in ok if "llm" in r["timings_ms"]])},
        "tokens": {"prompt_mean": _mean([(r.get("usage") or {}).get("prompt_tokens") for r in ok if r.get("usage")]),
                   "completion_mean": _mean([(r.get("usage") or {}).get("completion_tokens") for r in ok if r.get("usage")])},
        "cost_usd_total": round(sum(r.get("cost_usd") or 0 for r in ok), 6),
        "by_category": by_cat,
        "judge_errors": sum(1 for r in ok if "judge_error" in r),
        "n_judged": sum(1 for r in ans if r.get("answer_correctness") is not None),
        "n_answerable": len(ans),
    }


if __name__ == "__main__":
    asyncio.run(main())
