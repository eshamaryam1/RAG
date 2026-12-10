"""LLM-as-judge implementation of the Ragas metrics (Ragas-equivalent, rate-limit aware).

Why not call Ragas directly by default? Ragas issues several LLM calls per sample per
metric (≈10–15 calls/question). On a free-tier LLM API (Groq: ~30 RPM and a few thousand
tokens/minute) that makes a 50-question × N-config study take days. This module computes
the *same metric definitions* with ONE structured judge call per question, plus local
embeddings, and caches every judge response on disk so re-runs cost nothing.
`ragas_eval.py` runs the official Ragas library on the same records for cross-checking.

Metric definitions (following Ragas):
  faithfulness       = supported answer claims / all answer claims
  answer_relevancy   = mean cos(emb(question), emb(q_i)) for questions q_i generated from
                       the answer; 0 if the answer is non-committal
  context_precision  = average precision of chunk relevance verdicts (w.r.t. reference)
  context_recall     = reference statements attributable to context / all statements
  answer_correctness = 0.75 * factual F1(TP, FP, FN) + 0.25 * cos(emb(answer), emb(reference))
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

import httpx

CACHE_DIR = Path(os.getenv("JUDGE_CACHE_DIR", Path(__file__).parent / ".judge_cache"))

JUDGE_PROMPT = """You are a strict, careful evaluator of a retrieval-augmented question answering system
over insurance policy documents. Evaluate using ONLY the material given below.

QUESTION:
{question}

REFERENCE ANSWER (ground truth, written by a human from the policy documents):
{reference}

RETRIEVED CONTEXT PASSAGES (in rank order):
{contexts}

SYSTEM ANSWER:
{answer}

Return a JSON object with exactly these keys:
- "answer_claims": list of objects {{"claim": str, "supported": 0 or 1}} — break the SYSTEM ANSWER into short
  atomic factual claims; supported=1 only if the claim can be directly inferred from the CONTEXT PASSAGES.
- "context_relevance": list of 0/1, one per context passage in the given order — 1 if that passage contains
  information that was useful for arriving at the REFERENCE ANSWER.
- "reference_statements": list of objects {{"statement": str, "attributed": 0 or 1}} — break the REFERENCE ANSWER
  into atomic statements; attributed=1 if the statement is supported by the CONTEXT PASSAGES.
- "tp": list of statements present in the SYSTEM ANSWER that are supported by the REFERENCE ANSWER.
- "fp": list of statements present in the SYSTEM ANSWER that are NOT supported by the REFERENCE ANSWER.
- "fn": list of statements in the REFERENCE ANSWER that are missing from the SYSTEM ANSWER.
- "generated_questions": list of 3 different questions that the SYSTEM ANSWER would be a good answer to.
- "noncommittal": 1 if the SYSTEM ANSWER is evasive/vague/"I don't know", else 0.
Output only the JSON object."""


class RateLimiter:
    """Sliding-window limiter on requests/minute and (estimated) tokens/minute."""

    def __init__(self, rpm: int, tpm: int) -> None:
        self.rpm, self.tpm = rpm, tpm
        self.events: list[tuple[float, int]] = []
        self.lock = asyncio.Lock()

    async def acquire(self, tokens: int) -> None:
        while True:
            async with self.lock:
                now = time.monotonic()
                self.events = [(t, n) for t, n in self.events if now - t < 60]
                used_tokens = sum(n for _, n in self.events)
                if len(self.events) < self.rpm and (used_tokens + tokens <= self.tpm or not self.events):
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.05
            await asyncio.sleep(max(wait, 0.2))


class Judge:
    def __init__(self, base_url: str, api_key: str, model: str, rpm: int, tpm: int, embed_url: str,
                 cache_only: bool = False) -> None:
        self.model = model
        self.cache_only = cache_only
        self.client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=90,
                                        headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
        self.embed = httpx.AsyncClient(base_url=embed_url.rstrip("/"), timeout=60)
        self.limiter = RateLimiter(rpm, tpm)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    async def close(self) -> None:
        await self.client.aclose()
        await self.embed.aclose()

    async def _chat_json(self, prompt: str) -> dict:
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()
        cache_file = CACHE_DIR / f"{key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        if self.cache_only:
            raise RuntimeError("not judged yet (cache-only run)")
        # Reasoning models (gpt-oss) spend hidden reasoning tokens out of max_tokens: with "medium"
        # effort a 5-passage case can exhaust the budget mid-JSON. "low" + a generous cap keeps
        # the verdict complete; the estimate below keeps the limiter honest about real usage.
        payload = {"model": self.model, "temperature": 0, "max_tokens": 4000,
                   "response_format": {"type": "json_object"},
                   "messages": [{"role": "user", "content": prompt}]}
        if "gpt-oss" in self.model:
            payload["reasoning_effort"] = os.getenv("JUDGE_REASONING_EFFORT", "low")
        est_tokens = len(prompt) // 4 + 1300
        last = ""
        attempt, deadline = 0, time.monotonic() + float(os.getenv("JUDGE_MAX_WAIT_S", 36 * 3600))
        while attempt < 6:
            await self.limiter.acquire(est_tokens)
            try:
                r = await self.client.post("/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                last = repr(exc)
                await asyncio.sleep(2 ** attempt)
                attempt += 1
                continue
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"].get("content") or ""
                try:
                    data = json.loads(content)
                except json.JSONDecodeError:
                    m = re.search(r"\{.*\}", content, re.S)
                    if not m:
                        last = "unparseable judge output"
                        attempt += 1
                        continue
                    data = json.loads(m.group(0))
                cache_file.write_text(json.dumps(data), encoding="utf-8")
                return data
            last = f"HTTP {r.status_code} {r.text[:200]}"
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = float(r.headers.get("retry-after", 0) or 0)
                wait = max(retry_after, 2 ** attempt) + random.random()
                if wait > 30:   # quota windows (e.g. tokens/day) can be long: say so instead of going quiet
                    print(f"  judge: HTTP {r.status_code}, waiting {wait:.0f}s (attempt {attempt + 1}/6): "
                          f"{re.sub(r'org_[A-Za-z0-9]+', 'org_***', r.text[:160])}", flush=True)
                await asyncio.sleep(wait)
                # A 429 is the provider's quota, not a broken request: keep waiting (up to
                # JUDGE_MAX_WAIT_S) instead of giving up, so long runs survive daily-quota windows.
                if r.status_code != 429 or time.monotonic() > deadline:
                    attempt += 1
                continue
            break
        raise RuntimeError(f"judge call failed: {last}")

    async def embed_texts(self, texts: list[str], kind: str = "passage") -> list[list[float]]:
        r = await self.embed.post("/embed", json={"texts": texts, "kind": kind})
        r.raise_for_status()
        return r.json()["vectors"]

    async def score(self, question: str, reference: str, answer: str, contexts: list[str]) -> dict:
        ctx = "\n\n".join(f"[{i}] {c[:2000]}" for i, c in enumerate(contexts, 1)) or "(none)"
        data = await self._chat_json(JUDGE_PROMPT.format(question=question, reference=reference,
                                                         contexts=ctx, answer=answer))
        claims = data.get("answer_claims") or []
        faithfulness = (sum(_b(c.get("supported")) for c in claims) / len(claims)) if claims else None

        rel = [_b(v) for v in (data.get("context_relevance") or [])][: len(contexts)]
        context_precision = average_precision(rel) if rel else 0.0

        stmts = data.get("reference_statements") or []
        context_recall = (sum(_b(s.get("attributed")) for s in stmts) / len(stmts)) if stmts else None

        tp, fp, fn = (len(data.get(k) or []) for k in ("tp", "fp", "fn"))
        f1 = tp / (tp + 0.5 * (fp + fn)) if tp + fp + fn else 0.0

        vecs = await self.embed_texts([answer, reference])
        similarity = cosine(vecs[0], vecs[1])
        answer_correctness = 0.75 * f1 + 0.25 * similarity

        gen_qs = [q for q in (data.get("generated_questions") or []) if isinstance(q, str) and q.strip()][:3]
        if _b(data.get("noncommittal")) or not gen_qs:
            answer_relevancy = 0.0
        else:
            qv = await self.embed_texts([question] + gen_qs, kind="query")
            answer_relevancy = sum(cosine(qv[0], v) for v in qv[1:]) / len(gen_qs)

        return {"faithfulness": faithfulness, "answer_relevancy": answer_relevancy,
                "context_precision": context_precision, "context_recall": context_recall,
                "answer_correctness": answer_correctness, "factual_f1": f1, "semantic_similarity": similarity,
                "judge_raw": data}


def _b(v) -> int:
    if isinstance(v, bool):
        return int(v)
    try:
        return 1 if int(v) == 1 else 0
    except (TypeError, ValueError):
        return 1 if str(v).strip().lower() in {"yes", "true"} else 0


def average_precision(verdicts: list[int]) -> float:
    hits, total = 0, 0.0
    for k, v in enumerate(verdicts, 1):
        if v:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
