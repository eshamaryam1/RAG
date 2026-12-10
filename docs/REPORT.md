# RAGOps — Technical Report

**Scalable Retrieval-Augmented Generation for UBL Insurers policy wordings**
MLOps Assignment 03 · snapshot of 2026-12-08

This report covers the design decisions, the operational behaviour measured on the running system,
the evaluation results and the trade-offs behind them. Installation, the API reference and the
full service list are in the [README](../README.md); this document does not repeat them.

---

## 1. Summary

The system answers questions about the five UBL Insurers policy wordings (motor, home, personal
accident, domestic and international air travel), citing the document and page for every claim,
and it abstains when the documents do not support an answer. It runs as 20+ containers from one
`docker compose up --build -d`:

* **Offline pipeline:** a Redis-Streams job queue drained by N ingestion workers (parse → OCR
  fallback → clean → token-aware chunking → dense + BM25 embedding → idempotent upsert), with
  SHA-256 de-duplication, versioning, a dead-letter queue and stale-job reclaim.
* **Online pipeline:** nginx gateway → query API → retrieval (embedding + Qdrant, optional hybrid
  search and cross-encoder reranking) → two-layer abstention → generation (Groq) → cited answer.
* **State:** a 3-node Qdrant cluster (3 shards × replication factor 2) and Redis (queue, registry,
  caches).
* **Operations:** Prometheus (service discovery per scaled tier), 10 alert rules, Alertmanager,
  Grafana (4 dashboards provisioned from code), Loki + Alloy for centralized JSON logs keyed by
  request ID, cAdvisor for host totals.
* **Quality:** a 61-question hand-verified evaluation set, an LLM judge implementing the Ragas
  metric definitions, a one-factor-at-a-time study of 9 configurations, and a CI regression gate.

**Key results.**

| Area | Result |
|---|---|
| Answer quality (real LLM, baseline) | faithfulness **0.87**, answer correctness **0.77**, context recall 0.76 (LLM judge, Ragas definitions; §5.2) |
| Retrieval | correct document in the top 5 for **97%** of answerable questions, correct page for 86% |
| Abstention | **5/5** off-topic questions refused before any LLM call; **4/5** in-domain unanswerable refused by the LLM; 8% false abstentions |
| Latency (real LLM) | mean **1.25 s**, P95 2.42 s; the LLM is 97% of it |
| Cost | ≈ **$0.0027 per answered query** (Groq `qwen/qwen3.8-27b`) |
| Best configuration | **hybrid dense + BM25**: page hit +3 points at no token or latency cost; **chunk 256** halves prompt tokens with better page localisation (§5.3) |
| Scaling (simulated LLM) | 100 users: errors 45% → 0%, P95 8.7 → 5.7 s from 1 to 4 replicas (§6) |
| Fault tolerance | **9/9 scenarios pass**, including a Qdrant node and an embedding replica down under traffic, the LLM down, quota exhausted, and a 300-request burst (§7) |
| Binding limit | the LLM provider's free quota (~3 queries/min, ~70/day per model), not the infrastructure (§8) |


---

## 2. Architecture

![Architecture](architecture.svg)

### 2.1 Design decisions

| Decision | Alternatives considered | Why |
|---|---|---|
| Separate **embedding, retrieval, generation** services behind the API | One monolithic RAG service | The three stages have very different resource profiles: embedding is CPU-bound ONNX inference (~700 MB RSS per replica), retrieval is I/O-bound, and generation mostly waits on a rate-limited external API. Splitting them lets each scale on its own (`--scale embedding=4` without paying for 4 copies of everything) and lets one tier fail without taking the others down. |
| **nginx 1.28 with `server … resolve`** as the gateway *and* the internal L7 balancer | Docker DNS round-robin; Traefik | Docker DNS balances per *connection*, and pooled keep-alive clients stick to one replica, so a scaled tier never receives traffic. nginx balances per *request*, re-resolves the replica set every 5 s (so `--scale` works without restarts) and fails over with `proxy_next_upstream`. One dependency-free component covers all tiers, including Qdrant. |
| **Qdrant cluster: 3 nodes, 3 shards, RF 2** | A single node with a volume | The assignment asks for distributed, persistent storage. With RF 2 every shard survives the loss of any one node (§7.2). Writes are acknowledged with `write_consistency_factor=1`, so ingestion keeps going while a node is down. |
| **Redis Streams consumer group** for ingestion | RabbitMQ / Kafka; synchronous REST | Redis is already needed for caching. Streams provide at-least-once delivery, consumer groups for N workers, pending-entry lists for crash recovery (`XAUTOCLAIM`) and a DLQ, without another broker. |
| **bge-small-en-v1.5 (384-d) via fastembed/ONNX** | bge-base, e5, OpenAI embeddings | Open source, CPU-only (no GPU on the target machine), fast enough to embed on the query path (~15 ms) and strong on MTEB retrieval for its size. Models are baked into the image, so start-up needs no network. |
| **Tesseract OCR fallback** | Skipping scanned PDFs; a cloud OCR API | Three of the five wordings (Home, Motor, PA) are scanned images with no text layer. Skipping them would remove 60% of the products from the corpus. |
| **Token-budgeted, section-aware chunking** with a `[Policy | Section]` header | Fixed character windows | Policy wordings are organised by section/benefit. Measuring in the embedding model's own tokens guarantees nothing is silently truncated at its 512-token window, and the header lets a chunk such as "Exclusions" be attributed to the right policy even when its own text never names the product. |
| **Two-layer abstention** | LLM-only abstention | Gate 1 (top dense similarity below 0.55) stops off-topic questions *before* any LLM call, which is free and immune to prompt drift. Gate 2 (the LLM replies `INSUFFICIENT_CONTEXT`) catches in-domain questions the documents do not answer, which no similarity threshold can separate (§5.4). |
| **Groq (`qwen/qwen3.8-27b`) behind an OpenAI-compatible client** | OpenAI, Gemini; Groq `openai/gpt-oss-20b` | Free tier, very low latency. The client is provider-agnostic (`LLM_BASE_URL`), which is also how the mock LLM is swapped in for infrastructure load tests. The first choice, `gpt-oss-20b`, exhausted its 200K-tokens/day free quota during the evaluation; it also spends hidden reasoning tokens from that quota. `qwen3.8-27b` answers without hidden reasoning (~2.7K tokens per query at k=5), so the switch was one line in `.env`. |
| **LLM judge implementing the Ragas metrics in one call per question** | The `ragas` library | `ragas` issues 10–20 LLM calls per question, which does not fit Groq free-tier token limits. One structured JSON call per question computes the same definitions (claim-level faithfulness, statement-level recall, per-context precision → average precision, correctness F1 + embedding similarity), with a disk cache and an RPM/TPM limiter. |

### 2.2 Request path and timings

`POST /query` returns `timings_ms` per stage. A typical uncached answer:

*"What is the earthquake deductible under the home insurance policy?"*, live system,
Groq `openai/gpt-oss-20b`:

| Stage | ms |
|---|---|
| Query embedding (retrieval → embedding tier) | 96 |
| Qdrant search (3-node cluster, via the balancer) | 175 |
| Retrieval service total | 270 |
| API → retrieval, incl. network | 320 |
| LLM call (Groq) | 797 |
| Generation service total | 906 |
| **End to end** | **1,225** |

The answer was *"Earthquake deductible: Rs. 15,000 per loss [1]"*, citing
Home-Insurance-Policy-Wording.pdf (the chunk spanning pp. 12–13), with 2,411 prompt + 44
completion tokens, an estimated $0.00026. The LLM is ~65% of the latency. Retrieval is ~25%, and
Qdrant's share is inflated by the replicated cluster: a read touches shards on several nodes.

With the current generator (`qwen/qwen3.8-27b`) the means over the 61-question evaluation run are:
query embedding 30 ms, Qdrant 31 ms, retrieval service 61 ms (88 ms seen from the API),
LLM 1,201 ms, end to end 1,218 ms (client-side 1,252 ms), with ~2,475 prompt + 184
completion tokens per answer (≈ $0.0027).

---

## 3. Offline pipeline

* **Incremental and online.** Ingestion writes through the same Qdrant cluster the online path
  reads from, and nothing is locked. A new version of a document is upserted first and the old
  version's points are deleted afterwards, so a query sees either the old or the new version,
  never neither. §7 shows queries at 100% success while the whole corpus is re-indexed.
* **Idempotency.** Point IDs are `uuid5(collection/sha256/chunk_size/overlap/chunk_index)`, so a job delivered twice
  (worker crash after upsert, before `XACK`) rewrites the same points.
* **De-duplication.** The SHA-256 of the file bytes is checked against a per-collection set before
  any work. The same PDF uploaded under another name is skipped and logged.
* **Failure taxonomy.** `ParseError` (corrupt, empty, unsupported) is permanent → DLQ immediately.
  Dependency errors (embedding or Qdrant unavailable) are transient → re-queued with backoff, up
  to 3 attempts, then DLQ. Every failure is recorded in `recent_failures` (`GET /ingest/status`),
  counted in Prometheus, and raises the `IngestionFailures` alert.
* **Parse cache.** OCR takes 30–60 s per page on one CPU. Parsed pages are cached by document hash
  (atomic write), so the 4 extra collections in the experiments re-used the OCR output and indexed
  in seconds.

**Measured indexing** (2 workers, 512-token chunks, production collection `policies`:
82 points, 3 shards × RF 2):

| Document | Pages | OCR pages | Chunks | Seconds |
|---|---|---|---|---|
| Motor | 3 | 3 | 9 | 170 |
| Personal Accident | 3 | 3 | 5 | 170 |
| Home | 14 | 14 | 17 | 34 (parse cache hit after a retried attempt) |
| Domestic Air Travel | 19 | 0 | 19 | 40 |
| International Air Travel | 23 | 0 | 32 | 68 |

First-time OCR runs at roughly 30–60 s per page per worker (Tesseract at 300 DPI on a shared
CPU), so the scanned documents dominate cold indexing. Re-indexing the whole corpus for the
experiments re-used the parse cache, and took 73 s (1024-token chunks, 39 chunks) to 354 s
(512/20%, 84 chunks). That time is mostly embedding, done while the online system kept serving
evaluation traffic.

| Collection | Chunks |
|---|---|
| `exp_c256_o10` | 173 |
| `exp_c512_o0` / `exp_c512_o10` / `exp_c512_o20` | 79 / 81 / 84 |
| `exp_c1024_o10` | 39 |

**Failures seen in practice (and fixed).**
* A pypdf font-map bug emitted lone UTF-16 surrogates. The cache write failed and left an empty
  cache file, and the retried job then failed on JSON parsing and went to the DLQ after 3
  attempts. Fix: strip surrogates, tolerate corrupt cache entries, write the cache atomically.
* Under first-time OCR load the workers' 3 s health-check timeout fired (the container was
  CPU-starved, not hung). Fix: a 10 s timeout.
* Embedding replicas near their memory limit timed out on large batches, and nginx replayed the
  batch on the other replica, doubling the load. Fix: inference batches of 16, no failover on
  *timeout* for the embedding tier, and a higher memory limit.

---

## 4. Monitoring, logging and alerting

* **Metrics.** Every Python service exposes `/metrics`. Prometheus discovers each replica with
  `dns_sd_configs`, so `--scale` changes appear without configuration changes. Metrics include
  throughput, end-to-end and per-stage latency histograms (P50/P95/P99 via
  `histogram_quantile`), error and rejection counters, tokens and estimated cost per model,
  provider rate-limit headers, cache hit ratios, retrieval-score distribution, ingestion
  throughput (documents, chunks, seconds per document), queue depth, and Qdrant points, shards,
  peers and dead replicas.
* **CPU and memory.** Per replica from each process's own metrics (`process_cpu_seconds_total`,
  `process_resident_memory_bytes`); Qdrant from its `memory_resident_bytes` and hardware
  counters. cAdvisor runs too, but on Docker Desktop with the containerd image store it can only
  see the root cgroup, so it supplies host totals. The load-test runner also samples
  `docker stats`.
* **Logs.** All services log one JSON object per line: `ts, level, service, instance, request_id,
  msg` and structured fields. The gateway assigns `X-Request-ID` and every hop propagates it, so
  `{service=~".+"} | json | request_id="…"` in Loki returns the full trace of one request across
  gateway, API, retrieval, embedding and generation. A redaction filter masks API keys and bearer
  tokens; a query over all logs for the `gsk_` key pattern returns nothing.
* **Alerts** (Prometheus rules → Alertmanager → webhook on the API → Loki):

| Alert | Condition | For |
|---|---|---|
| RAGHighLatency | P95 end-to-end latency > 8 s | 2 m |
| RAGHighErrorRate | error + rejected share of queries > 5% | 2 m |
| ServiceDown | any scraped replica `up == 0` | 1 m |
| ServiceUnavailable | a tier has **no** healthy replica (or its series is absent) | 1 m |
| LLMAPIFailures | any failed LLM call (after retries) or circuit breaker open | 1 m |
| LLMQuotaExhausted | a quota 429 (daily limit) in the last 10 m: answers fail fast until reset | 0 |
| HighLLMRateLimiting | 429 retries > 0.2/s | 2 m |
| IngestionFailures | any ingestion failure in 10 m | 0 |
| IngestionBacklog | > 20 pending jobs | 10 m |
| QdrantReplicaDegraded | any dead shard replica | 1 m |

**Alerts observed during this work** (Alertmanager → API webhook → Loki, query
`{service="api"} |= "ALERT "`):

| Alert | Fired (UTC) | Cause | Resolved |
|---|---|---|---|
| IngestionFailures | 12-06 14:09 | domestic PDF failed (surrogate / corrupt cache bug, §3) | yes, after the fix and re-seed |
| ServiceDown | 12-06 14:38 | replicas recreated during image rebuilds | yes, within 2 min |
| RAGHighErrorRate | 12-06 15:34 | overload in load tests: 503 backpressure, plus the gateway 502 bug (§6) | yes |
| RAGHighLatency | 12-06 15:50 | P95 > 8 s at 100 users on 1 replica | yes |
| ServiceUnavailable | 12-08 08:42 | stack restarted after Docker Desktop was relaunched | yes, within 1 min |

All three required alert types (latency, error rate, availability) fired for real causes and
resolved on their own.

---

## 5. Evaluation

### 5.1 Dataset

61 questions, each with a hand-written reference answer checked against the policy text and the
source document/pages. Category counts: 19 simple factual, 14 complex/conditional, 11
cross-document, 7 exclusions/limitations, 5 unanswerable (in-domain but not in the documents)
and 5 irrelevant (out of domain). All 10 sample questions from the brief are included.

### 5.2 Metrics

| Metric | Definition used |
|---|---|
| Faithfulness | share of the answer's claims that the retrieved contexts support |
| Answer relevancy | mean cosine similarity between the question and questions the judge generates from the answer (bge embeddings) |
| Context precision | average precision over the ranked contexts, from per-context relevance verdicts |
| Context recall | share of reference-answer statements that the contexts support |
| Answer correctness | 0.75 × factual F1 (TP/FP/FN claims vs reference) + 0.25 × embedding similarity |
| Doc / page hit rate | share of annotated source documents (pages) present among the retrieved chunks; no LLM |
| Abstention | correct-abstention rate for unanswerable and for irrelevant questions, and false-abstention rate for answerable ones, reported separately |
| Latency | client-side end-to-end mean and P95 |

**Baseline with the real LLM** (chunk 512, overlap 10%, top-k 5, dense; generator Groq
`qwen/qwen3.8-27b`, judge `openai/gpt-oss-120b`; all 61 questions answered with 0 errors;
`evaluation/results/B_baseline/`).

| Metric | Value | Over |
|---|---|---|
| Faithfulness | **0.866** | judged answerable questions |
| Answer relevancy | 0.774 | 〃 |
| Context precision | 0.634 | 〃 |
| Context recall | 0.759 | 〃 |
| Answer correctness | **0.769** | 〃 |
| Doc / page hit rate | 0.974 / 0.863 | 51 answerable |
| Irrelevant questions refused | **5/5 (1.00)**, all by gate 1, 29–86 ms, no LLM call | 5 |
| Unanswerable questions refused | **4/5 (0.80)**, all by gate 2 (`INSUFFICIENT_CONTEXT`) | 5 |
| False abstention (answerable) | 4/51 (0.078) | 51 |
| Latency, client-side | mean 1.25 s · P50 1.18 s · P95 2.42 s | 61 |
| Tokens / query | 2,475 prompt + 184 completion | 56 LLM calls |
| Cost | $0.152 for the run, **≈ $0.0027 per answered query** | at $0.80 / $4.00 per M tokens |

**Judge coverage.** The judge model's free quota (200K tokens/day, ~4K tokens per judged
question) covers ~45 questions a day. At the time of writing **34 of the 51 answerable questions
are judged**: all 19 simple-factual and 14 complex/conditional, and 1 of 11 cross-document; the
exclusion questions are still queued. Faithfulness, relevancy, precision, recall and correctness
above are means over those 34; every other row covers the whole set. The judging job resumes
on its own as the quota refills, and `python evaluation/report.py` regenerates
`evaluation/results/comparison.md` with the final numbers.

**By category** (judged questions):

| Category | n judged | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | Abstention rate |
|---|---|---|---|---|---|---|---|
| Simple factual | 19/19 | 0.844 | 0.732 | 0.572 | 0.684 | 0.722 | 0.16 (false) |
| Complex / conditional | 14/14 | 0.890 | 0.820 | 0.697 | 0.887 | 0.850 | 0.00 |
| Cross-document | 1/11 | – | – | – | – | – | 0.09 (false) |
| Unanswerable | – | – | – | – | – | – | 0.80 (correct) |
| Irrelevant | – | – | – | – | – | – | 1.00 (correct) |

**Where latency goes** (means over the run): query embedding 30 ms, Qdrant 31 ms, retrieval
service 61 ms (88 ms seen from the API), LLM **1,201 ms**. The LLM is 97% of end-to-end time.

**What the errors show.**

* **Abstention is precise but slightly over-cautious.** All 4 false abstentions are the LLM
  (gate 2) declining when the right document *was* retrieved but the exact clause was missing or
  garbled. In SF13 the Rs. 500 towing limit is on an OCR'd page of the scanned motor policy. In
  SF04 the international wording's pages 4–6 were retrieved, but not the chunk stating the
  62/92-day limit. These are retrieval-granularity and OCR problems (§9), not threshold problems;
  gate 1 never rejected an answerable question.
* **The missed unanswerable question (UA03, cyber cover)** is a near miss rather than a
  hallucination: the model said the policy has no explicit cyber exclusion and cited a real
  "computer systems records" exclusion. The reference answer expects a plain "not covered by
  these documents".
* **Simple factual questions score lower on context precision (0.57) than complex ones (0.70).**
  A one-fact question has one relevant chunk among five, so average precision is lower by
  construction, even though recall is fine. This is a reason to try smaller top-k or
  reranking for factual lookups.


### 5.3 Experiments

One factor at a time around the baseline (chunk 512 tokens, overlap 10%, top-k 5, dense only).
Each chunking variant was indexed into its own collection **through the production ingestion
pipeline while the system kept serving** (`POST /ingest/reindex`); query-time parameters (top-k,
rerank, hybrid) are per-request overrides, so no redeploy was needed.

**Retrieval quality and cost** (all 61 questions; hit rates over the 51 answerable ones, where one
question ≈ 2 points; latency measured with the simulated LLM, 800 ms median, so it isolates the
retrieval-side cost; A–G ran with 4 concurrent evaluation workers, H and I with 2, so compare
latencies across those groups only roughly):

| Config | Change | Doc hit | Page hit | Prompt tokens / query | Retrieval ms (mean) | End-to-end mean / P95 |
|---|---|---|---|---|---|---|
| A_c256 | chunk 256 | 0.959 | **0.899** | **1,477** | 85 | 0.90 / 1.68 s |
| **B_baseline** | 512 / 10% / k5 | 0.974 | 0.863 | 2,854 | 98 | 0.90 / 1.66 s |
| C_c1024 | chunk 1024 | 0.979 | 0.642 | 5,434 | 96 | 0.87 / 1.28 s |
| D_o0 | overlap 0% | 0.967 | 0.843 | 2,832 | 179 | 1.01 / 1.65 s |
| E_o20 | overlap 20% | 0.944 | 0.820 | 2,911 | 106 | 0.98 / 1.59 s |
| F_k3 | top-k 3 | 0.940 | 0.814 | 1,826 | 84 | 0.89 / 1.40 s |
| G_k10 | top-k 10 | **1.000** | **0.948** | 5,491 | 81 | 0.88 / 1.37 s |
| H_rerank | cross-encoder top-10 → 5 | 0.951 | 0.830 | 2,816 | **2,111** | 2.95 / 4.94 s |
| I_hybrid | dense + BM25 (RRF) | 0.976 | 0.892 | 2,856 | **57** | **0.81 / 1.28 s** |

**End to end with the real LLM.** The configurations were re-run through the live system with
Groq on a stratified 18-question subset (`evaluation/subset_experiments.txt`: 6 simple, 4
complex, 4 cross-document, 2 exclusion and 2 unanswerable questions). On the free tier, one
configuration costs ~50–100K generator tokens and ~65K judge tokens, against 200K/day per model.

*Baseline vs hybrid search* (same subset, same generator `qwen/qwen3.8-27b`, fully generated):

| Config | Doc hit | Page hit | False abstentions | Unanswerable refused | Mean latency | P95 latency | Prompt tokens | Cost / query |
|---|---|---|---|---|---|---|---|---|
| B_baseline (dense) | 0.969 | 0.781 | 1/16 | 1/2 | 1.46 s | 2.54 s | 2,515 | $0.0029 |
| **I_hybrid** (dense + BM25) | 0.922 | **0.844** | 1/16 | 1/2 | **1.36 s** | **1.86 s** | 2,464 | **$0.0027** |

This matches the retrieval-only study: hybrid search localises the answer better (+6 points of
page hit) at no extra cost and slightly lower latency. It improved both cross-document
questions that differ (CD06, CD07). It lost one exclusion question (EX06, home policy): the
query's generic exclusion vocabulary made BM25 favour travel-policy chunks, pushing out the
only home-policy chunk. Keyword fusion helps with exact terms but can be pulled towards the
wrong product by generic vocabulary. Judged quality for the hybrid answers is queued behind the baseline (see judge
coverage, §5.2).

*Chunk 256 vs baseline: context quality.* Context precision and context recall depend only on
the retrieved passages and the reference answer, not on the generator. So the fully judged
chunk-256 run (answers generated earlier with `gpt-oss-20b`) can be compared with the baseline on
those two metrics, over the 11 questions judged in both runs:

| Config | Context precision | Context recall | Page hit | Prompt tokens |
|---|---|---|---|---|
| B_baseline (chunk 512) | 0.567 | 0.605 | 0.909 | 2,539 |
| **A_c256** (chunk 256) | **0.721** | **0.882** | **1.000** | **1,328** |

Smaller chunks give the LLM fewer, more relevant passages: precision +15 and recall +28 points
with **48% fewer prompt tokens**, i.e. about half the generation cost and quota per query. With
n = 11, one question moves recall by ~9 points, so this is a strong signal rather than a precise
estimate. Faithfulness and correctness are not compared here because the generators differ.

**Not finished on the free tier.** The judged chunk-256 and top-k-10 runs with the current
generator stopped when its daily quota ran out (`STOP: A_c256_judged had 13 failed queries`).
The scripts resume where they stopped once the quota refills (§README 6):
`run_all_judged.sh` regenerates only incomplete configurations, `judge_pending.py` judges them,
and `subset_compare.py` writes the comparison to `evaluation/results/subset_comparison.md`.

**Recommendation.** Make **hybrid search** the default (better page localisation, no cost) and
consider **chunk 256** where token budget matters (half the cost, better context precision and
recall on the judged subset). Keep top-k 5 (k 10 reaches 100% document hit but doubles tokens)
and reranking off on CPU.


**Trade-offs.**

* **Chunk size.** Smaller chunks localise evidence better (page hit 0.90 at 256 vs 0.64 at 1024,
  because a 1024-token chunk spans several pages and its citation points at the first) and halve
  the prompt (≈ halving LLM cost and time-to-first-token). Larger chunks find the right
  *document* slightly more often, since a cross-document question needs fewer chunks per policy,
  but they dilute the context with unrelated clauses and quadruple the tokens. 512 is the
  balanced choice; 256 is attractive where token cost dominates.
* **Overlap.** The differences are within one or two questions. 10% is best. 20% is slightly
  worse because overlapping neighbours of the same clause crowd the top-5 and reduce diversity;
  0% occasionally splits a condition from the benefit it qualifies.
* **Top-k.** Recall rises monotonically with k (doc hit 0.94 → 0.97 → 1.00), but prompt tokens
  rise linearly, so cost roughly doubles from k5 to k10. More, weaker passages also give the
  LLM more chances to cite something irrelevant (lower context precision). k=5 is the
  cost/recall knee; k=10 is worth it for cross-document questions.
* **Reranking.** On this corpus the general-domain cross-encoder (`ms-marco-MiniLM-L-6`, web
  search queries) did **not** improve retrieval (0.951 vs 0.974 doc hit) and added ~2 s per query
  on CPU even after batching and truncating candidates to ~300 tokens. Legal/insurance wording is
  far from MS MARCO, and the bge bi-encoder already ranks well. It stays available per request
  but off by default.
* **Hybrid search.** The best configuration: page hit +3 points over dense-only at the same
  token cost and no measurable latency penalty (the dense and fused searches go to Qdrant in one
  `query_batch_points` round trip).
  BM25 rescues exact terms the dense model blurs: "CNIC", "PIR", "Rs. 500", "21 days", policy
  section names. Hybrid is recommended as the production default.

### 5.4 Abstention threshold calibration

The top dense similarity of every question in a retrieval-only pass:

| Category | n | min | mean | max |
|---|---|---|---|---|
| Simple factual | 19 | 0.704 | 0.766 | 0.825 |
| Complex / conditional | 14 | 0.629 | 0.743 | 0.807 |
| Cross-document | 11 | 0.705 | 0.727 | 0.769 |
| Exclusions | 7 | 0.679 | 0.750 | 0.824 |
| Unanswerable (in-domain) | 5 | 0.639 | 0.705 | 0.759 |
| Irrelevant (out of domain) | 5 | **0.479** | 0.493 | **0.504** |

The threshold of **0.55** sits in the gap between the highest irrelevant question (0.504) and the
lowest answerable one (0.629): all five irrelevant questions are rejected by gate 1 in ~100 ms
with no LLM call, and no answerable question is. In-domain unanswerable questions (premium for a
specific car, average settlement time, pets, cyber cover, spacecraft) score 0.64–0.76, inside the
answerable range, because they share vocabulary with the policies. **No similarity threshold can
separate them**; they must be caught by gate 2 (the LLM's `INSUFFICIENT_CONTEXT`). This is why the
two-layer design exists, and why abstention is evaluated per category.

---

## 6. Load testing

Simulated LLM (median 800 ms, log-normal), Locust on the host through the gateway, 60 s per run,
users wait 0.5–1.5 s between requests, answer cache off. api, retrieval, embedding and
generation are scaled together. Graphs: `loadtest/results/mock/scaling.png`, `resources.png`.

| Replicas | Users | Req/s | Avg (ms) | P95 (ms) | P99 (ms) | Error rate | API CPU % | Embedding CPU % | Generation CPU % | Qdrant CPU % (3 nodes) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.54 | 822 | 1400 | 1400 | 0.0% | 6.1 | 8.9 | 9.1 | 8.1 |
| 1 | 10 | 5.36 | 857 | 1500 | 1700 | 0.0% | 13.4 | 13.4 | 10.4 | 10.1 |
| 1 | 25 | 11.59 | 1137 | 2100 | 2600 | 0.0% | 27.0 | 18.8 | 18.3 | 18.0 |
| 1 | 50 | 14.30 | 2408 | 5700 | 8100 | 0.0% | 37.9 | 20.8 | 23.9 | 20.5 |
| 1 | 100 | 24.32 | 2860 | 8700 | 11000 | 44.9% | 42.2 | 15.2 | 19.3 | 15.7 |
| 2 | 1 | 0.51 | 856 | 1600 | 1800 | 0.0% | 17.6 | 15.0 | 12.9 | 8.2 |
| 2 | 10 | 5.24 | 909 | 1500 | 1900 | 0.0% | 24.3 | 13.3 | 14.2 | 10.8 |
| 2 | 25 | 12.63 | 969 | 1700 | 2400 | 0.0% | 35.8 | 27.6 | 24.4 | 16.8 |
| 2 | 50 | 14.37 | 2414 | 5500 | 7400 | 0.0% | 80.5 | 40.1 | 53.5 | 37.5 |
| 2 | 100 | 25.55 | 2702 | 6500 | 8600 | 0.0% | 70.2 | 23.3 | 40.1 | 26.2 |
| 4 | 1 | 0.54 | 872 | 1400 | 1500 | 0.0% | 28.5 | 23.8 | 24.1 | 6.5 |
| 4 | 10 | 4.95 | 987 | 1700 | 2300 | 0.0% | 47.6 | 46.0 | 45.7 | 21.3 |
| 4 | 25 | 10.89 | 1272 | 2300 | 2800 | 0.0% | 93.0 | 77.9 | 67.1 | 38.0 |
| 4 | 50 | 20.89 | 1355 | 2700 | 3400 | 0.0% | 90.0 | 57.2 | 68.3 | 32.9 |
| 4 | 100 | 26.84 | 2474 | 5700 | 8000 | 0.0% | 112.1 | 75.9 | 82.1 | 34.6 |

![Throughput, latency and error rate vs users for 1, 2 and 4 replicas](../loadtest/results/mock/scaling.png)

![CPU and memory per tier at peak load for 1, 2 and 4 replicas](../loadtest/results/mock/resources.png)

* **Scaling.** At 100 users throughput rises 24 → 26 → 27 req/s from 1 to 4 replicas, while the
  error rate falls 45% → 0% → 0% and P95 falls 8.7 → 6.5 → 5.7 s. At 50 users, 4 replicas cut
  mean latency from 2.4 s to 1.4 s (+46% throughput).
* **1-replica errors are deliberate backpressure:** 100 users exceed the API's 64 in-flight
  limit, so the excess gets an immediate `503 + Retry-After` instead of an unbounded queue.
* **Gateway bug found by this test:** nginx counted backpressure 503s toward `max_fails` and
  marked all API replicas down, turning them into 502s (19% errors at 2 replicas / 100 users,
  kept in `summary_before_gateway_fix.csv`). With `max_fails=0` on busy-503 tiers, that point
  dropped to 0% errors.
* **Bottleneck (from Prometheus per-stage timings).** The LLM stage stays flat (~0.9 s). The
  growth is in retrieval (0.28 s → 2.3 s at 1 replica, 100 users), where embed + Qdrant account
  for only ~0.5 s: the rest is queueing in the single-process Python services on a shared 8-core
  host. At 1 replica, the generation concurrency limit (16) also adds ~0.36 s of queue wait.
  4 replicas remove most of it, but all replicas share the same CPUs, so gains flatten.
* **Real LLM (Groq).** The provider, not the system, sets the ceiling: the free tier allows
  8K tokens/minute and 200K tokens/day per model, and a query costs ~2.7K tokens, so sustained
  real throughput is **~3 queries/minute (0.05 req/s) and ~70 queries/day**, whatever the replica
  count. A Locust matrix against the real model would therefore only measure Groq's quota (and
  spend a day of it in one minute at 10 users). The real-LLM figures come instead from the
  61-question sequential run (1 user, paced): mean 1.25 s, P95 2.42 s, LLM 1.2 s of it (§5.2).
  The behaviour beyond the quota is covered by the `quota` fault scenario and a real incident:
  requests fail fast with `503 + Retry-After`, nothing queues or crashes (§7).

---

## 7. Fault tolerance

`scripts/fault_tests.py` injects each fault into the running stack under background query
traffic and checks the expected behaviour automatically; evidence (status codes, latencies, log
lines) is in `reports/fault_tests.json`. Scenarios that need a controllable LLM ran against the
simulated LLM; the abstention scenario ran against the real Groq model, since only a real LLM can
exercise gate 2. **All 9 scenarios pass.**

| Scenario | Injected fault | Observed behaviour | Result |
|---|---|---|---|
| Embedding replica down | `docker stop` one of 2 embedding replicas under traffic | 162/162 queries succeeded (P95 1.8 s); nginx re-resolved the tier and routed to the survivor | PASS |
| Qdrant node down | `docker stop qdrant-3` under traffic | 222/222 queries succeeded; all 82 points still visible, because every shard has a second replica on a live node | PASS |
| LLM API down | simulated provider returns 503 | first 5 requests: bounded retries (3), then a clean 503 after 7.5–9.7 s; circuit breaker opened, so the next ones failed in **95–162 ms**; after the 20 s cooldown the first query succeeded | PASS |
| LLM quota exhausted | simulated provider returns Groq's daily-quota 429 (`tokens per day`, `Retry-After: 25`) | no retries (0 retry log lines); first request failed in 1.1 s, the rest in ~0.2 s with `Retry-After` counting down 25 → 23; service recovered when the window passed | PASS |
| Overload | 300 simultaneous queries (API admits 64 in flight per replica) | 289 answered, 11 rejected immediately with `503 + Retry-After`; nothing crashed or restarted | PASS |
| Invalid document | upload of a corrupt PDF | worker logged `ingestion failed permanently` (reason `invalid_document`), job moved to the DLQ, both workers stayed healthy | PASS |
| Duplicate document | re-upload of an indexed policy under another name | SHA-256 match → `duplicate content skipped`; point count unchanged (82) | PASS |
| No relevant context | 2 out-of-domain + 2 in-domain-unanswerable questions, real LLM | out-of-domain refused by gate 1 in 77–94 ms with no LLM call (top score ≈ 0.50); unanswerable refused by gate 2 (`llm_insufficient_context`) in 0.6–0.8 s | PASS |
| Re-index while serving | full re-ingestion of the corpus into a new collection (OCR included, 168 s) under 4 users of traffic | 521/521 queries succeeded (P95 2.2 s) during ingestion | PASS |

**A real incident, and the fix it led to.** During the evaluation the generator's free-tier
quota ran out (`429 … tokens per day (TPD): Limit 200000, Used 199286`). The system stayed up
and every failure was visible: `RAGHighErrorRate` fired in Alertmanager and was logged in Loki, the
circuit breaker opened, and clients got 503s instead of hangs. But each request still spent the
full retry budget (3 retries honouring `Retry-After`) and took **~60 s** to fail, because the
generation service treated the daily-quota 429 like a transient per-minute one. Retrying cannot
help until the provider's window resets. The generation service now recognises a quota 429 (a
`per day` limit, or a `Retry-After` longer than the in-request retry budget), trips the breaker
for exactly the provider-stated period, and the API forwards that `Retry-After` to the client. The
`quota` scenario above reproduces the incident: failure time dropped from ~60 s to ~0.2 s, with
no wasted provider calls. Operationally, the model is configuration: switching the generator
to `qwen/qwen3.8-27b` was one line in `.env`.


---

## 8. Bottlenecks

Where the time and the limits go, from the per-stage timings (`timings_ms`, Prometheus
histograms) and the load and fault tests:

1. **The LLM provider's quota is the binding production limit.** With the real model a query
   costs ~2.7K tokens and takes ~1.2 s, of which the LLM is ~1.1 s (§5). The free tier allows
   8K tokens/minute and 200K tokens/day per model, i.e. **~3 queries/minute and ~70
   queries/day**, independent of how many replicas run. No amount of horizontal scaling helps;
   the levers are fewer tokens per query (chunk 256 or top-k 3 cut prompt tokens by 35–50%, §5.3),
   the answer cache (repeated questions cost 0 tokens), a paid tier, or several providers or
   models behind the same OpenAI-compatible client.
2. **With the provider removed (simulated LLM), CPU queueing in the Python services.** At 100
   users the LLM stage stays flat at ~0.9 s while retrieval grows from 0.28 s to 2.3 s at 1
   replica; embedding + Qdrant account for only ~0.5 s of that, the rest is waiting for a
   single-process event loop (§6). Replicas remove most of it (P95 8.7 → 5.7 s, errors 45% → 0%),
   but every replica shares the same 8 cores, so throughput flattens at ~25–27 req/s.
3. **Cross-encoder reranking on CPU** is the most expensive optional stage: ~2 s per query even
   after batching and truncation, and under load it saturated the embedding tier's memory until
   it was given its own concurrency limit and load-shedding (`503 reranker busy`). With no quality
   gain on this corpus (§5.3) it is off by default.
4. **OCR ingestion** is the slowest offline step (~170 s for a 3-page scanned policy, CPU-bound
   Tesseract). It runs in the worker tier, so it never blocks queries (521/521 succeeded during a
   full re-index, §7), and more workers scale it linearly up to the host's cores.
5. **Gateway configuration, found by load testing.** nginx's default `max_fails` counted
   deliberate backpressure 503s as failures and briefly took every API replica out of rotation
   (19% 502s at 2 replicas / 100 users). `max_fails=0` on busy-503 tiers removed it (§6).

What is *not* a bottleneck: Qdrant (3 nodes, ~10–35% CPU at peak, ~175 ms per search including
replication fan-out) and query embedding (~15 ms of inference, ~96 ms through the balancer).


---

## 9. Limitations and future work

**Limitations**

* **Single host.** Every replica shares one 8-core laptop, so "horizontal" scaling is bounded by
  the same CPUs; the load tests show where the tiers saturate, not the throughput of a real
  cluster. Qdrant's 3 nodes share one disk, so replication protects against process failure,
  not hardware failure.
* **OCR quality.** The three scanned policies are OCR'd with Tesseract. Stamps, signatures and
  table rules produce noise that the cleaner filters heuristically, and a few garbled words
  remain (e.g. in the riot and strike endorsement), which can hide a clause from retrieval.
  The Home wording is a set of fire-policy endorsements with no schedule, so questions about its
  limits can only be answered at the level of those clauses.
* **Small evaluation set.** 61 questions (51 answerable): one question moves a rate by about two
  points, so differences below ~4 points between configurations are within noise. The
  reference answers were written by one person.
* **LLM judge.** The Ragas-style metrics are computed by an LLM (`openai/gpt-oss-120b`) and inherit its
  biases; it is a different, larger model than the generator, which limits self-preference,
  but it is not human grading.
* **Provider limits.** The Groq free tier (per-minute token budget) caps real end-to-end
  throughput far below what the infrastructure sustains; real-LLM load tests therefore use few
  users, and infrastructure scaling is measured with the simulated LLM.
* **Per-container metrics on Docker Desktop.** cAdvisor cannot resolve containers under the
  containerd image store; per-replica CPU/memory come from process metrics and `docker stats`.

**Future work**

* Kubernetes deployment with an HPA on embedding (CPU) and generation (in-flight requests), and
  Qdrant on separate nodes/disks.
* Hybrid search as the default (best configuration in §5.3), plus a domain-tuned reranker or an
  LLM reranker for cross-document questions.
* Streaming responses (SSE) to cut perceived latency, and semantic answer caching.
* Better OCR (layout-aware models) for the scanned policies, and table extraction for benefit
  schedules.
* OpenTelemetry traces exported to Tempo, linked from the Loki request ID.
* A larger evaluation set with several annotators, and a human-graded subset to calibrate the
  judge.
