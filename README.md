# RAGOps: a scalable RAG system for insurance policy QA

A production-style Retrieval-Augmented Generation system that answers questions about the
**UBL Insurers policy wordings** (motor, home, personal accident, domestic and international
air travel). The project focuses on the operational side of RAG: services that scale
independently, containerized deployment, sharded and replicated vector storage, monitoring,
centralized logging, alerting, load testing, fault-injection tests and automated quality
evaluation.

![Architecture](docs/architecture.svg)

| Requirement | Implementation |
|---|---|
| Vector database | **Qdrant 1.14**, 3-node cluster, 3 shards × replication factor 2, persistent volumes |
| Embedding model | **BAAI/bge-small-en-v1.5** (open source, ONNX via fastembed), 384-dim; BM25 sparse vectors for hybrid search; MiniLM cross-encoder reranker |
| LLM inference | **Groq** (OpenAI-compatible) `qwen/qwen3.8-27b`; any OpenAI-compatible endpoint works; simulated LLM for infrastructure tests |
| REST API | **FastAPI** (OpenAPI docs at `/docs`) |
| Containers / orchestration | **Docker Compose**: one image per service, `--scale` per tier |
| API gateway / load balancing | **nginx 1.28**: per-request round-robin, live DNS re-resolution, failover |
| Monitoring | **Prometheus + Grafana**: 4 provisioned dashboards, 10 alert rules, Alertmanager |
| Centralized logging | **Grafana Loki + Alloy**: structured JSON logs from every container |
| Load testing | **Locust**: 1/2/4 replicas × 1/10/25/50/100 users |
| RAG evaluation | Ragas metric definitions computed by an LLM judge (`evaluation/llm_judge.py`), with parallel workers |
| Caching (bonus) | **Redis**: embedding, retrieval and answer caches |
| Message queue (bonus) | **Redis Streams** consumer group feeding the ingestion workers, with a dead-letter queue |
| Other bonus items | hybrid dense+sparse search with RRF, cross-encoder reranking, document versioning and incremental indexing, CI with an evaluation regression gate |

**Results at a glance** (details and analysis in the [technical report](docs/REPORT.md)):

| | |
|---|---|
| Answer quality, real LLM | faithfulness 0.87 · answer correctness 0.77 · context recall 0.76 |
| Retrieval | right document in top 5 for 97% of answerable questions, right page for 86% |
| Abstention | 5/5 off-topic refused before the LLM; 4/5 unanswerable refused; 8% false abstentions |
| Latency / cost | mean 1.25 s, P95 2.42 s · ≈ $0.0027 per query |
| Scaling (simulated LLM, 100 users) | 1 → 4 replicas: errors 45% → 0%, P95 8.7 → 5.7 s |
| Fault tests | 9/9 pass (`reports/fault_tests.md`) |

---

## 1. Quick start

**Prerequisites:** Docker Desktop (or Docker Engine) with Compose v2, about 6 GB of free RAM,
and a free [Groq API key](https://console.groq.com/keys). Python 3.11 on the host is needed
only for the load and fault test scripts.

```bash
cp .env.example .env          # then put your key in LLM_API_KEY=...
docker compose up --build -d
python scripts/wait_ready.py  # waits until all 5 policies are indexed (OCR takes ~2-4 min the first time)
```

| URL | What |
|---|---|
| http://localhost:8080/docs | API documentation (Swagger UI) |
| http://localhost:3000 | Grafana (admin / `GRAFANA_ADMIN_PASSWORD`) |
| http://localhost:9090 | Prometheus (targets, alerts) |
| http://localhost:9093 | Alertmanager |
| http://localhost:6333/dashboard | Qdrant dashboard (localhost only) |

```bash
curl -s localhost:8080/query -H 'Content-Type: application/json' \
  -d '{"question": "Does motor insurance cover damage caused by flooding?"}' | python -m json.tool
```

**Without an API key**, run the full stack against the simulated LLM. Set these two lines in `.env`:
`LLM_PROVIDER=mock` and `LLM_BASE_URL=http://mock-llm:8000/v1`.

**Public "live URL" for Grafana** (Cloudflare quick tunnel, no account needed). In `.env`, set a
strong `GRAFANA_ADMIN_PASSWORD` and `GRAFANA_ANONYMOUS=true` (visitors can view every dashboard,
including the Loki logs dashboard, but cannot edit anything), then:
```bash
docker compose up -d --no-build grafana                  # apply the .env settings
docker compose --profile tunnel up -d tunnel
docker compose --profile tunnel logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```
* The URL works while this machine and the stack are running, and **changes whenever the tunnel
  restarts**. Re-run the last command for the current one; a named tunnel on a Cloudflare
  account gives a fixed hostname.
* Grafana only reads `GRAFANA_ADMIN_PASSWORD` when its database is first created. To change it
  later: `docker compose exec grafana grafana cli admin reset-admin-password '<new password>'`.
* Stop publishing with `docker compose --profile tunnel stop tunnel`.

---

## 2. Architecture

There are two pipelines. They are deployed independently and share the Qdrant cluster, the
embedding service (the same model and preprocessing on both sides) and Redis.

**Offline pipeline (ingestion).** Documents enter through `POST /ingest` (upload) or through the
one-shot `ingestion-seed` service, which queues the dataset snapshot on every `up`. Jobs go into
a **Redis Stream consumer group**, so N `ingestion-worker` replicas share the queue. Each job runs
the same steps:

1. **Duplicate detection and versioning.** The worker hashes the file with SHA-256. Identical
   bytes (under any file name) are skipped. A changed file with the same name becomes version
   *n+1*: the new chunks are upserted first, then the old version's points are deleted, so
   queries never see a gap.
2. **Parsing.** Text comes from `pypdf`. Pages without a text layer are rendered at 300 DPI and
   OCR'd with **Tesseract** (the Home, Motor and Personal Accident wordings are scanned images).
   Parsed pages are cached by hash, so re-indexing with other chunk settings never repeats OCR.
3. **Cleaning.** Ligatures and whitespace are normalized, words hyphenated across lines are
   rejoined, and running headers, footers and page numbers are removed.
4. **Chunking.** Chunks are section-aware and measured in tokens of the embedding model's own
   tokenizer (chunk size and overlap are configurable). Each chunk gets a
   `[Policy | Section]` header.
5. **Embedding.** Dense and BM25 sparse vectors come from the embedding service, in batches.
6. **Upsert.** Points use deterministic UUIDv5 IDs, so a re-delivered job is idempotent. The
   payload holds `doc_id`, `doc_name`, `product`, `page`, `page_end`, `section`, `chunk_index`
   and `version`.
7. **Failure handling.** Permanent failures (corrupt or empty documents) are logged, recorded and
   sent to the DLQ. Transient failures (a dependency is down) are re-queued with backoff, up to
   3 attempts. Stale jobs left by crashed workers are reclaimed with `XAUTOCLAIM`.

**Online pipeline (query).**
`client → nginx gateway → query API → retrieval service → (embedding service, Qdrant) → abstention gate → generation service → LLM API`.

* **Retrieval.** The query is embedded with the bge query instruction. Search is dense by
  default; hybrid mode (dense + BM25 fused with RRF) and cross-encoder reranking of the top 20
  can be switched on per request.
* **Abstention, two layers.**
  1. If the best dense similarity is below `ABSTAIN_THRESHOLD`, the API abstains without calling
     the LLM (cheap, and it catches off-topic questions).
  2. Otherwise the LLM is told to answer only from the numbered context and to reply
     `INSUFFICIENT_CONTEXT` when the context does not support an answer.
* **Response.** The answer comes with numbered citations, which map to `sources` (document,
  page, section, score, snippet). The response also returns per-stage timings, token usage,
  estimated cost and the request ID.

**Why every hop goes through the gateway.** Docker's DNS round-robin balances per connection, and
pooled keep-alive connections stick to one replica. nginx with `server … resolve` balances *per
request*, picks up `--scale` changes within 5 s, and retries a failed replica on another one.
Qdrant sits behind the same balancer, so losing a node never breaks the client connection.

| Service | Image | Scaling | State |
|---|---|---|---|
| gateway | nginx 1.28 | 1 (stateless; could run as N behind a VIP) | — |
| api | `services/api` | `--scale api=N` | — |
| retrieval | `services/retrieval` | `--scale retrieval=N` | — |
| embedding | `services/embedding` | `--scale embedding=N` | — |
| generation | `services/generation` | `--scale generation=N` | — |
| ingestion-worker | `services/ingestion` | `--scale ingestion-worker=N` | — |
| qdrant-1..3 | qdrant 1.14 | sharding + replication | volume per node |
| redis | redis 7.4 | 1 (AOF persistence) | volume |
| prometheus, alertmanager, grafana, loki, alloy, cadvisor | upstream images | independent | volumes |
| mock-llm | `services/mock_llm` | 1 | — |

### Resilience features
* **Health checks.** `/health` (liveness) and `/ready` (dependencies) on every service, wired
  into Compose `healthcheck` and `depends_on: service_healthy`.
* **Timeouts everywhere.** Connect timeouts are 2 s. Each hop has its own read timeout (5–120 s),
  and Qdrant and the LLM have their own client timeouts.
* **Bounded retries with exponential backoff and jitter.** Service calls retry at most 2 times
  through the balancer, so a retry lands on a different replica. LLM calls retry at most 3 times
  and honour `Retry-After` on 429. Generation is never retried at the API level, which avoids
  retry amplification against a rate-limited provider.
* **Circuit breaker on the LLM API.** After 5 consecutive failures the breaker fails fast for
  20 s.
* **Backpressure.** Each API replica admits at most `MAX_INFLIGHT` queries. Generation has a
  per-replica LLM concurrency semaphore with a queue timeout. Both reject with
  `503 + Retry-After` instead of queuing without limit.
* **Graceful degradation.** If reranking fails, the vector order is kept. If Redis fails, the
  request continues without the cache.
* **Secrets.** The LLM key is passed as a Docker secret (`/run/secrets/llm_api_key`) from the
  git-ignored `.env`. It is never baked into an image, and log lines are filtered to redact key
  and bearer-token patterns.

---

## 3. API

Interactive documentation: `GET /docs` (OpenAPI). Main endpoints, through the gateway on `:8080`:

### `POST /query`
```json
{ "question": "Does home insurance cover theft? What conditions apply?",
  "top_k": 5, "rerank": false, "hybrid": false, "use_cache": true }
```
Optional overrides, used by the experiments: `collection`, `top_k`, `rerank`, `hybrid`, `abstain_threshold`.

Response (abridged):
```json
{ "request_id": "3f9c…", "answer": "Theft is covered only when … [1][3]",
  "abstained": false, "abstain_reason": null,
  "sources": [{"ref": 1, "doc_name": "Home-Insurance-Policy-Wording.pdf", "product": "home",
               "page": 4, "section": "Section Ii - Burglary", "score": 0.83, "snippet": "…"}],
  "retrieved": [{"id": "…", "doc_name": "…", "page": 4, "score": 0.83}],
  "contexts": ["[Home Insurance Policy | …] …"], "top_score": 0.83,
  "timings_ms": {"retrieval_embed": 14.2, "retrieval_qdrant": 6.8, "retrieval": 28.1, "llm": 612.0, "total": 655.3},
  "usage": {"prompt_tokens": 2310, "completion_tokens": 141, "total_tokens": 2451},
  "cost_usd": 0.000127, "model": "qwen/qwen3.8-27b", "cached": false }
```
Errors: `422` invalid input. `503` with `Retry-After` means backpressure, or that the vector
store or LLM is unavailable.

### `POST /ingest` (multipart)
Fields: `file` (pdf, txt or md, up to 50 MB), optional `collection`, `chunk_size` and
`chunk_overlap`. Returns `202 {"job_id", "sha256", ...}`. The document is indexed
asynchronously by the workers.

### `POST /ingest/reindex`
`{"collection": "exp_c256_o10", "chunk_size": 256, "chunk_overlap": 0.1}` queues the whole
dataset snapshot into a collection. The experiments use this.

### `GET /ingest/status?collection=policies`
Returns the document registry (hash, version, chunks, pages, OCR pages, indexing time), the
queue depth and recent failures.

### Ops endpoints
`GET /health`, `GET /ready` and `GET /metrics` on every service. `GET /gateway/health` on the gateway.

---

## 4. Dataset

`data/raw/` holds the fixed dataset snapshot: the five PDFs listed at
https://ublinsurers.com/media/policy-wordings, downloaded on 2026-12-06. Checksums are in
`data/manifest.json`.

| File | Product | Pages | Text layer |
|---|---|---|---|
| Motor-Insurance-Policy-Wording.pdf | Motor | 3 | scanned → OCR |
| Home-Insurance-Policy-Wording.pdf | Home | 14 | scanned → OCR |
| Personal-Accident-Insurance-Policy-Wording.pdf | Personal accident | 3 | scanned → OCR |
| Domestic-Air-Travel-Policy-Wording.pdf | Domestic air travel | 19 | text |
| Policy-Wording-ScheduleEx.-Countries.pdf | International air travel | 23 | text |

The evaluation set (`evaluation/dataset.jsonl`, 61 questions) has a reference answer and source
references (document and pages) for every question. The answers were written and checked by hand
against the policy text (the OCR'd text for the scanned documents). It includes all ten sample
questions from the assignment brief.

| Category | Required | In set | IDs |
|---|---|---|---|
| Simple factual | 15 | 19 | SF01–SF19 |
| Complex / conditional | 10 | 14 | CC01–CC14 |
| Cross-document | 10 | 11 | CD01–CD11 |
| Exclusions / limitations | 5 | 7 | EX01–EX07 |
| Unanswerable (in-domain, not in documents) | 5 | 5 | UA01–UA05 |
| Irrelevant (out of domain) | 5 | 5 | IR01–IR05 |

Each line looks like this:

```json
{"id": "SF11", "category": "simple_factual", "question": "Does motor insurance cover damage caused by flooding?",
 "reference_answer": "Yes. Section I of the motor (private car) policy covers loss of or damage to the car ... caused by flood, hail, wind, ...",
 "sources": [{"doc": "Motor-Insurance-Policy-Wording.pdf", "pages": [1]}]}
```

Unanswerable and irrelevant items have no sources; the expected behaviour is to abstain.

---

## 5. Monitoring, logging and alerts

**Grafana dashboards** are provisioned from code: `monitoring/grafana/generate_dashboards.py`
generates `monitoring/grafana/dashboards/*.json`.

| Dashboard | Contents |
|---|---|
| *RAGOps — Query Pipeline Overview* | throughput, P50/P95/P99 end-to-end latency, per-stage latency (embedding / Qdrant / rerank / LLM), error rate, abstention rate, token consumption, estimated LLM cost, cache hit ratios, retrieval score distribution, backpressure, LLM retries and circuit breaker |
| *RAGOps — Infrastructure, Scaling & Qdrant* | healthy replicas per tier, requests/s per replica (load-balancing evidence), CPU and memory per replica and per service (process metrics; cAdvisor for host totals, because Docker Desktop's containerd store hides per-container cgroups from it), Qdrant nodes, peers, points, active/dead shard replicas, estimated storage, query latency, per-node request rate |
| *RAGOps — Offline Ingestion Pipeline* | documents by outcome (indexed / duplicate / failed), chunks/s, stage durations (parse / chunk / embed / upsert), OCR vs text pages, queue depth, failures by reason, worker logs |
| *RAGOps — Centralized Logs (Loki)* | log volume and errors by service, a full-text and request-ID search across all services, Alertmanager notifications, slow queries |

**Structured logs.** Every Python service writes one JSON object per line. Each line has
`ts, level, service, instance, request_id, msg, duration_ms`, plus event fields: stage timings,
`retrieved_doc_ids`, `tokens`, `cost_usd`, the LLM error and attempt number, and the ingestion
failure reason. The gateway writes JSON access logs with the same `request_id`, and the ID is
propagated through every hop. To follow one request in Grafana → Explore → Loki:
`{service=~".+"} |= "<request_id>"`.

**Alerts** are defined in `monitoring/prometheus/alerts.yml` and routed by Alertmanager to the
API webhook, which logs them into Loki.

| Alert | Condition |
|---|---|
| `RAGHighLatency` | P95 end-to-end latency > 8 s for 2 min |
| `RAGHighErrorRate` | (errors + rejections) / queries > 5 % for 2 min |
| `ServiceDown` | any scraped replica `up == 0` for 1 min |
| `ServiceUnavailable` | a whole tier has no healthy replica |
| `LLMAPIFailures` | failing LLM calls, or the circuit breaker is open |
| `LLMQuotaExhausted` | provider daily quota hit; generation fails fast until the window resets |
| `HighLLMRateLimiting` | sustained 429 retries from the provider |
| `IngestionFailures` / `IngestionBacklog` | failed documents / queue > 20 for 10 min |
| `QdrantReplicaDegraded` | dead or partial shard replicas |

---

## 6. Evaluation

```bash
docker compose --profile eval build evaluator
docker compose --profile eval run --rm evaluator python run_eval.py --config baseline --workers 4
docker compose --profile eval run --rm evaluator python experiments.py          # all configurations
docker compose --profile eval run --rm evaluator python report.py               # table + charts
```
The evaluator runs inside the Compose network, sends every question through the live API with
caching disabled, and computes the following:

* **Ragas metrics** on answerable questions: faithfulness, answer relevancy, context precision,
  context recall and answer correctness. They are computed by `llm_judge.py`, which uses one
  structured judge call per question (Groq `openai/gpt-oss-120b`) plus local embeddings,
  and follows the Ragas definitions. Judge responses are cached, so re-running is free.
* **Abstention accuracy**, reported separately for unanswerable and irrelevant questions, plus
  the false-abstention rate on answerable ones.
* **Retrieval hit rate** against the annotated source document and page. This needs no LLM.
* **Latency** from the API's own instrumentation (per-stage timings in each response).

Results go to `evaluation/results/<config>/` (`per_question.jsonl`, `summary.json`), and
`evaluation/results/comparison.md` / `.png` compare the configurations.

**On a free-tier LLM** (200K tokens/day per model, see §7) the full study does not fit in one
day, so the run is split into a paced generation phase and a judging phase that can resume:
```bash
# answers only, paced to the generator's tokens/minute; saved to results/<config>/responses.json
docker compose --profile eval run -d evaluator sh run_all_judged.sh
# judge the saved answers as they appear (separate model, separate quota); waits out quota windows
docker compose --profile eval run -d evaluator python judge_pending.py B_baseline I_hybrid_judged A_c256_judged G_k10_judged
# at any time: summaries from the verdicts judged so far, without any API call
docker compose --profile eval run --rm evaluator python run_eval.py --config B_baseline --judge-only --cache-only
docker compose --profile eval run --rm evaluator python subset_compare.py B_baseline I_hybrid_judged A_c256_judged G_k10_judged
```
`evaluation/baseline.json` is the real-LLM baseline that the CI regression gate
(`check_regression.py`) compares new runs against.

---

## 7. Load testing

```bash
# infrastructure scaling with the simulated LLM (set LLM_BASE_URL=http://mock-llm:8000/v1 first)
python loadtest/run_scaling.py --label mock --replicas 1,2,4 --users 1,10,25,50,100 --duration 60
python loadtest/plot_results.py --label mock
# real end-to-end RAG against Groq (reported separately; bounded by provider rate limits)
python loadtest/run_scaling.py --label groq --replicas 1 --users 1,2,5 --duration 60
```
By default Locust runs on the host (`pip install locust`) against the gateway on `:8080`;
`--runner docker` runs it inside the Compose network instead (`--profile loadtest`). The runner
scales the api, retrieval, embedding and generation tiers together with `docker compose up --scale`,
waits for every replica to be healthy, and samples per-service CPU and memory from `docker stats`
during every run. Results: `loadtest/results/<label>/summary.csv`,
`summary.md`, `scaling.png`, `resources.png`.

### LLM provider rate limits (Groq free tier)

Measured from the `x-ratelimit-*` response headers of this account (December 2026). The
generation service also exports them continuously as `rag_llm_ratelimit` (Grafana: *LLM provider
quota*).

| Model | Role | Requests / day | Tokens / minute | Tokens / day | Notes |
|---|---|---|---|---|---|
| `qwen/qwen3.8-27b` | answer generation (default) | 1,000 | 8,000 | 200,000 | no hidden reasoning tokens; ~2.7K tokens per query at k=5 |
| `openai/gpt-oss-20b` | answer generation (first choice, replaced) | 1,000 | 8,000 | 200,000 | `reasoning_effort=low`; reasoning tokens count toward the quota |
| `openai/gpt-oss-120b` | evaluation judge | 1,000 | 8,000 | 200,000 | separate quota from the generator |

The daily cap is the binding one: **~200K tokens ≈ 70 real queries per model per day.** On
2026-12-08 the evaluation exhausted `gpt-oss-20b`'s daily quota part-way through the baseline run
(`429 … tokens per day (TPD): Limit 200000, Used 199286`). The generator was switched to
`qwen/qwen3.8-27b` (one line in `.env`), which also spends fewer tokens per answer because it has no
hidden reasoning. What this means in practice:

* **~3 real queries per minute** per model (8K TPM ÷ ~2.7K tokens per query), whatever the
  number of replicas. Scaling the generation tier cannot raise this; only a paid tier or more
  providers can. Infrastructure scaling is therefore measured with the simulated LLM, and the
  real-LLM latency comes from the paced evaluation run (1 user).
* The system handles the limit instead of failing. A per-minute 429 is retried within the
  request, honouring `Retry-After` (bounded). A daily-quota 429, or a `Retry-After` longer than
  20 s, is not retried: the circuit breaker opens for the provider-stated period, the API
  answers at once with `503 + Retry-After`, and `LLMQuotaExhausted` fires.
  `HighLLMRateLimiting` covers sustained per-minute throttling.
* Evaluation is paced (`--pace`) and the judge has its own RPM/TPM limiter. Answers are saved
  before judging (`responses.json`), so `run_eval.py --judge-only` can re-score without
  spending generation quota again.
* Groq has retired models in the past (`llama-3.1-8b-instant` and `llama-3.3-70b-versatile` no
  longer exist). The model is configuration (`LLM_MODEL`, `JUDGE_MODEL`); list the current ones
  with `GET https://api.groq.com/openai/v1/models`.

## 8. Fault-tolerance tests

```bash
python scripts/fault_tests.py            # writes reports/fault_tests.md + .json
```
Scenarios: stopping an embedding replica, stopping a Qdrant node, an unavailable LLM API, an
exhausted LLM quota (daily-limit 429), an invalid document, a duplicate document, a
300-request burst, questions with no relevant context, and re-indexing while serving traffic.

The `llm` and `quota` scenarios drive the simulated LLM, so point generation at it first, and
switch back afterwards (the `abstain` scenario needs the real LLM to test gate 2):
```bash
LLM_PROVIDER=mock LLM_BASE_URL=http://mock-llm:8000/v1 docker compose up -d --no-build generation
python scripts/fault_tests.py --only embedding,qdrant,llm,quota,overload,ingest_online
docker compose up -d --no-build generation       # back to the provider in .env
python scripts/fault_tests.py --only abstain,invalid,duplicate
```
Results of the last run: `reports/fault_tests.md` (summary) and `reports/fault_tests.json`
(status codes, latencies, log lines). Analysis: [REPORT §7](docs/REPORT.md#7-fault-tolerance).

## 9. Repository layout
```
services/            one folder per microservice (+ common/ragcommon shared library)
gateway/nginx.conf   API gateway and internal load balancer
monitoring/          prometheus (scrape + alerts), alertmanager, loki, alloy, grafana (provisioning + dashboards)
evaluation/          dataset.jsonl, run_eval.py, llm_judge.py, experiments.py, report.py, results/
loadtest/            locustfile.py, run_scaling.py, plot_results.py, results/
scripts/             fault_tests.py, wait_ready.py
tests/               unit tests (chunking, cleaning, metric maths, redaction)
docs/                architecture diagram, technical report
data/raw/            dataset snapshot (5 policy PDFs) + manifest
```

The technical report is in [docs/REPORT.md](docs/REPORT.md).
