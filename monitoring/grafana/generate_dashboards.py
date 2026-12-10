"""Generate the provisioned Grafana dashboards (JSON) from compact Python definitions.

    python monitoring/grafana/generate_dashboards.py

Keeping dashboards as code makes them reviewable and reproducible; the generated JSON
files in monitoring/grafana/dashboards/ are what Grafana loads.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "dashboards"
PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}


class Board:
    def __init__(self, uid: str, title: str, tags: list[str]):
        self.uid, self.title, self.tags = uid, title, tags
        self.panels: list[dict] = []
        self.y = 0
        self.x = 0
        self.row_h = 0
        self.next_id = 1
        self.templating: list[dict] = []

    def _place(self, w: int, h: int) -> dict:
        if self.x + w > 24:
            self.x, self.y = 0, self.y + self.row_h
            self.row_h = 0
        pos = {"x": self.x, "y": self.y, "w": w, "h": h}
        self.x += w
        self.row_h = max(self.row_h, h)
        return pos

    def row(self, title: str) -> None:
        if self.x:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0
        self.panels.append({"type": "row", "title": title, "id": self.next_id, "collapsed": False,
                            "gridPos": {"x": 0, "y": self.y, "w": 24, "h": 1}, "panels": []})
        self.next_id += 1
        self.y += 1

    def _panel(self, kind: str, title: str, targets: list[dict], w: int, h: int, ds=PROM, **extra) -> dict:
        p = {"type": kind, "title": title, "id": self.next_id, "datasource": ds, "gridPos": self._place(w, h),
             "targets": targets, **extra}
        self.next_id += 1
        self.panels.append(p)
        return p

    @staticmethod
    def t(expr: str, legend: str = "", ref: str = "A", instant: bool = False) -> dict:
        return {"expr": expr, "legendFormat": legend, "refId": ref, "datasource": PROM, "instant": instant,
                "range": not instant}

    def ts(self, title: str, exprs: list[tuple[str, str]], unit: str = "short", w: int = 12, h: int = 8,
           stack: bool = False, desc: str = "") -> None:
        targets = [self.t(e, l, chr(65 + i)) for i, (e, l) in enumerate(exprs)]
        self._panel("timeseries", title, targets, w, h, description=desc, fieldConfig={
            "defaults": {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 15 if stack else 5,
                                                  "stacking": {"mode": "normal" if stack else "none"},
                                                  "showPoints": "never"}},
            "overrides": []},
            options={"legend": {"displayMode": "table", "placement": "bottom", "calcs": ["mean", "max", "lastNotNull"]},
                     "tooltip": {"mode": "multi", "sort": "desc"}})

    def stat(self, title: str, expr: str, unit: str = "short", w: int = 4, h: int = 4, decimals: int | None = 2,
             thresholds: list[tuple[str, float | None]] | None = None, desc: str = "") -> None:
        steps = [{"color": c, "value": v} for c, v in (thresholds or [("green", None)])]
        defaults = {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps}}
        if decimals is not None:
            defaults["decimals"] = decimals
        self._panel("stat", title, [self.t(expr, "", "A", instant=True)], w, h, description=desc,
                    fieldConfig={"defaults": defaults, "overrides": []},
                    options={"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background",
                             "graphMode": "area", "textMode": "value"})

    def table(self, title: str, expr: str, w: int = 12, h: int = 8) -> None:
        self._panel("table", title, [{**self.t(expr, "", "A", instant=True), "format": "table"}], w, h,
                    options={"showHeader": True}, transformations=[{"id": "organize", "options": {
                        "excludeByName": {"Time": True, "__name__": True}}}])

    def logs(self, title: str, expr: str, w: int = 24, h: int = 12) -> None:
        self._panel("logs", title, [{"expr": expr, "refId": "A", "datasource": LOKI}], w, h, ds=LOKI,
                    options={"showTime": True, "wrapLogMessage": True, "prettifyLogMessage": False,
                             "enableLogDetails": True, "sortOrder": "Descending", "dedupStrategy": "none"})

    def loki_ts(self, title: str, exprs: list[tuple[str, str]], w: int = 12, h: int = 8) -> None:
        targets = [{"expr": e, "legendFormat": l, "refId": chr(65 + i), "datasource": LOKI} for i, (e, l) in enumerate(exprs)]
        self._panel("timeseries", title, targets, w, h, ds=LOKI, fieldConfig={
            "defaults": {"custom": {"drawStyle": "bars", "fillOpacity": 60, "stacking": {"mode": "normal"}}}, "overrides": []})

    def var_query(self, name: str, query: str, label: str, ds=PROM, multi: bool = True) -> None:
        self.templating.append({"name": name, "label": label, "type": "query", "datasource": ds, "query": query,
                                "refresh": 2, "includeAll": True, "multi": multi, "allValue": ".*",
                                "current": {"text": "All", "value": "$__all"}})

    def var_text(self, name: str, label: str) -> None:
        self.templating.append({"name": name, "label": label, "type": "textbox", "query": "",
                                "current": {"text": "", "value": ""}})

    def write(self) -> None:
        dash = {"uid": self.uid, "title": self.title, "tags": self.tags, "timezone": "browser",
                "schemaVersion": 39, "version": 1, "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
                "templating": {"list": self.templating}, "panels": self.panels, "editable": True,
                "links": [{"title": "RAGOps dashboards", "type": "dashboards", "tags": ["ragops"], "asDropdown": True}]}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{self.uid}.json").write_text(json.dumps(dash, indent=2), encoding="utf-8")
        print("wrote", OUT / f"{self.uid}.json")


Q = "rag_query_duration_seconds_bucket"
RATE = "[1m]"


def overview() -> None:
    b = Board("rag-overview", "RAGOps — Query Pipeline Overview", ["ragops"])
    b.row("Service level")
    b.stat("Throughput (req/s)", f"sum(rate(rag_queries_total{RATE}))", "reqps")
    b.stat("P50 latency", f"histogram_quantile(0.50, sum by (le) (rate({Q}{RATE})))", "s")
    b.stat("P95 latency", f"histogram_quantile(0.95, sum by (le) (rate({Q}{RATE})))", "s",
           thresholds=[("green", None), ("orange", 5), ("red", 8)])
    b.stat("P99 latency", f"histogram_quantile(0.99, sum by (le) (rate({Q}{RATE})))", "s",
           thresholds=[("green", None), ("orange", 8), ("red", 15)])
    b.stat("Error rate", f'sum(rate(rag_queries_total{{outcome=~"error|rejected"}}{RATE})) / clamp_min(sum(rate(rag_queries_total{RATE})), 1e-9)',
           "percentunit", thresholds=[("green", None), ("orange", 0.01), ("red", 0.05)])
    b.stat("Abstention rate", f'sum(rate(rag_queries_total{{outcome="abstained"}}{RATE})) / clamp_min(sum(rate(rag_queries_total{RATE})), 1e-9)',
           "percentunit", thresholds=[("blue", None)])
    b.stat("Queries (range)", "sum(increase(rag_queries_total[$__range]))", "short", decimals=0)
    b.stat("Input tokens (range)", 'sum(increase(rag_llm_tokens_total{type="input"}[$__range]))', "short", decimals=0)
    b.stat("Output tokens (range)", 'sum(increase(rag_llm_tokens_total{type="output"}[$__range]))', "short", decimals=0)
    b.stat("LLM cost (range)", "sum(increase(rag_llm_cost_usd_total[$__range]))", "currencyUSD", decimals=4)
    b.stat("Answer cache hit ratio", f'sum(rate(rag_cache_events_total{{cache="answer",result="hit"}}[5m])) / clamp_min(sum(rate(rag_cache_events_total{{cache="answer"}}[5m])), 1e-9)',
           "percentunit")
    b.stat("Healthy API replicas", 'count(up{job="api"} == 1)', "short", decimals=0,
           thresholds=[("red", None), ("orange", 1), ("green", 2)])

    b.row("Traffic and latency")
    b.ts("Request throughput by outcome", [(f"sum by (outcome) (rate(rag_queries_total{RATE}))", "{{outcome}}")], "reqps", stack=True)
    b.ts("End-to-end latency P50 / P95 / P99", [
        (f"histogram_quantile(0.50, sum by (le) (rate({Q}{RATE})))", "p50"),
        (f"histogram_quantile(0.95, sum by (le) (rate({Q}{RATE})))", "p95"),
        (f"histogram_quantile(0.99, sum by (le) (rate({Q}{RATE})))", "p99")], "s")
    b.ts("Stage latency P95 (embedding / Qdrant / rerank / LLM)", [
        (f'histogram_quantile(0.95, sum by (le, stage) (rate(rag_query_stage_duration_seconds_bucket{RATE})))', "{{stage}}")], "s")
    b.ts("Stage latency (mean)", [
        (f"sum by (stage) (rate(rag_query_stage_duration_seconds_sum{RATE})) / sum by (stage) (rate(rag_query_stage_duration_seconds_count{RATE}))", "{{stage}}")], "s")
    b.ts("Error rate by tier (HTTP 5xx / s)", [
        (f'sum by (service) (rate(rag_http_requests_total{{status=~"5.."}}{RATE}))', "{{service}}")], "reqps")
    b.ts("Backpressure: in-flight and rejected", [
        ("sum(rag_query_in_flight)", "in-flight queries"),
        (f"sum(rate(rag_query_rejected_total{RATE}))", "rejected/s (API)"),
        (f"sum by (reason) (rate(rag_llm_rejected_total{RATE}))", "rejected/s generation: {{reason}}")])

    b.row("LLM")
    b.ts("Token consumption (tokens/s)", [(f"sum by (type) (rate(rag_llm_tokens_total{RATE}))", "{{type}}")], "short", stack=True)
    b.ts("Estimated LLM cost (cumulative USD)", [("sum(rag_llm_cost_usd_total)", "cost")], "currencyUSD")
    b.ts("LLM latency P50 / P95", [
        (f"histogram_quantile(0.50, sum by (le) (rate(rag_llm_duration_seconds_bucket{RATE})))", "p50"),
        (f"histogram_quantile(0.95, sum by (le) (rate(rag_llm_duration_seconds_bucket{RATE})))", "p95")], "s")
    b.ts("LLM calls, retries and circuit breaker", [
        (f"sum by (outcome) (rate(rag_llm_requests_total{RATE}))", "calls {{outcome}}"),
        (f"sum by (reason) (rate(rag_llm_retries_total{RATE}))", "retry {{reason}}"),
        ("max(rag_llm_circuit_open)", "circuit open")])
    b.ts("LLM provider quota (x-ratelimit headers)", [
        ('min by (model, kind) (rag_llm_ratelimit{kind=~"remaining_.*"})', "{{model}} {{kind}}"),
        ('max by (model, kind) (rag_llm_ratelimit{kind=~"limit_.*"})', "{{model}} {{kind}}")])

    b.row("Retrieval quality signals")
    b.ts("Top dense similarity (P10 / P50 / P90)", [
        (f"histogram_quantile(0.10, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))", "p10"),
        (f"histogram_quantile(0.50, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))", "p50"),
        (f"histogram_quantile(0.90, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))", "p90")], "short")
    b.ts("Abstentions by reason", [(f"sum by (reason) (rate(rag_abstentions_total[5m]))", "{{reason}}")], "reqps", stack=True)
    b.ts("Cache hit ratio by cache", [
        (f'sum by (cache) (rate(rag_cache_events_total{{result="hit"}}[5m])) / clamp_min(sum by (cache) (rate(rag_cache_events_total[5m])), 1e-9)', "{{cache}}")],
        "percentunit")
    b.ts("Retrieval errors and empty results", [
        (f"sum by (stage) (rate(rag_retrieval_errors_total{RATE}))", "error {{stage}}"),
        (f"sum(rate(rag_retrieval_empty_total{RATE}))", "empty results")], "reqps")
    b.write()


def infra() -> None:
    b = Board("rag-infra", "RAGOps — Infrastructure, Scaling & Qdrant", ["ragops"])
    b.row("Replicas and load balancing")
    b.ts("Healthy replicas per tier", [('count by (job) (up{job=~"api|retrieval|embedding|generation|ingestion"} == 1)', "{{job}}")], w=8)
    b.ts("Requests/s per API replica", [(f'sum by (instance) (rate(rag_http_requests_total{{service="api",route="/query"}}{RATE}))', "{{instance}}")], "reqps", w=8,
         desc="Even split across replicas demonstrates gateway load balancing.")
    b.ts("Requests/s per embedding replica", [(f'sum by (instance) (rate(rag_http_requests_total{{service="embedding",route=~"/embed|/rerank"}}{RATE}))', "{{instance}}")], "reqps", w=8)
    b.ts("Requests/s per retrieval replica", [(f'sum by (instance) (rate(rag_http_requests_total{{service="retrieval",route="/search"}}{RATE}))', "{{instance}}")], "reqps", w=8)
    b.ts("Requests/s per generation replica", [(f'sum by (instance) (rate(rag_http_requests_total{{service="generation",route="/generate"}}{RATE}))', "{{instance}}")], "reqps", w=8)
    b.ts("In-flight HTTP requests per service", [("sum by (service) (rag_http_in_flight_requests)", "{{service}}")], w=8)

    b.row("CPU and memory")
    b.ts("CPU per Python replica (cores)", [(f'rate(process_cpu_seconds_total{{job=~"api|retrieval|embedding|generation|ingestion"}}{RATE})', "{{job}} {{instance}}")], "short")
    b.ts("Memory (RSS) per Python replica", [('process_resident_memory_bytes{job=~"api|retrieval|embedding|generation|ingestion"}', "{{job}} {{instance}}")], "bytes")
    # Per-service totals come from each process's own metrics: on Docker Desktop with the
    # containerd image store cAdvisor cannot map cgroups to containers, so it only reports
    # host-level ("/") usage, which is kept as the machine-wide reference.
    b.ts("CPU by service (sum of replicas, cores)", [
        (f'sum by (job) (rate(process_cpu_seconds_total{{job=~"api|retrieval|embedding|generation|ingestion|mock-llm"}}{RATE}))', "{{job}}"),
        (f'sum(rate(container_cpu_usage_seconds_total{{id="/"}}{RATE}))', "host total (cAdvisor)")], "short")
    b.ts("Memory by service (sum of replicas)", [
        ('sum by (job) (process_resident_memory_bytes{job=~"api|retrieval|embedding|generation|ingestion|mock-llm"})', "{{job}}"),
        ('sum(memory_resident_bytes{job="qdrant"})', "qdrant"),
        ('container_memory_working_set_bytes{id="/"}', "host total (cAdvisor)")], "bytes")

    b.row("Qdrant (3 nodes, sharded + replicated)")
    b.stat("Qdrant nodes up", 'count(up{job="qdrant"} == 1)', decimals=0, thresholds=[("red", None), ("orange", 2), ("green", 3)])
    b.stat("Cluster peers", "max(rag_qdrant_cluster_peers)", decimals=0)
    b.stat("Points (default collection)", 'max(rag_qdrant_points{collection="policies"})', decimals=0)
    b.stat("Active shard replicas", 'max(rag_qdrant_active_shard_replicas{collection="policies"})', decimals=0)
    b.stat("Dead shard replicas", 'max(rag_qdrant_dead_shard_replicas{collection="policies"})', decimals=0,
           thresholds=[("green", None), ("red", 1)])
    b.stat("Est. vector storage", 'sum(max by (collection) (rag_qdrant_estimated_vector_bytes))', "bytes")
    b.ts("Vectors per collection", [("max by (collection) (rag_qdrant_points)", "points {{collection}}"),
                                    ("max by (collection) (rag_qdrant_indexed_vectors)", "indexed {{collection}}")], w=8)
    b.ts("Qdrant query latency P50 / P95 (from retrieval)", [
        (f"histogram_quantile(0.50, sum by (le, mode) (rate(rag_qdrant_query_duration_seconds_bucket{RATE})))", "p50 {{mode}}"),
        (f"histogram_quantile(0.95, sum by (le, mode) (rate(rag_qdrant_query_duration_seconds_bucket{RATE})))", "p95 {{mode}}")], "s", w=8)
    b.ts("Qdrant REST request rate per node", [(f'sum by (instance) (rate(rest_responses_total{{job="qdrant"}}{RATE}))', "{{instance}}")], "reqps", w=8)
    b.ts("Qdrant node memory (resident)", [('memory_resident_bytes{job="qdrant"}', "{{instance}}")], "bytes")
    # Qdrant does not export process CPU; its hardware counter measures CPU work units per node.
    b.ts("Qdrant node CPU work (hardware counter units/s)", [(f'sum by (instance) (rate(collection_hardware_metric_cpu{RATE}))', "{{instance}}")], "short")

    b.row("Embedding service")
    b.ts("Embedding inference P95 by kind", [
        (f"histogram_quantile(0.95, sum by (le, kind) (rate(rag_embedding_duration_seconds_bucket{RATE})))", "{{kind}}")], "s")
    b.ts("Texts embedded per second", [(f"sum by (kind) (rate(rag_embedding_texts_total{RATE}))", "{{kind}}")], "short")
    b.write()


def ingestion() -> None:
    b = Board("rag-ingestion", "RAGOps — Offline Ingestion Pipeline", ["ragops"])
    b.row("Throughput")
    b.stat("Documents indexed (range)", 'sum(increase(rag_ingest_documents_total{outcome=~"indexed|reindexed"}[$__range]))', decimals=0)
    b.stat("Duplicates skipped (range)", 'sum(increase(rag_ingest_documents_total{outcome="duplicate"}[$__range]))', decimals=0)
    b.stat("Failed documents (range)", 'sum(increase(rag_ingest_documents_total{outcome="failed"}[$__range]))', decimals=0,
           thresholds=[("green", None), ("red", 1)])
    b.stat("Chunks indexed (range)", "sum(increase(rag_ingest_chunks_total[$__range]))", decimals=0)
    b.stat("Queue pending", "max(rag_ingest_queue_pending)", decimals=0)
    b.stat("Workers busy", "sum(rag_ingest_worker_busy)", decimals=0)
    b.ts("Ingestion throughput (chunks/s)", [(f"sum(rate(rag_ingest_chunks_total{RATE}))", "chunks/s")], "short")
    b.ts("Documents by outcome (per minute)", [("sum by (outcome) (increase(rag_ingest_documents_total[1m]))", "{{outcome}}")], stack=True)
    b.ts("Ingestion stage duration P95", [
        ("histogram_quantile(0.95, sum by (le, stage) (rate(rag_ingest_stage_duration_seconds_bucket[5m])))", "{{stage}}")], "s")
    b.ts("Failures by reason", [("sum by (reason) (increase(rag_ingest_failures_total[5m]))", "{{reason}}")], stack=True)
    b.ts("Pages parsed by method (OCR vs text layer)", [("sum by (method) (increase(rag_ingest_pages_total[5m]))", "{{method}}")], stack=True)
    b.ts("Worker CPU (cores)", [(f'rate(process_cpu_seconds_total{{job="ingestion"}}{RATE})', "{{instance}}")])
    b.row("Ingestion logs")
    b.logs("Ingestion worker logs", '{service=~"ingestion-worker|ingestion-seed"} | json | line_format "{{.level}} {{.msg}} {{.doc_name}} {{.reason}} {{.error}}"')
    b.write()


def logs() -> None:
    b = Board("rag-logs", "RAGOps — Centralized Logs (Loki)", ["ragops"])
    b.var_query("service", 'label_values(service)', "Service", ds=LOKI)
    b.var_text("request_id", "Request ID")
    b.var_text("search", "Search text")
    b.loki_ts("Log volume by service", [('sum by (service) (count_over_time({service=~"$service"} [1m]))', "{{service}}")])
    b.loki_ts("Errors and warnings by service", [('sum by (service, level) (count_over_time({service=~"$service", level=~"error|warning"} [1m]))', "{{service}} {{level}}")])
    b.logs("Logs (filter by service, request ID, text)", '{service=~"$service"} |~ "$request_id" |~ "(?i)$search"', h=14)
    b.logs("Errors only", '{service=~"$service", level="error"}', h=10)
    b.logs("Alerts received from Alertmanager", '{service="api"} |= "ALERT"', h=8)
    b.logs("Slow queries (> 5 s)", '{service="api"} | json | duration_ms > 5000', h=8)
    b.write()


if __name__ == "__main__":
    overview()
    infra()
    ingestion()
    logs()
