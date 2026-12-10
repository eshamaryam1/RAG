# Fault-tolerance test results

| Scenario | Expected behaviour | Result |
|---|---|---|
| abstain | abstain instead of answering without support | PASS |
| invalid | failure logged + recorded in DLQ, worker keeps running | PASS |
| duplicate | duplicate detected by SHA-256, nothing re-indexed | PASS |
| embedding | requests routed to the remaining embedding replica | PASS |
| qdrant | retrieval continues from surviving replicas (3 shards x RF 2) | PASS |
| llm | bounded retries then graceful 503; recovery afterwards | PASS |
| overload | requests are served or rejected fast with 503 + Retry-After; nothing crashes | PASS |
| ingest_online | queries keep succeeding while the corpus is re-indexed | PASS |
| quota | daily-quota 429: no futile retries, fast 503 + Retry-After, recovery after the window | PASS |

Full evidence (status codes, latencies, log lines) is in `fault_tests.json`.
