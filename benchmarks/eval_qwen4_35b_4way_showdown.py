"""Shared deterministic 50/50 Structured JSON/Code/MCP + Open-Ended Chat prompt generator
used by `eval_qwen4_b1_showdown.py` and `eval_multimodel_batch_sweep.py`.
"""

from __future__ import annotations

_SERVICES = [
    "payments-api", "auth-gateway", "order-router", "search-indexer",
    "billing-worker", "telemetry-ingest", "feature-store", "model-proxy",
    "cache-reconciler", "webhook-dispatcher", "inventory-sync", "audit-logger",
    "rate-limiter", "session-broker", "metric-aggregator", "queue-consumer",
]
_REGIONS = ["us-east-1", "us-west-2", "eu-central-1", "eu-west-1", "ap-northeast-1", "ap-southeast-1"]
_TOPICS = [
    "distributed consensus under network partitions",
    "memory bandwidth bottlenecks in autoregressive LLM decoding",
    "zero-downtime database schema migrations at scale",
    "tradeoffs between B-trees and LSM-trees for write-heavy workloads",
    "how speculative decoding preserves exact target distributions",
    "designing idempotent webhook retry pipelines",
    "why NUMA-aware memory allocation matters on multi-socket servers",
    "practical strategies for debugging intermittent race conditions",
    "comparing HTTP/2 multiplexing with QUIC over lossy mobile links",
    "how garbage collection pauses affect p99 tail latency",
    "building deterministic replay tests for streaming systems",
    "lessons from migrating monoliths to event-driven microservices",
    "why floating-point non-associativity causes minor logit ties on GPUs",
    "capacity planning for bursty multi-tenant inference clusters",
    "designing minimal CLI tools that compose cleanly in shell pipelines",
    "how adaptive batching balances throughput against time-to-first-token",
]


def build_mixed_prompts(n: int, seed_offset: int = 0) -> list[str]:
    """Return `n` deterministic prompts: even indices = Structured JSON/Code/MCP, odd = Open Chat."""
    prompts: list[str] = []
    for i in range(n):
        k = seed_offset + i
        svc = _SERVICES[k % len(_SERVICES)]
        reg = _REGIONS[(k // len(_SERVICES)) % len(_REGIONS)]
        port = 8000 + (k % 900)
        if i % 2 == 0:
            # Structured JSON / Code / MCP tool-call prompt
            variant = (k // 2) % 3
            if variant == 0:
                prompts.append(
                    f"Return a compact JSON deployment manifest for service '{svc}' in region '{reg}' "
                    f"on port {port} with fields: service, region, replicas, port, healthcheck_path, "
                    f"env (LOG_LEVEL, TIMEOUT_MS), and alerts (p99_ms_threshold, error_rate_pct). "
                    f"Output valid JSON only (request #{k})."
                )
            elif variant == 1:
                prompts.append(
                    f"Write a concise Python dataclass `ServiceConfig_{k}` and a `validate()` method "
                    f"for '{svc}' (region='{reg}', port={port}, max_retries={(k % 5) + 1}) that raises "
                    f"ValueError on invalid port or negative timeout. Return Python code only."
                )
            else:
                prompts.append(
                    f"Emit an MCP JSON-RPC tool call invoking `deploy_canary` for service '{svc}' "
                    f"in '{reg}' with traffic_pct={(k % 4 + 1) * 10}, rollback_on_5xx=true, "
                    f"and trace_id='trc-{k:06d}'. Output JSON only."
                )
        else:
            # Open-ended conversational technical explanation
            topic = _TOPICS[(k // 2) % len(_TOPICS)]
            prompts.append(
                f"Explain {topic} in clear, practical prose for a senior backend engineer "
                f"working on '{svc}' in '{reg}' (case #{k}). Give one concrete example and one common pitfall."
            )
    return prompts
