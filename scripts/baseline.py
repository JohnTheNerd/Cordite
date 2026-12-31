"""Sustained streaming benchmark for an idle loopback /generate endpoint.

Prompt fixtures adapted from SGLang benchmark/dual_3090.py under Apache-2.0.
The benchmark stores no response text or token IDs.
"""
import argparse
import http.client
import json
import os
import statistics
import time
import uuid

CODE = (
    (
        "# Python. Implement an async worker pool with bounded queues, retries, "
        "and graceful shutdown. Include tests.\nimport asyncio\nfrom typing import"
    ),
    (
        "// TypeScript. Implement a typed event bus with on, off, emit, once and "
        "error handling. Include unit tests.\nexport class EventBus<"
    ),
    (
        "// Go. Implement a thread safe TTL cache with periodic cleanup, Close "
        "and table tests.\npackage cache\n\nimport (\n"
    ),
    (
        "// Rust. Implement a generic min heap with push, pop and FromIterator, "
        "plus tests.\n#[derive(Debug)]\npub struct MinHeap<T> {\n"
    ),
    (
        "// C++17. Implement an interval tree for overlap queries with insert "
        "and remove and tests.\n#include <algorithm>\n#include <vector>\n"
    ),
    (
        "# Python. Write pytest tests for pathlib file operations including temp "
        "directories, symlinks and failure cases.\nfrom pathlib import "
        "Path\nimport pytest\n\ndef test_"
    ),
    (
        "// Java. Implement a simple CSV parser with quoting, multiline strings, "
        "and error handling.\nimport java.io.*;\nimport java.util.*;\n\npublic class "
        "CsvParser {"
    ),
    (
        "-- PostgreSQL. Create normalized tables for a bookstore with orders, "
        "payments, inventory and indexes, then sample data.\nCREATE TABLE authors "
        "(\n"
    ),
)


WRITING = tuple(
    f"Write an original short story about {topic} with vivid imagery, "
    "distinctive dialogue and at least 900 words."
    for topic in (
        "a lighthouse and a letter",
        "a haunted clock",
        "a lost explorer",
        "a singing lake",
        "a flying train",
        "a man and his cat",
        "an impossible storm",
        "a dancing tree",
    )
)


def measure(events, total, skip):
    if not events or events[-1][0] != total:
        raise ValueError("Incomplete stream")
    # If speculative tokens arrived together, exclude the entire boundary chunk.
    n, start = next(pair for pair in events if pair[0] >= skip)
    if n >= total or events[-1][1] <= start:
        raise ValueError("No sustained decode interval")
    return total - n, events[-1][1] - start


def request(port, prompt, total, skip):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("SGLANG_BENCH_KEY"):
        headers["Authorization"] = "Bearer " + key
    payload = {
        "text": prompt, "cache_salt": str(uuid.uuid4()), "stream": True,
        "sampling_params": {"temperature": 1., "top_p": .95, "top_k": 20,
                            "ignore_eos": True, "max_new_tokens": total},
    }
    events = []
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        start = time.monotonic()
        conn.request("POST", "/generate", json.dumps(payload), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            now = time.monotonic()
            meta = json.loads(data)["meta_info"]
            if meta["cached_tokens"] or meta.get("num_retractions"):
                raise ValueError("Prefix reuse or request retraction")
            n = meta["completion_tokens"]
            if n and (not events or n > events[-1][0]):
                events.append((n, now))
    finally:
        conn.close()
    n, duration = measure(events, total, skip)
    gaps = [b[1]-a[1] for a, b in zip(events, events[1:])]
    return n, duration, events[0][1]-start, gaps


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=5000)
    cli.add_argument("--historical", action="store_true")
    args = cli.parse_args()
    total, skip = (384, 1) if args.historical else (2048, 128)
    request(args.port, WRITING[0], 96, 1)
    scores = {"writing": [], "code": []}
    for suite in range(3):
        for kind, prompts in (("writing", WRITING), ("code", CODE)):
            runs = [request(args.port, p, total, skip) for p in prompts]
            tps = sum(r[0] for r in runs) / sum(r[1] for r in runs)
            scores[kind].append(tps)
            gaps = [1000*g for r in runs for g in r[3]]
            pct = statistics.quantiles(gaps, n=100)
            print(json.dumps(dict(suite=suite+1, kind=kind, tps=tps,
                                  median_ttft_s=statistics.median(r[2] for r in runs),
                                  p50_gap_ms=pct[49], p95_gap_ms=pct[94])), flush=True)
    print(json.dumps({kind: statistics.median(v) for kind, v in scores.items()}))


if __name__ == "__main__":
    main()
