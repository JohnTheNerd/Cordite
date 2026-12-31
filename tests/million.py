"""Use only on an authorized idle loopback server. This reserves almost the full KV pool."""
import argparse
import hashlib
import http.client
import json
import os
import re
import secrets
import subprocess
import time

from release import ROOT, check
from workloads import retrieval_fixture


def summarize(lines, start, length, count):
    """Use first and last token-bearing SSE events, including grouped emissions."""
    first = last = None
    seen = 0
    prefix = ""
    updates = 0
    for received, line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        check("meta_info" in event, "Server returned a stream error")
        meta = event["meta_info"]
        n = meta["completion_tokens"]
        check(seen <= n <= count, "Non-monotone completion count")
        if n == seen:
            continue
        check(meta["prompt_tokens"] == length and meta["cached_tokens"] == 0,
              "Wrong prompt length or prefix reuse")
        if first is None:
            first, initial = received, n
        last, seen = received, n
        updates += 1
        if len(prefix) < 128:
            prefix += event.get("text", "")
    check(seen == count and updates >= 2, "Incomplete or buffered stream")
    check(last > first > start, "Invalid timing interval")
    answer = re.search(r"[a-z]+", prefix.lower())
    return dict(input_tokens=length, output_tokens=count, first_count=initial, events=updates,
                matched=bool(answer and answer.group() == "orange"), ttft_s=first-start,
                prefill_tps=length/(first-start), decode_tps=(seen-initial)/(last-first),
                wall_s=last-start)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", required=True, type=int)
    cli.add_argument("--config", default="local.toml")
    cli.add_argument("--binary", default=str(ROOT / "build/sm86/cordite"))
    args = cli.parse_args()

    # Tokenize both engines' inputs with the same executable and vocabulary.
    def encode(text):
        raw = subprocess.check_output([args.binary, "encode", "--config", args.config],
                                      input=text.encode())
        return list(map(int, raw.split()))

    ids, offset = retrieval_fixture(encode, 1_000_000, 50)
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    print(json.dumps(dict(input_digest=digest, needle_offset=offset)), flush=True)
    count = 128
    params = dict(max_new_tokens=count, ignore_eos=True, temperature=0)
    body = json.dumps(dict(input_ids=ids, stream=True, cache_salt=secrets.token_hex(12),
                           sampling_params=params), separators=(",", ":"))
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("SGLANG_BENCH_KEY"):
        headers["Authorization"] = "Bearer " + key
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3600)
    try:
        start = time.monotonic()
        client.request("POST", "/generate", body, headers)
        response = client.getresponse()
        check(response.status == 200, f"Unexpected HTTP status {response.status}")
        result = summarize(((time.monotonic(), line) for line in response), start, len(ids), count)
        print(json.dumps(result), flush=True)
        check(result["matched"], "Incorrect retrieval")
    finally:
        client.close()


if __name__ == "__main__":
    main()
