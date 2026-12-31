"""Matched warm HTTP trials for the engram memory comparison."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

from release import check, report
from workloads import context_cases, query


def text_cases(server, cases):
    """Use the first 72 selected 512-token blocks per domain, in selection order."""
    for group in range(3):
        for domain in ("wiki", "c4", "python"):
            rows = [x + y for k, _, x, y, _ in cases if k == domain]
            tokens = [i for row in rows[group * 24:(group + 1) * 24] for i in row]
            check(len(tokens) == 12288, "Expected 24 complete blocks")
            raw = subprocess.check_output([server.args.binary, "decode", "--config", server.args.config],
                                          input=" ".join(map(str, tokens)).encode())
            task = "\n\nWrite a detailed structured summary of the material above. Include at least ten specific details."
            yield group, domain, dict(model=server.model, reasoning_effort="xhigh", seed=42, max_tokens=192,
                                      cache_salt="", messages=query(raw.decode(errors="replace") + task))


def read_bytes(server):
    fields = dict(line.split() for line in (server.process_path / "io").read_text().splitlines())
    return int(fields["read_bytes:"])


def measure(server, kind, task, body, repetition, length=None):
    before = server.metrics()
    reads = read_bytes(server)
    start = time.monotonic()
    result = server.call("/v1/chat/completions", body, timeout=360)
    elapsed = time.monotonic() - start
    reads = read_bytes(server) - reads
    after = server.metrics()
    usage = result["usage"]
    check(length is None or length == usage["prompt_tokens"], "Unexpected input length")
    check(usage["completion_tokens"] > 1 and usage["prompt_tokens_details"]["cached_tokens"] == 0,
          "Empty completion or unexpected prefix hit")
    msg = result["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if task == "tools":
        check(len(calls) == 1 and calls[0]["function"]["name"] == "lookup_bin"
              and json.loads(calls[0]["function"]["arguments"]) == {"number": 42}, "Invalid client call")
        calls[0].pop("id", None)
    counts = {k: after[f"cordite_{k}_total"] - before[f"cordite_{k}_total"] for k in
              ("requests", "errors", "mtp_rounds", "mtp_proposed_tokens", "mtp_accepted_tokens",
               "engram_host_hits", "engram_host_misses", "engram_hot_hits", "engram_upload_rows")}
    check(counts["requests"] == 1 and counts["errors"] == 0 and counts["mtp_rounds"] > 0,
          "Unexpected traffic or inactive MTP")
    report(stage="sample", kind=kind, task=task, repetition=repetition, prompt=usage["prompt_tokens"],
           generated=usage["completion_tokens"], prefill=usage["prefill_tokens_per_second"],
           decode=usage["decode_tokens_per_second"], ttft=usage["time_to_first_token"],
           seconds=round(elapsed, 6), read_bytes=reads,
           digest=hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest(), **counts)


def run(server, dataset):
    cases = json.loads(Path(dataset).read_bytes())
    texts = list(text_cases(server, cases))
    for kind in ("fresh", "repeat"):
        for group, domain, body in texts:
            measure(server, kind, domain, body, group)
    for repetition in range(3):
        for length, task, body in context_cases(server.model):
            measure(server, "context", task, body, repetition, length)


def prefill_reads(server, dataset):
    """Short BF16 I/O comparison with an additional salted prefix check."""
    import secrets

    texts = list(text_cases(server, json.loads(Path(dataset).read_bytes())))
    for kind in ("fresh", "repeat"):
        for group, domain, body in texts:
            measure(server, kind, domain, body, group)
        metrics = server.metrics()
        report(stage=kind, reads=metrics["cordite_engram_prefill_reads_total"],
               uring=metrics["cordite_engram_uring_reads_total"],
               staged_tokens=metrics.get("cordite_engram_staged_tokens_total", 0),
               reused_rows=metrics.get("cordite_engram_reused_rows_total", 0),
               early_rows=metrics.get("cordite_engram_early_rows_total", 0))
    for length, task, body in context_cases(server.model, 16384):
        measure(server, "context", task, body, 0, length)

    salt = secrets.token_hex(12)
    for index, size in enumerate((8192, 8192, 16384)):
        _, _, body = next(case for case in context_cases(server.model, 16384) if case[:2] == (size, "writing"))
        body["cache_salt"] = salt
        result = server.call("/v1/chat/completions", body, timeout=360)
        usage = result["usage"]
        reused = usage["prompt_tokens_details"]["cached_tokens"]
        check(usage["prompt_tokens"] == size and (index == 2 or reused == (0, 8192)[index]),
              "Unexpected prefix result")
        report(stage="cached", size=size, reused=reused,
               digest=hashlib.sha256(json.dumps(result["choices"][0]["message"], sort_keys=True).encode()).hexdigest())
