"""Client-side concurrency measurements on the private release server.
Run only with scripts/guarded.sh.
"""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import statistics
import sys
import threading
import time
import uuid

from release import ROOT, check, report

sys.path.insert(0, str(ROOT / "scripts"))
from baseline import CODE, WRITING


def percentile(values, fraction):
    check(bool(values) and 0 < fraction <= 1, "Invalid percentile")
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def summarize(bursts):
    """Include queuing, the whole prompt and the last completion in wall time."""
    samples = [row for burst in bursts for row in burst]
    def rate(burst):
        duration = max(r["end"] for r in burst) - min(r["start"] for r in burst)
        return sum(r["count"] for r in burst) / duration
    each = [r["count"] / (r["end"] - r["start"]) for r in samples]
    ttft = [(r["first"] - r["start"]) * 1000 for r in samples]
    gaps = [x for r in samples for x in r["gaps"]]
    return dict(requests=len(samples), tokens=sum(r["count"] for r in samples),
                total_tps=round(statistics.median(map(rate, bursts)), 1),
                client_tps=round(statistics.median(each), 1), min_client_tps=round(min(each), 1),
                median_first_ms=round(statistics.median(ttft), 1),
                p95_first_ms=round(percentile(ttft, .95), 1), max_first_ms=round(max(ttft), 1),
                p95_gap_ms=round(percentile(gaps, .95), 2), max_gap_ms=round(max(gaps), 2))


def stream(server, text, count, seed, barrier=None, started=None, *, salt=""):
    sampling = dict(temperature=1., top_p=.95, top_k=20, max_new_tokens=count, ignore_eos=True)
    if seed is not None:
        sampling["seed"] = seed
    request = json.dumps(dict(text=text, stream=True, cache_salt=salt, sampling_params=sampling))
    client = http.client.HTTPConnection("127.0.0.1", server.port, timeout=300)
    times, counts = [], []
    seen = 0
    try:
        if barrier:
            barrier.wait(timeout=20)
        start = time.monotonic()
        client.request("POST", "/generate", request, {"x-api-key": server.key, "Content-Type": "application/json"})
        response = client.getresponse()
        check(response.status == 200, "Stream did not start")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            now = time.monotonic()
            meta = json.loads(data)["meta_info"]
            n = meta["completion_tokens"]
            check(meta["cached_tokens"] == 0 and seen <= n <= count, "Unexpected reuse or token count")
            if n > seen:
                times.append(now)
                counts.append(n)
                seen = n
                if started and seen >= 16:
                    started.set()
        end = time.monotonic()
        check(seen == count and len(times) > 1 and meta.get("kv_storage") == "bf16", "Incomplete stream")
        return dict(start=start, end=end, count=count, first=times[0], events=list(zip(times, counts)),
                    gaps=[1000 * (b - a) for a, b in zip(times, times[1:])])
    finally:
        client.close()


def overlap(burst):
    """Count cumulative SSE token deltas in the common decode interval."""
    first = max(r["events"][0][0] for r in burst)
    last = min(r["events"][-1][0] for r in burst)
    check(last > first, "No common decode interval")

    def count_at(row, when):
        return max(n for t, n in row["events"] if t <= when)

    tokens = sum(count_at(r, last) - count_at(r, first) for r in burst)
    wall = max(r["events"][-1][0] for r in burst) - min(r["start"] for r in burst)
    return tokens, last - first, wall


def eight_stream(server):
    """Historical dual-3090 concurrent workload. Keep all eight streams active."""
    for text in WRITING + CODE:
        meta = server.call("/generate", dict(text=text, cache_salt=uuid.uuid4().hex,
                           sampling_params=dict(temperature=1., top_p=.95, top_k=20,
                                                max_new_tokens=96, ignore_eos=True)))["meta_info"]
        check(meta["completion_tokens"] == 96 and not meta["cached_tokens"], "Warmup failed")
    for kind, prompts in (("writing", WRITING), ("mixed", CODE[:4] + WRITING[4:]), ("code", CODE)):
        runs = []
        for trial in range(3):
            gate = threading.Barrier(8)
            with ThreadPoolExecutor(max_workers=8) as pool:
                jobs = [pool.submit(stream, server, text, 384, None, gate,
                                    salt=uuid.uuid4().hex) for text in prompts]
                runs.append(overlap([job.result() for job in jobs]))
            n, elapsed, wall = runs[-1]
            report(stage="pass", kind=kind, trial=trial + 1, overlap=round(n / elapsed, 2),
                   wall=round(8 * 384 / wall, 2))
        n, elapsed, wall = map(sum, zip(*runs))
        report(stage="pooled", kind=kind, overlap=round(n / elapsed, 2),
               wall=round(3 * 8 * 384 / wall, 2), per_stream=round(n / elapsed / 8, 2))
    check(server.call("/server_info")["max_batch"] == 8, "Eight-way batch missing")


def _sweep(server, pool, widths, trials):
    prompts = [p for pair in zip(WRITING, CODE) for p in pair]
    results = {n: [] for n in widths}
    for trial in range(trials):
        for n in widths if trial % 2 == 0 else reversed(widths):
            barrier = threading.Barrier(n)
            futures = [pool.submit(stream, server, prompts[(i + trial * 3) % len(prompts)],
                                   256, 42 + i + 10 * trial, barrier) for i in range(n)]
            results[n].append([f.result(timeout=320) for f in futures])
            check(server.call("/server_info")["active_requests"] == 0, "Stuck after burst")
    check(server.call("/server_info")["max_batch"] == 8, "Eight-way batch missing")
    return results


def scaling(server):
    stream(server, WRITING[0], 96, 42)
    stream(server, CODE[0], 96, 43)
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = _sweep(server, pool, [1, 2, 4, 8, 10], 4)
    for n, bursts in results.items():
        report(stage="scaling", clients=n, **summarize(bursts))


def decode_widths(server):
    """Compare new graph widths with isolated output, then time normal sampling."""
    prompts = WRITING + CODE

    def control(i, barrier=None):
        params = dict(temperature=1., top_p=.95, top_k=20, max_new_tokens=96, seed=42 + i,
                      ignore_eos=True, speculative_rejection=False)
        body = dict(text=prompts[3 * i % len(prompts)], cache_salt=uuid.uuid4().hex,
                    sampling_params=params)
        if barrier:
            barrier.wait(timeout=30)
        reply = server.call("/generate", body)
        check(not reply["meta_info"]["cached_tokens"] and len(reply["output_ids"]) == 96,
              "Unexpected control reuse or length")
        return reply["output_ids"]

    expected = [control(i) for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n in (6, 7, 8):
            barrier = threading.Barrier(n)
            jobs = [pool.submit(control, i, barrier) for i in range(n)]
            check([job.result() for job in jobs] == expected[:n], "Concurrent output changed")
        report(stage="controls", matched=21, tokens=21 * 96)
        results = _sweep(server, pool, [1, 6, 7, 8], 3)
    for n, bursts in results.items():
        tokens, elapsed, _ = map(sum, zip(*(overlap(burst) for burst in bursts)))
        report(stage="decode_widths", clients=n, common_tps=round(tokens / elapsed, 2),
               **summarize(bursts))


def interference(server):
    # A real stream can stall while another request processes large prefill graphs.
    ids = [1000 + (i * 7919 + 1) % 30001 for i in range(16384)]
    def prefill():
        reply = server.call("/generate", dict(input_ids=ids, cache_salt="",
                            sampling_params=dict(max_new_tokens=8, ignore_eos=True, temperature=0)), timeout=360)
        meta = reply["meta_info"]
        check(meta["cached_tokens"] == 0 and meta["prompt_tokens"] == len(ids)
              and meta["completion_tokens"] == 8, "Prefill incomplete")
        return meta["time_to_first_token"]
    first = prefill()
    warm = [prefill() for _ in range(3)]
    report(stage="interference_control", first_s=round(first, 3),
           warm_tps=round(len(ids) / statistics.median(warm)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        for trial in range(3):
            single = stream(server, WRITING[0], 384, 100 + trial)
            event = threading.Event()
            future = pool.submit(stream, server, WRITING[0], 384, 100 + trial, None, event)
            check(event.wait(60), "No progress on stream")
            begin = time.monotonic()
            delay = prefill()
            mixed = future.result(timeout=300)
            check(mixed["end"] > begin, "Requests did not overlap")
            report(stage="interference", trial=trial + 1, concurrent_prefill_s=round(delay, 3),
                   alone_max_gap_ms=round(max(single["gaps"]), 1),
                   mixed_max_gap_ms=round(max(mixed["gaps"]), 1),
                   alone_s=round(single["end"] - single["start"], 3),
                   mixed_s=round(mixed["end"] - mixed["start"], 3))


def chat_timing(server):
    """Time visible answers separately from reasoning. Never log either channel."""
    fixtures = [
        ("Return just the capital of France.", "paris"),
        ("What is 25 times 12? Return just the integer.", "300"),
        ("Return only the last word in the sequence amber, orange, violet.", "violet"),
        ("In Python, what does len([10, 20, 30, 40]) return? Only the integer.", "4"),
    ]
    for effort in ("off", "low", "high", "xhigh"):
        visible, initial, costs = [], [], []
        exact = truncated = thought = tags = 0
        for prompt, label in fixtures:
            request = dict(model=server.model, messages=[dict(role="user", content=prompt)],
                           stream=True, stream_options=dict(include_usage=True), temperature=0,
                           reasoning_effort=effort, max_tokens=2048)
            client = http.client.HTTPConnection("127.0.0.1", server.port, timeout=180)
            try:
                t0 = time.monotonic()
                client.request("POST", "/v1/chat/completions", json.dumps(request),
                               {"x-api-key": server.key, "Content-Type": "application/json"})
                response = client.getresponse()
                check(response.status == 200, "Chat failed")
                text, reason, usage, stop, done = "", False, None, None, False
                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event["choices"]:
                        delta = choice["delta"]
                        if delta.get("reasoning_content"):
                            reason = True
                        if delta.get("content"):
                            if not text and delta["content"].strip():
                                visible.append(1000 * (time.monotonic() - t0))
                            text = (text + delta["content"]).lstrip()
                        stop = choice.get("finish_reason") or stop
                check(done and usage and stop in ("stop", "length"), "Invalid finish or usage")
                initial.append(1000 * usage["time_to_first_token"])
                costs.append(usage["completion_tokens"])
                truncated += stop == "length"
                exact += text.strip().lower().rstrip(".") == label
                tags += "<think>" in text or "</think>" in text
                thought += reason
            finally:
                client.close()
        report(stage="chat_timing", effort=effort, cases=len(fixtures), exact=exact, tags=tags,
               visible=len(visible), truncated=truncated, with_reasoning=thought,
               median_first_token_ms=round(statistics.median(initial), 1),
               median_first_answer_ms=round(statistics.median(visible), 1) if visible else None,
               median_tokens=statistics.median(costs))
        check(not tags and (effort != "off" or not thought), "Unexpected channel output")


def prefix_timing(server):
    """Compare exact branch, changed suffix and different salt with fresh controls."""
    base = [1000 + (i * 7919 + 1) % 30001 for i in range(16384)]
    def run(ids, salt):
        result = server.call("/generate", dict(input_ids=ids, cache_salt=salt,
                             sampling_params=dict(seed=419, temperature=1., ignore_eos=True,
                                                  max_new_tokens=32, speculative_rejection=False)), timeout=360)
        meta = result["meta_info"]
        check(meta["completion_tokens"] == 32 and meta["prompt_tokens"] == len(ids), "Incomplete")
        return result["output_ids"], meta["cached_tokens"], meta["time_to_first_token"]
    for case, length in (("same", 16384), ("append", 16385), ("edit", 16384)):
        ids = list(base)
        if length > len(ids):
            ids.append(1010)
        if case == "edit":
            ids[12000] = 1011
        first, hits, _ = run(ids, case + "-other")
        check(not hits, "Unexpected cross-scope cache hit")
        _, hits, _ = run(base, case)
        check(not hits, "Unexpected initial hit")
        warm, hits, seconds = run(ids, case)
        check(warm == first and hits == (8192 if case == "edit" else 16384), "Incorrect snapshot reuse")
        control, misses, fresh = run(ids, case + "-fresh")
        check(control == warm and misses == 0, "Stale cache or unexpected hit")
        report(stage="prefix_timing", case=case, length=length, hits=hits,
               cached_ms=round(1000 * seconds, 2), fresh_ms=round(1000 * fresh, 2))


def prefix_replay(server):
    """Exercise actual MTP sampling, re-branching, namespaces and small tails."""
    info = server.call("/server_info")
    check(info["tensor_prefill_rows"] == 8192, "Short Tensor Core plan required")
    automatic = info["prefix_cache"]
    base = [1000 + (i * 7919 + 1) % 30001 for i in range(17000)]
    total = 0

    def run(ids, salt, seed=42):
        params = dict(temperature=1., seed=seed, top_p=.95, top_k=20,
                      max_new_tokens=32, ignore_eos=True)
        body = dict(input_ids=ids, sampling_params=params)
        if salt is not None:
            body["cache_salt"] = salt
        data = server.call("/generate", body, timeout=360)
        meta = data["meta_info"]
        check(meta["completion_tokens"] == 32 and meta["prompt_tokens"] == len(ids),
              "Incomplete replay")
        return data["output_ids"], meta["cached_tokens"], 1000 * meta["time_to_first_token"]

    run(base[:16385], "prime")
    for n in (16384, 16385, 16383, 16400, 16512, 8192, 2080, 1024, 128, 96, 64, 63, 32, 8):
        ids = base[:n]
        control, hits, fresh = run(ids, "")
        check(hits == 0, "Explicit bypass failed")
        salt = None if automatic else f"repeat-{n}"
        check(run(ids, salt)[0] == control, "Initial replay changed output")
        results = [run(ids, salt) for _ in range(5)]
        expected = n if n >= 64 and n % 32 == 0 else n - 1
        check(all(row[0] == control and row[1] == expected for row in results),
              f"Replay mismatch at {n}")
        total += 32 * 6
        report(stage="prefix_replay", length=n, hits=expected, fresh_ms=round(fresh, 2),
               median_ms=round(statistics.median(row[2] for row in results), 2))

    # Each append starts on an exact terminal graph. Compare against a
    # fresh run using normal rejection and the same seed on every draw.
    for n in (64, 96, 1024, 8192, 16384):
        salt = f"branch-{n}"
        run(base[:n], salt)
        for i, end in enumerate((n, n + 1, n + 16, n + 64)):
            ids = base[:end]
            ref = run(ids, "", 100 + i)
            got, hits, ms = run(ids, salt, 100 + i)
            expected = 0 if n < 128 <= end else n
            check(ref[0] == got and hits == expected, f"Branch mismatch at {n} + {end-n}, hits={hits}")
            total += 32
            report(stage="branch", prefix=n, added=end - n, hits=hits, ms=round(ms, 2))
        changed = base[:n] + [1011]
        check(run(changed, salt)[0] == run(changed, "")[0], "Stale successor")
        total += 32
    # A narrow tail used to displace every compatible graph boundary.
    # Compare the restored continuation to a fresh run with the same seed.
    run(base[:16383], "growing")
    got, hits, ms = run(base[:16385], "growing")
    check(hits == 8192 and got == run(base[:16385], "")[0], "Growing prompt replay mismatch")
    total += 32
    report(stage="branch", prefix=16383, added=2, hits=hits, ms=round(ms, 2))
    report(stage="prefix_replay_summary", automatic=automatic, checked_tokens=total)


def prefix_cost(server):
    """Alternate bypass and cold-prefix requests within one warmed server."""
    check(server.call("/server_info")["prefix_cache"], "Requires [server] prefix_cache = true")
    ids = [1000 + (i * 7919 + 123) % 30001 for i in range(16384)]

    def run(salt=None):
        body = dict(input_ids=ids, sampling_params=dict(temperature=0, max_new_tokens=1))
        if salt is not None:
            body["cache_salt"] = salt
        start = time.monotonic()
        data = server.call("/generate", body, timeout=360)
        elapsed = 1000 * (time.monotonic() - start)
        meta = data["meta_info"]
        check(meta["completion_tokens"] == 1 and meta["prompt_tokens"] == len(ids), "Short response")
        return meta["cached_tokens"], meta["time_to_first_token"], elapsed, data["output_ids"]

    expected = run("")[3]
    rates = {"bypass": [], "save": []}
    for trial in range(6):
        for mode in (rates if trial % 2 == 0 else reversed(rates)):
            salt = "" if mode == "bypass" else f"pair-{trial}"
            hits, seconds, _, output = run(salt)
            check(not hits and output == expected, "Unexpected hit or fresh output drift")
            rates[mode].append(round(len(ids) / seconds))
    run()
    repeats = [run() for _ in range(7)]
    check(all(r[0] == len(ids) and r[3] == expected for r in repeats), "Shared replay failed")
    report(stage="prefix_cost", **rates, median_bypass=statistics.median(rates["bypass"]),
           median_save=statistics.median(rates["save"]),
           median_cached_ms=round(1000 * statistics.median(r[1] for r in repeats), 2),
           median_client_ms=round(statistics.median(r[2] for r in repeats), 2))
