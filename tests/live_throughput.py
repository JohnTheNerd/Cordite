"""Run the eight-stream benchmark on a quiet, already warm loopback server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Barrier
import time

from concurrency import CODE, WRITING, overlap, stream
from live_accuracy import Live
from live_speed import PROFILE
from release import check, report


def counters(live):
    raw = live.get("/metrics")
    return {k: raw[f"cordite_{k}_total"] for k in (
        "requests", "finished_requests", "rejected", "cancelled", "errors",
        "prefill_tokens", "decode_tokens", "prefix_cache_bypasses", "mtp_rounds")}


def run(live, widths=False):
    deadline = time.monotonic() + 105
    profile = live.info()
    check(profile["max_running_requests"] == 8 and live.idle(), "Need eight idle slots")
    report(stage="profile", **{k: profile[k] for k in PROFILE})
    before = counters(live)

    def burst(prompts, count, seed=None):
        nonlocal before
        time.sleep(live.quiet)
        check(live.idle() and counters(live) == before, "Other traffic before burst")
        check(time.monotonic() < deadline, "Time limit reached")
        n = len(prompts)
        gate = Barrier(n)
        with ThreadPoolExecutor(max_workers=n) as pool:
            jobs = [pool.submit(stream, live, text, count, None if seed is None else seed + i, gate)
                    for i, text in enumerate(prompts)]
            rows = [job.result() for job in jobs]
        after = counters(live)
        delta = {k: after[k] - before[k] for k in after}
        check(live.idle() and delta["requests"] == delta["finished_requests"] ==
              delta["prefix_cache_bypasses"] == n and delta["decode_tokens"] == n * (count - 1)
              and not any(delta[k] for k in ("errors", "rejected", "cancelled")),
              "Other traffic or unexpected counters during burst")
        before = after
        return rows, delta

    if widths:
        for trial in range(1, 4):
            for n in (range(1, 9) if trial % 2 else range(8, 0, -1)):
                rows, delta = burst([CODE[0]] * n, 256, 42)
                tokens, seconds, wall = overlap(rows)
                report(stage="width", trial=trial, common_tokens=tokens, common_seconds=seconds,
                       wall=wall, output=sum(r["count"] for r in rows), **delta)
    else:
        for text in WRITING + CODE:
            _, delta = burst([text], 96)
            report(stage="warmup", **delta)
        for task, prompts in (("writing", WRITING), ("mixed", CODE[:4] + WRITING[4:]), ("code", CODE)):
            for trial in range(1, 4):
                rows, delta = burst(prompts, 384)
                tokens, seconds, wall = overlap(rows)
                report(stage="sample", task=task, trial=trial, common_tokens=tokens,
                       common_seconds=seconds, wall=wall, output=sum(r["count"] for r in rows),
                       **delta)
    final = live.info()
    check(all(profile[k] == final[k] for k in PROFILE), "Server settings changed")
    report(stage="complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--widths", action="store_true", help="Sweep one to eight clients on the same code prompt")
    args = parser.parse_args()
    live = Live(args.port, 0.5)
    live.key = os.environ.get("CORDITE_API_KEY", "")
    run(live, args.widths)
