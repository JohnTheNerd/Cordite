"""Measure a warm loopback server with synthetic prompts. Emit only numeric results and response digests."""
import argparse
import hashlib
import json
import time

from live_accuracy import CHAT, Live
from release import check, report
from workloads import context_cases

PROFILE = ("context_length", "max_running_requests", "supports_vision", "prefix_cache",
           "engram_format", "engram_host_capacity_rows", "engram_compressed_bytes",
           "engram_hot_mib", "engram_device_rows", "tensor_prefill_rows")


def measure(live, body, task):
    check(body["cache_salt"] == "" and all(t["type"] == "function" for t in body.get("tools", [])),
          "Benchmark only supports uncached, client-defined tools")
    before = live.wait()
    start = time.monotonic()
    result = live.request(CHAT, body)
    wall = time.monotonic() - start
    after = live.metrics()
    if after["requests"] - before["requests"] != 1 or not live.idle():
        return None
    usage = result["usage"]
    choice = result["choices"][0]
    msg = choice["message"]
    if task == "tools":
        calls = msg.get("tool_calls") or []
        check(len(calls) == 1 and calls[0]["function"]["name"] == "lookup_bin"
              and json.loads(calls[0]["function"]["arguments"]) == {"number": 42}, "Invalid tool call")
        calls[0].pop("id", None)
    counts = {k: after[k] - v for k, v in before.items() if k != "requests"}
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    check(cached == 0 and usage["completion_tokens"] > 1 and counts["mtp_rounds"] > 0,
          "Unexpected prefix reuse, short generation or inactive MTP")
    return dict(prompt=usage["prompt_tokens"], task=task, cached=cached,
                generated=usage["completion_tokens"], stop=choice["finish_reason"],
                reasoning=usage["completion_tokens_details"]["reasoning_tokens"],
                answer=bool(msg.get("content")), prefill=usage["prefill_tokens_per_second"],
                decode=usage["decode_tokens_per_second"], ttft=usage["time_to_first_token"],
                wall=wall, digest=hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest(),
                **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--max-length", type=int, default=16384,
                        choices=(1024, 8192, 16384, 65536, 261120))
    parser.add_argument("--answers", action="store_true",
                        help="Run only writing and code at 1K with a 4096-token budget")
    parser.add_argument("--direct", action="store_true",
                        help="With --answers, explicitly disable thinking for the same prompts")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    check(args.repeats > 0, "Use a positive repetition count")
    check(not args.direct or args.answers, "Use --direct with --answers")
    live = Live(args.port, 0.5)
    def profile():
        info = live.info()
        return {k: info[k] for k in PROFILE}

    initial = profile()
    report(stage="profile", **initial)
    for repetition in range(1, args.repeats + 1):
        for expected, task, body in context_cases(live.model, args.max_length):
            if args.answers:
                if expected != 1024 or task == "tools":
                    continue
                body["max_tokens"] = 4096
                if args.direct:
                    body["reasoning_effort"] = "off"
            for attempt in range(3):
                row = measure(live, body, task)
                if row is not None:
                    break
                report(stage="overlap", task=task, target=expected, repetition=repetition)
            check(row is not None and profile() == initial, "Traffic overlap or changed profile")
            report(stage="sample", target=expected, repetition=repetition, **row)
    report(stage="complete", pauses=live.pauses)


if __name__ == "__main__":
    main()
