"""Run under scripts/guarded.sh on idle GPUs only."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import sys
import time

from release import Monitor, Trial, check, report


def wait(server, active, waiting, tier, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        info = server.call("/server_info")
        if (info["active_requests"], info["waiting_requests"], info["kv_storage"]) == (
                active, waiting, tier):
            report(stage="scheduler", active=active, waiting=waiting, tier=tier,
                   largest=info["max_batch"])
            return
        time.sleep(.1)
    raise RuntimeError("Scheduler did not reach expected state")


def pressure(server, pool, overflow):
    def submit(n, count):
        return {f"load-{i}": pool.submit(server.call, "/generate", dict(
            input_ids=[1000 + i] * n, rid=f"load-{i}", cache_salt="",
            sampling_params=dict(max_new_tokens=count, temperature=0, ignore_eos=True)), 900)
                for i in range(8)}

    jobs = submit(150000, 1000000)
    wait(server, 6, 2, "fp8_e5m2")
    for rid in jobs:
        server.call("/abort_request", dict(rid=rid))
    for job in jobs.values():
        check(job.result()["status"] == "cancelled", "Pressure cancellation failed")
    wait(server, 0, 0, "bf16")

    before = server.metrics()
    start = time.monotonic()
    # 8 x (131068 + 4) fills the entire pool. Further outputs require
    # waiting for another stream or reconstructing a displaced history.
    size = 131068 if overflow else 100000
    jobs = submit(size, 32)
    wait(server, 8, 0, "fp8_e5m2")
    for rid, job in jobs.items():
        result = job.result()
        meta = result["meta_info"]
        check(meta["id"] == rid and meta["completion_tokens"] == len(result["output_ids"]) == 32
              and meta["prompt_tokens"] == size and meta["kv_storage"] == "fp8_e5m2"
              and meta["finish_reason"]["type"] == "length", "Incorrect response under pressure")
    report(stage="completed", prompts=8, tokens_each=size, generated_each=32,
           seconds=round(time.monotonic() - start, 2))
    wait(server, 0, 0, "bf16")
    metrics = {key: value - before[key] for key, value in server.metrics().items()}
    check(metrics["cordite_generated_tokens_total"] == 8 * 32 and
          metrics["cordite_prompt_tokens_total"] == 8 * size and
          metrics["cordite_finished_requests_total"] == 8, "Replay inflated API counters")
    replayed = metrics["cordite_replayed_tokens_total"]
    pauses = metrics["cordite_kv_pauses_total"]
    report(stage="replay", tokens=replayed, rebuilds=metrics["cordite_kv_rebuilds_total"],
           moves=metrics["cordite_kv_moves_total"], pauses=pauses)
    if overflow:
        check(pauses == 1 and 0 < replayed < 2 * size, "Expected a single replay")
        check(metrics["cordite_kv_moves_total"] > 0, "Expected on-device compaction")
    else:
        check(not pauses and replayed < size, "Unnecessary full replay after promotion")
    check(server.call("/generate", dict(input_ids=[1001], sampling_params=dict(
        max_new_tokens=1)))["meta_info"]["kv_storage"] == "bf16", "Idle demotion failed")


if __name__ == "__main__":
    trial = Trial(SimpleNamespace(binary=sys.argv[1], config=sys.argv[2], cache_mib=512,
                                  hot_mib=0, shard_hot=False, warm=False, tensor_core=True))
    with Monitor(), trial.running(), ThreadPoolExecutor(8) as workers:
        pressure(trial, workers, "--overflow" in sys.argv[3:])
