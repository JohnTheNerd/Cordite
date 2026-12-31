"""Measure actual HTTP prefill, including engram fetch and MTP repair.
Only use scripts/guarded.sh.
"""
import argparse
import concurrent.futures
import hashlib
import json
import statistics
import sys

from release import ROOT, Monitor, Trial, check, report
from workloads import wait_bf16

sys.path.insert(0, str(ROOT / "scripts"))
from baseline import CODE, WRITING


def exercise(trial):
    digest = hashlib.sha256()

    def record(ids):
        digest.update(json.dumps(ids, separators=(",", ":")).encode())

    def generate(ids, count=16, salt=None, long=False, *, rejection=True):
        params = dict(temperature=1., seed=42, top_p=.95, top_k=20, max_new_tokens=count,
                      ignore_eos=True, speculative_rejection=rejection)
        if long:
            params.update(temperature=0, max_new_tokens=1)
        body = dict(input_ids=ids, sampling_params=params)
        body["cache_salt"] = salt or ""
        reply = trial.call("/generate", body, timeout=420)
        meta = reply["meta_info"]
        check(meta["prompt_tokens"] == len(ids) and meta["completion_tokens"] == (1 if long else count)
              and meta["kv_storage"] == ("fp8_e5m2" if long else "bf16"), "Unexpected response")
        if not salt:
            check(meta["cached_tokens"] == 0, "Unexpected prefix reuse")
        return reply["output_ids"], meta

    def tokens(text):
        return trial.call("/tokenize", {"text": text})["tokens"]

    def varied(seed, length=16384):
        return [1000 + (i * 7919 + seed) % 30001 for i in range(length)]

    info = trial.call("/server_info")
    check(info["tensor_prefill_rows"] == 8192, "Expected fast prefill")
    pool = [0.] * 4
    before = info["tensor_prefill_tokens"]
    for seed in range(3):
        ids = varied(seed)
        expected = None
        for i in range(4):
            output, meta = generate(ids)
            if expected is None:
                expected = output
            check(output == expected, "Unstable replay")
            pool[i] += meta["time_to_first_token"]
        record(expected)
        report(stage="varied", seed=seed, warm_tps=round(len(ids)/meta["time_to_first_token"]))
    info = trial.call("/server_info")
    check(info["tensor_prefill_tokens"] - before == 3 * 4 * 16384, "Unexpected scalar work")
    rates = [round(3 * 16384 / t, 2) for t in pool]
    report(stage="pooled", rates=rates, median=statistics.median(rates[1:]),
           shard_rows=info["engram_shard_rows"])

    for name, text in [("writing", WRITING[0]), ("python", CODE[0])]:
        tail = tokens(text)
        ids = varied(1, 16384 - len(tail)) + tail
        outputs, rates = [], []
        for i in range(3):
            result, meta = generate(ids, 384)
            outputs.append(result)
            rates.append(round(meta["completion_tokens_per_second"], 2))
        check(outputs[0] == outputs[1] == outputs[2], "Unstable seeded decode")
        record(outputs[0])
        report(stage=name, rates=rates, median=statistics.median(rates))

    # Exercise the 64 to 4096 row graphs, an unaligned suffix and nonzero KV bases.
    cases = [varied(i, 8191 - i * 127) for i in range(8)]
    expected = [generate(x, 8, rejection=False)[0] for x in cases]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        actual = list(pool.map(lambda x: generate(x, 8, rejection=False)[0], cases))
    check(actual == expected, "Interleaved prefill diverged")
    record(actual)
    report(stage="interleaved", passed=True)
    for n in (64, 128, 4096, 8192, 8193):
        x = varied(5, n)
        first, _ = generate(x, 16, "check-" + str(n))
        again, meta = generate(x, 16, "check-" + str(n))
        record(first)
        check(first == again and meta["cached_tokens"] == (n if n % 64 == 0 else n - 1), "Prefix mismatch")

    tail = tokens("\nThe secret color is")
    head = tokens("The secret color is orange.\n")
    x = head + [tokens(" sky")[0]] * (4096 - len(head) - len(tail)) + tail
    answer, _ = generate(x, 12)
    text = trial.call("/detokenize", {"tokens": answer})["text"]
    check("orange" in text.lower(), "Retrieval failure")
    before = trial.call("/server_info")["tensor_prefill_tokens"]
    # A large output ceiling alone no longer exercises the long tier.
    long_ids = [tokens(" sky")[0]] * 262144
    _, meta = generate(long_ids, long=True)
    info = wait_bf16(trial)
    check(info["tensor_prefill_tokens"] - before == len(long_ids), "Long path inactive")
    report(stage="long", tps_including_switch=round(len(long_ids)/meta["time_to_first_token"]))
    check(generate(x, 12)[0] == answer, "Tier transition changed output")
    check(trial.call("/server_info")["tensor_prefill_rows"] == 8192, "Missing BF16 graph")
    record(answer)
    report(stage="passed", output_sha256=digest.hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary")
    cli.add_argument("config")
    cli.add_argument("--hot-mib", type=int, default=0)
    cli.add_argument("--cache-mib", type=int, default=512)
    cli.add_argument("--warm", action="store_true")
    cli.add_argument("--shard-hot", action="store_true")
    cli.add_argument("--tensor-core", action="store_true")
    args = cli.parse_args()
    with Monitor():
        trial = Trial(args)
        with trial.running():
            exercise(trial)
