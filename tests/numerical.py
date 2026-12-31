"""Compare teacher-forced logits, never sample or enable a candidate.
Run under scripts/guarded.sh.
"""
import argparse
import json
import math
import uuid
from pathlib import Path
import subprocess
import sys

import numpy as np

from release import Monitor, ROOT, check, report

VOCAB = 248320


def compare(ref, test, labels):
    check(ref.shape == test.shape == (len(labels), VOCAB) and len(labels) > 0, "Trace shape mismatch")
    check(ref.dtype == test.dtype == np.float32, "Expected FP32 logits")
    check(all(0 <= y < VOCAB for y in labels), "Invalid label")
    changed = top_changes = matches_ref = matches_test = 0
    loss_ref, loss_test, kl, tv, maximum = [], [], [], [], 0.
    for left, right, label in zip(ref, test, labels):
        check(np.isfinite(left).all() and np.isfinite(right).all(), "Non-finite trace")
        a, b = int(left.argmax()), int(right.argmax())
        top_changes += int(a != b)
        matches_ref += int(a == label)
        matches_test += int(b == label)
        changed += int(np.count_nonzero(left.view(np.uint32) != right.view(np.uint32)))
        x, y = left.astype("f8"), right.astype("f8")
        maximum = max(maximum, float(np.abs(x - y).max()))
        for v in (x, y):
            v -= v.max()
            v -= np.log(np.exp(v).sum())
        loss_ref.append(-x[label])
        loss_test.append(-y[label])
        p = np.exp(x)
        kl.append(float((p * (x - y)).sum()))
        tv.append(float(.5 * np.abs(p - np.exp(y)).sum()))
    return dict(rows=len(labels), changed_fp32=changed, top_changes=top_changes,
                reference_hits=matches_ref, candidate_hits=matches_test,
                reference_nll=float(np.mean(loss_ref)), candidate_nll=float(np.mean(loss_test)),
                mean_kl=float(np.mean(kl)), mean_tv=float(np.mean(tv)),
                p95_tv=float(np.percentile(tv, 95)), max_abs_error=maximum)


def fixture(args, source, length):
    # Encode ONCE for both engines. The label at step j is always teacher
    # forced on the next step, even if one model's greedy choice disagrees.
    paths = {"code": ["src/kernels.cuh"],
             "docs": ["PLAN.md", "docs/SERVING.md", "docs/QENGINE.md", "docs/RELEASE_CHECKS.md"]}
    text = b"\n\n".join((ROOT / name).read_bytes() for name in paths[source])
    ids = subprocess.check_output([args.tokenizer, "encode", "--config", args.config], input=text)
    data = list(map(int, ids.split()))
    count = length + args.count
    check(len(data) >= count, f"{source} fixture has only {len(data)} tokens, need {count}")
    return data[:length], data[length:count]


def aggregate(results):
    rows = sum(r["rows"] for r in results)
    check(rows > 0, "No comparison rows")
    def mean(key):
        return sum(r[key] * r["rows"] for r in results) / rows
    delta = mean("candidate_nll") - mean("reference_nll")
    return dict(rows=rows, changed_fp32=sum(r["changed_fp32"] for r in results),
                top_changes=sum(r["top_changes"] for r in results),
                reference_hits=sum(r["reference_hits"] for r in results),
                candidate_hits=sum(r["candidate_hits"] for r in results),
                reference_nll=mean("reference_nll"), candidate_nll=mean("candidate_nll"),
                delta_nll=delta, mean_kl=mean("mean_kl"), mean_tv=mean("mean_tv"))


def trace(binary, config, prefix, labels, tensor=False):
    payload = f"{len(prefix)} {len(labels)}\n" + " ".join(map(str, prefix + labels)) + "\n"
    result = subprocess.run([binary, config] + (["--tensor-core"] if tensor else []), input=payload.encode(), stdout=subprocess.PIPE,
                            check=True, timeout=900)
    check(len(result.stdout) == len(labels) * VOCAB * 4, "Truncated or oversized trace")
    return np.frombuffer(result.stdout, dtype="<f4").reshape(len(labels), VOCAB)


def sglang_request(prefix, labels):
    return dict(input_ids=prefix + labels, cache_salt=uuid.uuid4().hex, return_logprob=True,
                logprob_start_len=len(prefix) - 1, top_logprobs_num=1,
                sampling_params=dict(max_new_tokens=1, temperature=0))


def compare_sglang(record, labels, ref, test, prefix):
    """Use a separately collected /generate response. Do not start or contact SGLang."""
    meta = record["meta_info"]
    check(meta["prompt_tokens"] == prefix + len(labels) and meta["cached_tokens"] == 0,
          "SGLang input length or cache state mismatch")
    probs = meta["input_token_logprobs"][-len(labels):]
    tops = meta["input_top_logprobs"][-len(labels):]
    check(len(probs) == len(tops) == len(labels), "Missing SGLang log probabilities")
    check([p[1] for p in probs] == labels, "SGLang token alignment mismatch")
    check(all(p[0] is not None and math.isfinite(p[0]) and p[0] <= 0 for p in probs),
          "Invalid SGLang label probability")
    winners = [t[0][1] for t in tops]
    check(all(0 <= w < VOCAB for w in winners), "Invalid SGLang winner")
    return dict(sglang_nll=-sum(p[0] for p in probs) / len(labels),
                sglang_reference_top_changes=int(np.count_nonzero(ref.argmax(axis=1) != winners)),
                sglang_candidate_top_changes=int(np.count_nonzero(test.argmax(axis=1) != winners)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--export-sglang", action="store_true", help="Only print synthetic /generate request JSONL")
    mode.add_argument("--sglang", type=Path, help="Offline JSONL responses, in the same fixture order")
    cli.add_argument("--tensor-core", action="store_true", help="Use Tensor Core graphs for the candidate only")
    cli.add_argument("--reference", default="build/sm86/check_teacher")
    cli.add_argument("--tokenizer", default="build/sm86/cordite")
    cli.add_argument("--config", default="local.toml")
    cli.add_argument("--count", type=int, default=64)
    cli.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 4096, 8192])
    cli.add_argument("--sources", nargs="+", choices=("docs", "code"), default=["docs", "code"])
    args = cli.parse_args()
    check(0 < args.count <= 512 and all(0 < n <= 262144 - args.count for n in args.lengths),
          "Invalid fixture size")
    if args.export_sglang:
        for source in args.sources:
            for length in args.lengths:
                print(json.dumps(sglang_request(*fixture(args, source, length))))
        return 0
    if not args.candidate:
        cli.error("specify --candidate for comparison")
    records = []
    if args.sglang:
        records = [json.loads(line) for line in args.sglang.read_text().splitlines()]
        check(len(records) == len(args.sources) * len(args.lengths), "Wrong SGLang record count")
    check(args.tensor_core or not Path(args.reference).samefile(args.candidate), "Select two distinct implementations")
    results = []
    with Monitor():
        for source in args.sources:
            for length in args.lengths:
                prefix, labels = fixture(args, source, length)
                lhs = trace(args.reference, args.config, prefix, labels)
                rhs = trace(args.candidate, args.config, prefix, labels, args.tensor_core)
                result = compare(lhs, rhs, labels)
                if records:
                    result.update(compare_sglang(records[len(results)], labels, lhs, rhs, length))
                del lhs, rhs
                report(source=source, prefix=length, **result)
                results.append(result)
    summary = aggregate(results)
    mismatches = summary["changed_fp32"]
    report(stage="exact_gate", passed=not mismatches, **summary)
    return 2 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
