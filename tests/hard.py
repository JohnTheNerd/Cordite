"""Local, paired, direct-choice test."""
import argparse
import hashlib
import http.client
import json
import contextlib
import math
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import uuid
import tomllib

import numpy as np
from release import Monitor, check, report

EXAMPLES = """Choose the single best answer to the last question. Read every option and use all the information supplied in the question. Respond with just the capital letter of the correct option, without parentheses, punctuation or explanation.

Example 1
A train travels east at a constant speed of sixty kilometers per hour. After one hour it stops for half an hour, then continues east at the same speed for another two hours. How far did it travel?
A. 60 kilometers
B. 120 kilometers
C. 150 kilometers
D. 180 kilometers
E. 210 kilometers
Answer: D

Example 2
There are four books in a row on a shelf. The green book is the leftmost book. The red book is somewhere to the left of the yellow book. The blue book is between the red book and the yellow book. Which book is second from the left?
A. The green book
B. The red book
C. The blue book
D. The yellow book
Answer: B

Question
"""


def prepare(args):
    import pyarrow.parquet as pq
    root = args.root
    for name in ("test.parquet", "logic.json"):
        report(file=name, sha256=hashlib.sha256((root / name).read_bytes()).hexdigest())
    records = pq.read_table(root / "test.parquet").to_pylist()
    rng = random.Random(4811)
    cases = []
    for cat in ["physics", "history", "economics", "psychology", "business"]:
        group = [r for r in records if r["category"] == cat and len(r["options"]) == 10]
        for r in rng.sample(group, 40):
            choices = "\n".join(f"{c}. {t}" for c, t in zip("ABCDEFGHIJ", r["options"]))
            cases.append(("mmlu", r["question"] + "\n" + choices, r["answer_index"], 10))
    for r in rng.sample(json.loads((root / "logic.json").read_bytes())["examples"], 100):
        cases.append(("bbh", r["input"], "ABCDEFG".index(r["target"][1]), 7))

    def encode(text, *opts):
        return list(map(int, subprocess.check_output([args.binary, "encode", "--config", args.config,
                                                      *opts], input=text.encode()).split()))

    letters = [encode(c) for c in "ABCDEFGHIJ"]
    check(all(len(x) == 1 for x in letters), "Not single tokens")
    def item(case):
        name, question, answer, options = case
        ids = encode(EXAMPLES + question + "\nAnswer with just the letter of the correct option.",
                     "--chat", "--effort", "off")
        check(256 < len(ids) <= 2048 and 0 <= answer < options, "Invalid length or label")
        return name, ids, answer, options
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(item, cases))
    (root / "items.json").write_text(json.dumps(([i[0] for i in letters], data)))
    report(n=len(data), lengths=np.percentile([len(row[1]) for row in data], [0, 50, 100]).tolist())


# Freeze both the complete test splits and the local prompt protocol.
SPLITS = {
    "logic": ("logic.json", 250, "2896c7e3482eea318dd37bcc370d24ec3cc91e8374c1784287b5dbd38a529e33"),
    "mmlu": ("test.parquet", 12032, "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"),
}


def complete_items(args):
    name, count, digest = SPLITS[args.suite]
    path = args.root / name
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Unexpected test split")
    letters = "ABCDEFGHIJ"
    if args.suite == "logic":
        rows = [(r["input"], letters.index(r["target"][1]), 7)
                for r in json.loads(path.read_bytes())["examples"]]
    else:
        import pyarrow.parquet as pq
        rows = []
        for r in pq.read_table(path).to_pylist():
            options = r["options"]
            choices = "\n".join(f"{c}. {t}" for c, t in zip(letters, options))
            rows.append((r["question"] + "\n" + choices, r["answer_index"], len(options)))
    check(len(rows) == count and all(0 <= y < n <= 10 for _, y, n in rows), "Incomplete test set")
    requests = [dict(messages=[dict(role="user", content=EXAMPLES + q +
                                   "\nAnswer with just the letter of the correct option.")],
                     tools=[], effort="off") for q, _, _ in rows]
    prompts = []
    for i in range(0, count, 1024):
        out = subprocess.check_output([args.layer_driver, args.config, "--encode"],
                                      input=json.dumps(requests[i:i+1024]).encode(), timeout=300)
        prompts.extend(json.loads(line) for line in out.splitlines())
    check(len(prompts) == count and all(0 < len(p) <= 2048 for p in prompts),
          "Incomplete suite or unsupported prompt length, no truncation allowed")
    ids = [subprocess.check_output([args.tokenizer, "encode", "--config", args.config],
                                   input=c.encode()).split() for c in letters]
    check(all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == 10, "Invalid answer tokens")
    ids = np.array([int(x[0]) for x in ids])
    fingerprint = hashlib.sha256(json.dumps([ids.tolist(), prompts]).encode()).hexdigest()
    report(stage="complete_split", suite=args.suite, rows=count, sha256=digest, tokens=fingerprint,
           max_length=max(map(len, prompts)), total_tokens=sum(map(len, prompts)))
    return ids, prompts, np.array([y for _, y, _ in rows]), np.array([n for _, _, n in rows]), fingerprint


def external_scores(paths, fingerprint, count):
    """Read third-party rows in split order. Refuse mismatched token streams."""
    from numerical import VOCAB
    result = {}
    for name, filename in paths:
        path = Path(filename)
        check(name.isidentifier() and name not in result and name != "native", "Invalid engine name")
        check(path.with_suffix(path.suffix + ".sha256").read_text().strip() == fingerprint,
              "External token fingerprint mismatch")
        check(path.stat().st_size == count * VOCAB * 4, "Incomplete external vocabulary")
        result[name] = np.memmap(path, mode="r", dtype="<f4", shape=(count, VOCAB))
    return result


def suite_scores(args, ids, prompts, scratch):
    from numerical import VOCAB
    lines = [" ".join(map(str, ids)), str(len(prompts))]
    lines.extend(" ".join(map(str, [len(p), *p])) for p in prompts)
    if scratch is not None:
        size = len(prompts) * VOCAB * 4
        check(shutil.disk_usage(args.vocab_scratch).free > size + (2 << 30),
              "Insufficient space for temporary full-vocabulary rows")
        subprocess.run([args.binary, args.config, "--suite-logits"],
                       input="\n".join(lines) + "\n", stdout=scratch, text=True, check=True)
        check(scratch.tell() == size, "Incomplete native vocabulary")
        scores = np.memmap(scratch, mode="r", dtype="<f4", shape=(len(prompts), VOCAB))
        return scores[:, ids], scores.argmax(1), scores
    out = subprocess.check_output([args.binary, args.config, "--suite"],
                                  input="\n".join(lines) + "\n", text=True)
    scores = np.loadtxt(out.splitlines(), ndmin=2)
    check(scores.shape == (len(prompts), 11) and np.isfinite(scores).all(), "Incomplete native rows")
    return scores[:, :10], scores[:, 10].astype(int), None


def choice_metrics(scores, greedy, ids, labels, counts):
    n = len(labels)
    check(scores.shape == (n, len(ids)) and greedy.shape == counts.shape == labels.shape and
          np.isfinite(scores).all() and (labels >= 0).all() and (labels < counts).all() and
          (counts <= len(ids)).all(), "Invalid suite results")
    valid = np.arange(len(ids)) < counts[:, None]
    scores = np.where(valid, scores.astype("f8"), -np.inf)
    pred = scores.argmax(1)
    loss = np.logaddexp.reduce(scores, axis=1) - scores[np.arange(n), labels]
    return pred, dict(rows=n, correct=int((pred == labels).sum()), choice_nll=float(loss.mean()),
                      greedy_hits=int((greedy == ids[labels]).sum()),
                      outside_choices=int((~((greedy[:, None] == ids) & valid).any(1)).sum()))


def paired_result(labels, ref, candidate):
    check(labels.shape == ref.shape == candidate.shape and len(labels) > 0, "Invalid pairing")
    gain = (candidate == labels).astype(int) - (ref == labels)
    # Bounded memory even for the complete MMLU-Pro split.
    rng = np.random.default_rng(4021)
    boot = np.concatenate([rng.choice(gain, (100, len(labels))).mean(1) for _ in range(100)])
    return dict(flips=int((candidate != ref).sum()), gained=int((gain > 0).sum()),
                lost=int((gain < 0).sum()), delta_pp=round(float(gain.mean()*100), 4),
                paired_ci_pp=np.round(np.percentile(boot * 100, [2.5, 97.5]), 3).tolist())


def complete(args):
    ids, prompts, labels, counts, fingerprint = complete_items(args)
    if args.mode == "prepare":
        return
    check(args.mode == "paired", "Use prepare or paired for a full suite")
    from numerical import aggregate, compare
    external = external_scores(args.external_logits, fingerprint, len(prompts))
    with Monitor(), contextlib.ExitStack() as stack:
        scratch = None
        if args.vocab_scratch:
            scratch = stack.enter_context(tempfile.TemporaryFile(dir=args.vocab_scratch))
        ranked, greedy, full = suite_scores(args, ids, prompts, scratch)
        native, metrics = choice_metrics(ranked, greedy, ids, labels, counts)
        report(engine="native", **metrics)
        predictions = {}
        for name, scores in external.items():
            predictions[name], metrics = choice_metrics(scores[:, ids], scores.argmax(1), ids, labels, counts)
            report(engine=name, **metrics)
            report(stage="native_vs_external", baseline=name,
                   **paired_result(labels, predictions[name], native))
        from hf_reference import model_forward
        cfg = tomllib.loads(Path(args.config).read_text())
        for key in (["engrams"] if args.bf16_only else ["engrams", "model"]):
            batches = []
            comparisons = {name: [] for name in external}
            seen = np.zeros(len(prompts), dtype=int)
            def measure(batch, logits):
                np.add.at(seen, batch, 1)
                batches.append(compare(logits, full[batch], ids[labels[batch]]))
                for name, rows in external.items():
                    comparisons[name].append(compare(logits, rows[batch], ids[labels[batch]]))
            scores = model_forward(cfg[key], cfg["engrams"], prompts, key == "model",
                                   choice_ids=ids, score_batch=measure if full is not None else None,
                                   fp8_engrams=cfg.get("engram_format") == "fp8")
            ref, metrics = choice_metrics(*scores, ids, labels, counts)
            if full is not None:
                check((seen == 1).all(), "Missing or repeated vocabulary comparisons")
                total = aggregate(batches)
                report(stage="answer_token_distribution", reference=key,
                       reference_ppl=math.exp(total["reference_nll"]),
                       native_ppl=math.exp(total["candidate_nll"]), **total)
                for name, stats in comparisons.items():
                    total = aggregate(stats)
                    report(stage="external_distribution", reference=key, engine=name,
                           candidate_ppl=math.exp(total["candidate_nll"]), **total,
                           **paired_result(labels, ref, predictions[name]))
            report(engine="transformers_bf16" if key == "engrams" else "transformers_qat",
                   **metrics, **paired_result(labels, ref, native))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode")
    parser.add_argument("--root", type=Path, default=Path("build/tcserve"))
    parser.add_argument("--binary", default="build/sm86/cordite")
    parser.add_argument("--port", type=int, default=15001)
    parser.add_argument("--config", default="local.toml")
    parser.add_argument("--suite", choices=SPLITS)
    parser.add_argument("--vocab-scratch", type=Path,
                        help="Temporary space for KL and answer-token perplexity on a full split")
    parser.add_argument("--bf16-only", action="store_true",
                        help="Skip the additional restored-QAT reference on a full split")
    parser.add_argument("--external-logits", nargs=2, action="append", default=[], metavar=("NAME", "FILE"),
                        help="Also compare raw FP32 vocabulary rows with matching FILE.sha256 token fingerprint")
    parser.add_argument("--layer-driver", default="build/sm86/check_layers")
    parser.add_argument("--tokenizer", default="build/sm86/cordite")
    args = parser.parse_args()
    if args.external_logits and not (args.suite and args.mode == "paired" and args.vocab_scratch):
        parser.error("External logits require paired --suite and --vocab-scratch")
    if not args.suite and (args.bf16_only or args.vocab_scratch):
        parser.error("Full reference options require --suite")
    if args.suite:
        complete(args)
        raise SystemExit
    if args.mode == "prepare":
        prepare(args)
    else:
        letters, items = json.loads((args.root / "items.json").read_bytes())
        if args.mode == "bf16":
            with Monitor():
                from hf_reference import forward
                path = tomllib.loads(Path(args.config).read_text())["engrams"]
                scores = forward(path, path, [x[1] for x in items], [], False, np.array(letters))
                np.save(args.root / "bf16.npy", scores)
        elif args.mode == "sglang":
            # Contact only an explicitly started local test server. No model
            # paths, prompts or output text are included in the report.
            scores = []
            for _, ids, _, _ in items:
                body = dict(input_ids=ids, cache_salt=uuid.uuid4().hex, return_logprob=True,
                            token_ids_logprob=letters,
                            sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True))
                conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
                try:
                    conn.request("POST", "/generate", json.dumps(body), {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    check(response.status == 200, "SGLang request failed")
                    meta = json.loads(response.read())["meta_info"]
                    check(meta["prompt_tokens"] == len(ids), "Length mismatch")
                    ranked = {k: v for v, k, *_ in meta["output_token_ids_logprobs"][0]}
                    scores.append([ranked[k] for k in letters])
                finally:
                    conn.close()
            check(np.isfinite(scores).all(), "Invalid SGLang scores")
            np.save(args.root / "sglang.npy", np.array(scores))
        elif args.mode in ("scalar", "tensor"):
            with Monitor():
                lines = [" ".join(map(str, letters))]
                lines.extend(" ".join(map(str, [len(ids), *ids])) for _, ids, _, _ in items)
                flag = "--hard-tensor" if args.mode == "tensor" else "--hard"
                out = subprocess.check_output([args.binary, args.config, flag],
                                              input="\n".join(lines) + "\n", text=True)
                scores = np.loadtxt(out.splitlines())
                check(scores.shape == (300, 10) and np.isfinite(scores).all(), "Invalid scores")
                np.save(args.root / (args.mode + ".npy"), scores)
        elif args.mode == "report":
            for group in ("mmlu", "bbh", "all"):
                idx = [i for i, r in enumerate(items) if group == "all" or r[0] == group]
                labels = np.array([items[i][2] for i in idx])
                preds = {}
                for mode in ("bf16", "sglang", "scalar", "tensor"):
                    scores = np.load(args.root / (mode + ".npy"))[idx].astype("f8")
                    check(scores.shape == (len(idx), 10) and np.isfinite(scores).all(), "Invalid score")
                    for i, j in enumerate(idx):
                        scores[i, items[j][3]:] = -np.inf
                    pred = scores.argmax(1)
                    correct = pred == labels
                    nll = np.logaddexp.reduce(scores, axis=1) - scores[range(len(idx)), labels]
                    report(dataset=group, mode=mode, n=len(idx), correct=int(correct.sum()),
                           choice_nll=round(float(nll.mean()), 5))
                    for ref, old in preds.items():
                        gain = correct.astype(int) - (old == labels)
                        delta = np.random.default_rng(4021).choice(gain, (10000, len(idx))).mean(1)
                        report(ref=ref, candidate=mode, flips=int((pred != old).sum()),
                               gained=int((gain > 0).sum()), lost=int((gain < 0).sum()),
                               paired_ci_pp=np.round(np.percentile(delta * 100, [2.5, 97.5]), 2).tolist())
                    preds[mode] = pred
        else:
            parser.error("Unknown mode")
