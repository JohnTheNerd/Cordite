"""Small matched comparisons against the original Transformers checkpoint.
Run only via scripts/guarded.sh.
No model code or data is downloaded. No prompts, answers or traces are saved.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tomllib

import numpy as np

from numerical import compare, fixture, trace
from release import Monitor, check, report


def questions(args):
    raw = args.arc.read_bytes()
    records = json.loads(raw)["rows"]
    check([r["row_idx"] for r in records] == list(range(100)), "Expected first 100 ARC test rows")
    check(len({r["row"]["id"] for r in records}) == 100
          and not any(r.get("truncated_cells") for r in records), "Duplicate or truncated ARC rows")
    report(stage="dataset", sha256=hashlib.sha256(raw).hexdigest())

    def encode(text, *flags):
        cmd = [args.tokenizer, "encode", "--config", args.config, *flags]
        return list(map(int, subprocess.check_output(cmd, input=text.encode()).split()))

    letters = "ABCD"
    choices = [encode(c) for c in letters]
    check(all(len(x) == 1 for x in choices) and len({x[0] for x in choices}) == 4,
          "Expected four distinct single-token choices")
    prompts, answers = [], []
    for rec in records:
        row = rec["row"]
        options = row["choices"]
        check(len(set(options["label"])) == len(options["label"]) == len(options["text"]) == 4
              and row["answerKey"] in options["label"], "Expected four choices and a valid answer")
        text = row["question"] + "\n" + "\n".join(c + ". " + t for c, t in zip(letters, options["text"]))
        text += "\nAnswer with just the letter of the correct option."
        prompts.append(encode(text, "--chat", "--effort", "off"))
        answers.append(choices[options["label"].index(row["answerKey"])][0])
    check(max(map(len, prompts)) <= 512, "Unexpected input size")
    return prompts, np.array(answers), np.array(choices).flatten()


def native(args, prompts, letters):
    lines = [" ".join(map(str, letters))]
    lines.extend(" ".join(map(str, [len(ids)] + ids)) for ids in prompts)
    out = subprocess.check_output([args.choices, args.config], input="\n".join(lines),
                                  text=True, timeout=900)
    result = np.array([list(map(int, line.split())) for line in out.splitlines()])
    check(result.shape == (100, 2), "Incomplete native scores")
    return result[:, 0], result[:, 1]


def evaluate(args):
    prompts, answers, letters = questions(args)
    predictions = {}
    def score(name, greedy, predicted):
        hit = predicted == answers
        report(stage="arc", engine=name, correct=int(hit.sum()), total=len(hit),
               greedy_hits=int((greedy == answers).sum()), nonletter=int((~np.isin(greedy, letters)).sum()))
        check(np.isin(predicted, letters).all(), "Unexpected choice")
        for other, previous in predictions.items():
            report(stage="comparison", reference=other, candidate=name,
                   changed=int((predicted != previous).sum()), lost=int(((previous == answers) & ~hit).sum()),
                   gained=int(((previous != answers) & hit).sum()))
        predictions[name] = predicted

    score("native", *native(args, prompts, letters))
    fixtures = [fixture(args, name, args.prefix) for name in ("docs", "code")]
    traces = {}
    for name, binary in [("native", args.reference), ("private", args.candidate)]:
        if binary:
            traces[name] = [trace(binary, args.config, prefix, labels) for prefix, labels in fixtures]
    # Import the reference framework only after the last native process exits.
    from hf_reference import forward
    cfg = tomllib.loads(Path(args.config).read_text())
    for mode in ("original", "qat"):
        path = cfg["engrams"] if mode == "original" else cfg["model"]
        results, logits = forward(path, cfg["engrams"], prompts, fixtures, mode == "qat", letters,
                                  fp8_engrams=cfg.get("engram_format") == "fp8")
        score(mode, *results)
        for other, rows in traces.items():
            for (source, (_, labels)), ref, test in zip(zip(("docs", "code"), fixtures), logits, rows):
                report(stage="loss", source=source, reference=mode, candidate=other,
                       **compare(ref, test, labels))
        traces[mode] = logits


def distribution(args):
    # Both engines score the first continuation token from the final prefix
    # position, then condition only on the same ground-truth continuation.
    names = ("docs", "code")
    fixtures = [fixture(args, name, args.prefix) for name in names]
    check(args.count <= 256, "Full-vocabulary comparison supports up to 256 labels per fixture")
    report(stage="distribution_inputs", prefix=args.prefix, count=args.count,
           fingerprint=hashlib.sha256(json.dumps(fixtures).encode()).hexdigest())
    native = [trace(args.reference, args.config, p, y, tensor=True) for p, y in fixtures]
    from hf_reference import model_forward
    cfg = tomllib.loads(Path(args.config).read_text())
    prompts = [p + y[:-1] for p, y in fixtures]
    from numerical import aggregate
    def measure(pair, left, right):
        rows = []
        for i, (name, (_, labels)) in enumerate(zip(names, fixtures)):
            result = compare(left[i], right[i], labels)
            rows.append(result)
            report(stage="distribution", pair=pair, source=name, **result)
        result = aggregate(rows)
        report(stage="distribution_total", pair=pair, reference_ppl=math.exp(result["reference_nll"]),
               candidate_ppl=math.exp(result["candidate_nll"]), **result)
    original = model_forward(cfg["engrams"], cfg["engrams"], prompts, False, teacher_rows=args.count)
    measure("bf16_native", original, native)
    qat = model_forward(cfg["model"], cfg["engrams"], prompts, True, teacher_rows=args.count,
                        fp8_engrams=cfg.get("engram_format") == "fp8")
    measure("bf16_qat", original, qat)
    measure("qat_native", qat, native)


def tail_inputs(render, encode, tools):
    from workloads import query
    # Sample all 32 remainders after the last aligned 32-token block.
    # Vary the actual task as well as the length, with no repeated histories.
    short = (
        "Name a mammal that flies.", "What is seven squared?", "Translate milk into German.",
        "Write a Python import for math.", "How many minutes are in two hours?",
        "Finish the sentence. The sun rises in the", "Spell out 42.", "What is the capital of Japan?",
        "Give the plural of goose.", "Which is larger, 31 or 13?", "Write a haiku about frost.",
        "Give one synonym for tiny.", "What is the chemical symbol for gold?",
        "Name a planet with rings.", "What follows Monday?", "Sort 4, 1, 2.",
    )
    topics = ("train timetables", "museum hours", "ferry fares", "market dates")
    long = [f"Look up {topic} in {town}." for town in ("Harlow", "Dover", "York", "Exeter")
            for topic in topics]
    requests = [dict(messages=query(t), tools=[], effort="off") for t in short]
    requests.extend(dict(messages=query(t), tools=tools, effort="off") for t in long)
    suffixes = [[], *map(encode, ("<tool_call>\n<function=",
                                 "<tool_call>\n<function=search_web>\n<parameter=",
                                 "<tool_call>\n<function=search_web>\n<parameter=__labels__>\n"))]
    notes = encode("".join(f"Entry {i} is provisional.\n" for i in range(32)))
    cases = []
    for i, (request, ids) in enumerate(zip(requests, render(requests))):
        tool = i >= len(short)
        width = (865 if tool else 32) + 2 * (i % 16)
        question = encode(request["messages"][0]["content"])
        offsets = [j for j in range(len(ids)) if ids[j:j + len(question)] == question]
        check(len(offsets) == 1, "Missing tail question")
        start = offsets[0]
        suffix = suffixes[i % 4] if tool else []
        fill = width - len(ids) - len(suffix)
        check(0 <= fill <= len(notes), "Unexpected tail padding")
        history = ids[:start] + notes[len(notes) - fill:] + ids[start:] + suffix
        cases.append(("tail_tool" if tool else "tail_plain", history, width))
    check(len(group_histories(cases)) == 32, "Duplicate tail history")
    return cases


def layer_inputs(args):
    from workloads import tool_label_fixture
    fixture = tool_label_fixture()

    def render(batch):
        out = subprocess.check_output([args.layer_driver, args.config, "--encode"],
                                      input=json.dumps(batch).encode(), timeout=60)
        prompts = [json.loads(line) for line in out.splitlines()]
        check(len(prompts) == len(batch), "Missing rendered prompt")
        return prompts

    def encode(text):
        encoded = subprocess.check_output([args.tokenizer, "encode", "--config", args.config,
                                           "--special"], input=text.encode(), timeout=60)
        return list(map(int, encoded.split()))

    if args.tails:
        cases = tail_inputs(render, encode, fixture["tools"])
    else:
        cases = standard_inputs(args, render, encode, fixture)
    check(all(0 < n <= len(p) <= 2048 and all(type(k) is int and 0 <= k < 248320 for k in p)
              for _, p, n in cases), "Invalid fixture")
    report(stage="layer_inputs", cases=len(cases), tokens=sum(len(p) for _, p, _ in cases),
           fingerprint=hashlib.sha256(json.dumps(cases).encode()).hexdigest())
    return cases


def standard_inputs(args, render, encode, fixture):
    from workloads import LABEL_CONTINUATION, query
    plain = [
        "What is the capital of France?", "What is 17 times 23?", "Translate 'rain' to Spanish.",
        "Return the next integer after 199.", "Complete this line of Python.\ndef square(n):\n    return",
        "In one word, what color is grass?", "List two common fruit.", "Write a short greeting.",
        "What is 32 divided by 4?", "Give the opposite of north.", "Spell the number 91.",
        "Return just the JSON boolean that represents true.",
    ]
    requests = [dict(messages=query(t), tools=[], effort="off") for t in plain]
    requests.extend(dict(messages=query(t), tools=fixture["tools"], effort=effort)
                    for effort in ("off", "high", "xhigh") for t in (
                        "Find the schedule for the Larkspur Kite Fair.",
                        "Use fetch_url to read https://example.org/.",
                        "Use two searches to compare prices of paper and cardboard.",
                        fixture["messages"][0]["content"]))
    prompts = render(requests)
    cases = [("plain" if i < len(plain) else "tool", p, len(p)) for i, p in enumerate(prompts)]
    # Include both sides of prefill partition boundaries and typed markup.
    ids = prompts[requests.index(dict(messages=fixture["messages"], tools=fixture["tools"],
                                     effort=fixture["reasoning_effort"]))]
    for n in (1, 4, 8, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513):
        check(n < len(ids), "Tool fixture too short")
        cases.append(("prefix", ids[:n], n))
    for tag in ("<tool_call>\n<function=", "<tool_call>\n<function=fetch_url>\n<parameter=",
                "<tool_call>\n<function=fetch_url>\n<parameter=__labels__>\n",
                "<tool_call>\n<function=search_web>\n<parameter=query>\n"):
        suffix = encode(tag)
        for p in prompts[len(plain):len(plain) + 4]:
            cases.append(("markup", p + suffix, len(p)))
    # Pin the synthetic continuation so the regression survives changes in
    # generation. The live tool test can also export a fresh continuation.
    if args.boundary:
        target = json.loads(args.boundary.read_text())
        check(isinstance(target, list) and len(target) > len(ids) + 8 and target[:len(ids)] == ids,
              "Synthetic boundary does not match the rendered tool fixture")
    else:
        target = ids + encode(LABEL_CONTINUATION)
        check(len(ids) == 848 and len(target) == 900, "Tool boundary fixture moved")
    for start in [len(ids), *range(len(target) - 8, len(target) + 1)]:
        cases.append(("boundary", target, start))
    if args.boundary_only:
        cases = [c for c in cases if c[0] == "boundary"]
    if args.wide:
        # Exercise the shared-expert split at 1024 and the fused residual
        # projection at 2048. Hold the entire history fixed across each pair.
        question = encode(fixture["messages"][0]["content"])
        offsets = [i for i in range(len(ids)) if ids[i:i + len(question)] == question]
        check(len(offsets) == 1, "Could not locate the synthetic user message")
        start = offsets[0]
        notes = encode("".join(f"Record {i} describes an event in June.\n" for i in range(200)))
        cases = []
        for width in (1024, 2048):
            for suffix in ("", "<tool_call>\n<function=", "<tool_call>\n<function=fetch_url>\n<parameter=",
                           LABEL_CONTINUATION):
                ending = ids[start:] + (encode(suffix) if suffix else [])
                fill = width - start - len(ending)
                check(0 < fill <= len(notes), "Unexpected synthetic padding")
                history = ids[:start] + notes[-fill:] + ending
                for prefix in (width - 1, width):
                    cases.append((f"wide_{width}", history, prefix))
    return cases


def read_samples(data, count):
    layer = np.dtype([("hidden", "<u2", (8192,)), ("routes", "<i4", (8,))])
    record = np.dtype([("layers", layer, (40,)), ("logits", "<f4", (248320,))])
    check(len(data) == count * record.itemsize, "Wrong activation trace length")
    rows = np.frombuffer(data, dtype=record)
    hidden = (rows["layers"]["hidden"].astype("<u4") << 16).view("<f4")
    return hidden, rows["layers"]["routes"].copy(), rows["logits"].copy()


def validate_samples(sample, n):
    h, routes, logits = sample
    check(h.shape == (n, 40, 8192) and routes.shape == (n, 40, 8) and
          logits.shape == (n, 248320), "Missing layer data")
    check(np.isfinite(h).all() and np.isfinite(logits).all() and
          np.all(np.linalg.norm(h, axis=2) > 0), "Invalid layer values")
    check(np.all((routes >= 0) & (routes < 256)) and
          np.all(np.diff(np.sort(routes, axis=2), axis=2) > 0), "Invalid expert IDs")


def group_histories(cases):
    histories = {}
    for i, (_, tokens, _) in enumerate(cases):
        histories.setdefault(tuple(tokens), []).append(i)
    return histories


def compare_layers(name, ref, test, cases):
    h, routes, logits = ref
    other, chosen, scores = test
    # Routes are sets. Equal weights may be ordered differently.
    common = (routes[..., :, None] == chosen[..., None, :]).any(-1).sum(-1)
    error = np.linalg.norm(h - other, axis=2) / np.linalg.norm(h, axis=2)
    predicted, actual = logits.argmax(1), scores.argmax(1)
    differing = np.flatnonzero(predicted != actual)
    exact = (logits.view("u4") == scores.view("u4")).all(axis=1)

    def probs(v):
        p = np.exp(v.astype("f8") - v.max())
        return p / p.sum()

    tv = np.array([.5 * np.abs(probs(a) - probs(b)).sum() for a, b in zip(logits, scores)])
    # Give one history split ten ways the same total weight as an unsplit prompt.
    histories = group_histories(cases)
    groups = histories.values()
    report(stage="layer_compare", pair=name, cases=len(cases), top1_differences=len(differing),
           identical_logit_rows=int(exact.sum()), changed_indices=differing.tolist(),
           mean_tv=round(float(tv.mean()), 6), max_tv=round(float(tv.max()), 6),
           histories=len(groups),
           histories_with_changes=sum(bool(np.any(predicted[ix] != actual[ix])) for ix in groups),
           history_mean_tv=round(float(np.mean([tv[ix].mean() for ix in groups])), 6),
           mean_relative_l2=error.mean(0).round(6).tolist(),
           mean_shared_experts=common.mean(0).round(3).tolist(),
           first_changed_layer=next((i for i in range(40) if np.any(error[:, i])), None))
    for i in differing.tolist():
        a, b = predicted[i], actual[i]
        group, tokens, prefix = cases[i]
        # Keep exact token-ID disagreement visible even for tied BF16 scores.
        report(stage="layer_mismatch", pair=name, index=i, group=group, prefix=prefix,
               length=len(tokens), reference_id=int(a), candidate_id=int(b),
               reference_gap=float(logits[i, a] - logits[i, b]),
               candidate_gap=float(scores[i, b] - scores[i, a]),
               first_changed_layer=next((k for k in range(40) if error[i, k]), None),
               first_route_change=next((k for k in range(40) if common[i, k] < 8), None),
               final_relative_l2=float(error[i, -1]))
    for group in dict.fromkeys(case[0] for case in cases):
        ix = [i for i, c in enumerate(cases) if c[0] == group]
        report(stage="layer_group", pair=name, group=group, count=len(ix),
               top1_changes=int((predicted[ix] != actual[ix]).sum()),
               mean_tv=round(float(tv[ix].mean()), 6), max_tv=round(float(tv[ix].max()), 6))
    return len(differing)


def evaluate_layers(args, cases):
    payload = [str(len(cases))]
    for _, tokens, prefix in cases:
        payload.append(" ".join(map(str, [prefix, len(tokens), *tokens])))
    native_runs = {}
    for mode in ("--scalar", "--tensor-core"):
        report(stage="native_start", mode=mode)
        data = subprocess.check_output([args.layer_driver, args.config, mode],
                                       input=("\n".join(payload) + "\n").encode(), timeout=600)
        native_runs[mode] = read_samples(data, len(cases))
        del data
        validate_samples(native_runs[mode], len(cases))
        report(stage="native_complete", mode=mode)
    scalar, tensor = native_runs.values()
    compare_layers("scalar_tensor", scalar, tensor, cases)
    histories = group_histories(cases)
    for splits in histories.values():
        if len(splits) < 2:
            continue
        for name, (hidden, routes, scores) in native_runs.items():
            first = splits[0]
            for i in splits[1:]:
                delta = hidden[i] - hidden[first]
                rel = np.linalg.norm(delta, axis=1) / np.linalg.norm(hidden[first], axis=1)
                shared = (routes[first, :, :, None] == routes[i, :, None, :]).any(-1).sum(-1)
                report(stage="partition", mode=name, group=cases[i][0], index=i, prefix=cases[i][2],
                       first_index=first, first_prefix=cases[first][2],
                       first_id=int(scores[first].argmax()), split_id=int(scores[i].argmax()),
                       first_layer=next((k for k in range(40) if rel[k]), None),
                       first_route_change=next((k for k in range(40) if shared[k] < 8), None),
                       relative_l2=rel.round(6).tolist(),
                       logit_max_delta=float(np.max(np.abs(scores[i] - scores[first]))))
    # Repeated boundary cases have identical token histories. Evaluate
    # each unique history once with Transformers, then align by index.
    indices = np.empty(len(cases), dtype=int)
    for row, splits in enumerate(histories.values()):
        indices[splits] = row
    prompts = [list(p) for p in histories]
    cfg = tomllib.loads(Path(args.config).read_text())
    from hf_reference import forward, model_forward
    import torch
    import transformers
    report(stage="reference_begin", unique=len(prompts), torch=torch.__version__,
           transformers=transformers.__version__, batch_tokens=args.batch_tokens,
           model_forward=args.model_forward)
    results = {"tensor": tensor, "scalar": scalar}
    for packed in ([True] if args.qat_only else [True, False]):
        path = cfg["model"] if packed else cfg["engrams"]
        if args.model_forward:
            data = model_forward(path, cfg["engrams"], prompts, packed, batch_tokens=args.batch_tokens,
                                 fp8_engrams=cfg.get("engram_format") == "fp8")
        else:
            data = forward(path, cfg["engrams"], prompts, [], packed, None, capture=True,
                           batch_tokens=args.batch_tokens, fp8_engrams=cfg.get("engram_format") == "fp8")
        ref = tuple(x[indices] for x in data)
        del data
        validate_samples(ref, len(cases))
        if packed:
            results["qat"] = ref
            compare_layers("qat_scalar", ref, scalar, cases)
            differences = compare_layers("qat_tensor", ref, tensor, cases)
        else:
            results["bf16"] = ref
            compare_layers("bf16_qat", ref, results["qat"], cases)
            compare_layers("bf16_scalar", ref, scalar, cases)
            compare_layers("bf16_tensor", ref, tensor, cases)
    for name, (_, _, logits) in results.items():
        for i, (group, tokens, prefix) in enumerate(cases):
            if group == "boundary" or group.startswith("wide_"):
                winners = np.argsort(-logits[i], kind="stable")[:2]
                report(stage="layer_boundary", mode=name, group=group, index=i,
                       prefix=prefix, best=winners.tolist(),
                       margin=float(logits[i, winners[0]] - logits[i, winners[1]]),
                       object_minus_array=float(logits[i, 4754] - logits[i, 1143]))
    report(stage="layer_complete", cases=len(cases), top1_differences=differences)
    check(differences == 0, "Native tensor and same-checkpoint Transformers top tokens differ")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arc", type=Path)
    mode.add_argument("--layers", action="store_true")
    mode.add_argument("--distribution", action="store_true",
                      help="Full-vocabulary teacher forcing against both Transformers checkpoints")
    mode.add_argument("--operations", action="store_true",
                      help="Replay layer-0 operations with identical reference inputs")
    cli.add_argument("--device-driver", default="build/sm86/check_device")
    cli.add_argument("--layer-driver", default="build/sm86/check_layers")
    cli.add_argument("--boundary", type=Path)
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument("--qat-only", action="store_true",
                     help="Skip the second Transformers pass with the original BF16 weights")
    cli.add_argument("--model-forward", action="store_true",
                     help="Run the checkpoint's Qwen4Moe model forward with layer-wise offload")
    suite = cli.add_mutually_exclusive_group()
    suite.add_argument("--tails", action="store_true",
                       help="Compare 32 distinct plain and tool prompts with 32 to 63 tokens left")
    suite.add_argument("--wide", action="store_true",
                       help="Use paired histories across the 1024 and 2048 token graph boundaries")
    suite.add_argument("--boundary-only", action="store_true",
                       help="Evaluate one unpadded Transformers history against ten native splits")
    cli.add_argument("--batch-tokens", type=int, choices=(2048, 4096, 8192, 16384, 32768), default=8192,
                     help="Maximum padded tokens per Transformers layer comparison batch")
    cli.add_argument("--choices", default="build/sm86/check_choices")
    cli.add_argument("--tokenizer", default="build/sm86/cordite")
    cli.add_argument("--reference", default="build/sm86/check_teacher")
    cli.add_argument("--candidate")
    cli.add_argument("--config", default="local.toml")
    cli.add_argument("--prefix", type=int, default=1024)
    cli.add_argument("--count", type=int, default=128)
    args = cli.parse_args()
    if not args.layers and (args.qat_only or args.prepare_only or args.boundary or
                            args.model_forward or args.wide or args.tails or args.boundary_only or
                            args.batch_tokens != 8192):
        cli.error("Layer comparison options require --layers")
    if (args.wide or args.tails) and args.boundary:
        cli.error("--wide and --tails use fixed histories and cannot use --boundary")
    if args.batch_tokens > 8192 and not args.model_forward:
        cli.error("Large batches require --model-forward")
    check(256 <= args.prefix <= 1536 and 1 <= args.count <= 256, "Unexpected scoring length")
    if args.operations:
        with Monitor():
            tokens = layer_inputs(args)[-1][1]
            from hf_reference import layer_operations
            cfg = tomllib.loads(Path(args.config).read_text())
            layer_operations(cfg["model"], cfg["engrams"], tokens, args.device_driver)
    elif args.distribution:
        with Monitor():
            distribution(args)
    elif args.layers:
        cases = layer_inputs(args)
        if not args.prepare_only:
            with Monitor():
                evaluate_layers(args, cases)
    else:
        with Monitor():
            evaluate(args)
