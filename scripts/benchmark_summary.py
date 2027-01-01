#!/usr/bin/env python3
"""Recompute the public summary tables from the checked-in aggregate data."""
import argparse
import hashlib
import json
import math
import re
import tomllib
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def serving(data):
    run = data["context_decode_2026_12_29"]
    profile = run["context_http_profile"]
    require(profile["engram_format"] == "fp8" and profile["effort"] == "xhigh", "Wrong serving setup")
    example = (ROOT / "docs/DEPLOYMENT.md").read_text().split("## Measured FP8 profile", 1)[1]
    settings = tomllib.loads(example.split("~~~toml", 1)[1].split("~~~", 1)[0])
    for key in ("engram_format", "cache_mib"):
        require(settings[key] == profile[key], f"Review {key} in the FP8 example")
    for key in ("slots", "effort", "hot_mib", "pool_only", "prepare_prefill", "shard_draft",
                "group_verify", "direct_top"):
        require(settings["server"][key] == profile[key], f"Review {key} in the FP8 example")
    server = settings["server"]
    require(server["draft_vocab"] == "full" and not server["presence_top"]
            and not server["group_decode"] and not server["batch_pair"], "Review FP8 control settings")
    for key in profile["before_and_after_switches"]:
        require(settings["server"][key] is True, f"Enable {key} in the FP8 example")
    rows = run["context_http"]
    lengths = (1024, 8192, 16384, 65536, 261120)
    require(run["selected"] == 28 and run["seed"] == 42, "Unexpected execution profile")
    require(len(rows) == 15 and {r["prompt"] for r in rows} == set(lengths), "Missing context samples")
    table = ["| Prompt tokens | Prefill (tokens/s) | Writing | Code | Client tool | Pooled decode |",
             "|---:|---:|---:|---:|---:|---:|"]
    paired = ["| Prompt tokens | Writing | Code | Client tool | Pooled | Pooled change |",
              "|---:|---:|---:|---:|---:|---:|"]
    prefill = ["| Prompt tokens | Kernels off, prefill | Kernels on, prefill | Change |", "|---:|---:|---:|---:|"]
    for length in lengths:
        group = {r["task"]: r for r in rows if r["prompt"] == length}
        require(set(group) == {"writing", "code", "tools"}, "Missing context task")
        for r in group.values():
            require(r["generated"] > 1 and 0 <= r["accepted"] <= r["proposed"], "Invalid MTP data")
            for side in ("before", "after"):
                for metric in ("prefill", "decode"):
                    rates = r[side][metric]
                    require(len(rates) == 3 and all(math.isfinite(x) and x > 0 for x in rates),
                            "Expected three positive rates per task")
        samples = []
        for side in ("before", "after"):
            tasks = [median(group[k][side]["decode"]) for k in ("writing", "code", "tools")]
            times = [(r["generated"] - 1, x) for r in group.values() for x in r[side]["decode"]]
            pooled = sum(n for n, _ in times) / sum(n / rate for n, rate in times)
            prompt = median(x for r in group.values() for x in r[side]["prefill"])
            samples.append((prompt, *tasks, pooled))
        before, after = samples
        rates = " | ".join(f"{v:.1f}" for v in after[1:])
        table.append(f"| {length:,} | {after[0]:,.0f} | {rates} |")
        pairs = " | ".join(f"{v:.1f} → {w:.1f}" for v, w in zip(before[1:], after[1:]))
        paired.append(f"| {length:,} | {pairs} | {after[-1] / before[-1] - 1:+.1%} |")
        change = f"{after[0] / before[0] - 1:+.1%}".replace("-", "−")
        prefill.append(f"| {length:,} | {before[0]:,.0f} | {after[0]:,.0f} | {change} |")
    return ["\n".join(t) for t in (table, paired, prefill)]


def pooled_decode(samples):
    return sum(r["generated"] - 1 for r in samples) / sum(
        (r["generated"] - 1) / r["decode"] for r in samples)


def live_serving(data):
    run = data["adaptive_bf16_2026_12_31"]
    info = run["profile"]
    require(info["engram_format"] == "bf16" and info["engram_compressed_bytes"] == 28215158784
            and info["engram_host_capacity_rows"] == 160003584 and info["engram_hot_mib"] == 0
            and info["engram_device_rows"] == 0 and info["max_running_requests"] == 8
            and info["context_length"] == 1048576 and info["supports_vision"]
            and info["tensor_prefill_rows"] == 8192, "Wrong live profile")
    require(run["seed"] == 42 and run["effort"] == "xhigh" and run["cache_mib"] == 27136,
            "Live benchmark settings changed")
    example = (ROOT / "docs/DEPLOYMENT.md").read_text().split("## Warm BF16 profile", 1)[1]
    config = tomllib.loads(example.split("~~~toml", 2)[2].split("~~~", 1)[0])
    require(config["engram_format"] == "bf16" and config["cache_mib"] == run["cache_mib"]
            and config["server"]["slots"] == info["max_running_requests"]
            and config["server"]["effort"] == run["effort"] and config["server"]["hot_mib"] == 0
            and all(config["server"][key] for key in ("vision", "long_kv", "tensor_core", "prepare_prefill",
                                                        "group_verify", "shard_draft", "stripe_mix",
                                                        "scan_index", "batch_select")), "Review warm BF16 example")
    settings = run["execution"]
    require(run["draft_projection"] == "balanced" and settings["draft_vocab"] == "adaptive"
            and settings["presence_top"] and settings["group_decode"] and not settings["batch_pair"],
            "Review adaptive defaults")
    for k, value in settings.items():
        section = config if k.startswith("engram_") else config["server"]
        require(section.get(k, False) == value, f"Review BF16 switch {k}")
    rows = run["context"]
    answers = run["answers"]
    tasks = ("writing", "code", "tools")
    lengths = (1024, 8192, 16384, 65536, 261120)
    require(len(rows) == 45 and len(answers) == 6, "Incomplete live run")

    all_rows = rows + answers + run["direct"]
    journal = run["journal"]
    require(journal["finished"] == journal["prefix_bypasses"] == len(all_rows)
            and journal["prefilled"] == sum(r["prompt"] for r in all_rows)
            and journal["decoded"] == sum(r["generated"] - 1 for r in all_rows)
            and journal["peak_active"] == 1 and all(journal[k] == 0 for k in (
                "cached", "peak_queued", "peak_paused", "cancelled", "errors")),
            "Live samples do not reconcile with the scheduler log")

    def group(records, length, task, limit):
        samples = [r for r in records if r["prompt"] == length and r["task"] == task]
        require(sorted(r["repetition"] for r in samples) == [1, 2, 3], "Missing repetition")
        for r in samples:
            require(r["target"] == length and r["cached"] == 0 and 1 < r["generated"] <= limit
                    and 0 <= r["reasoning"] <= r["generated"] and r["mtp_rounds"] > 0
                    and 0 < r["mtp_accepted_tokens"] <= r["mtp_proposed_tokens"]
                    and re.fullmatch("[0-9a-f]{64}", r["digest"]), "Invalid live usage")
            require(all(math.isfinite(r[k]) and r[k] > 0 for k in ("ttft", "wall", "decode", "prefill"))
                    and r["wall"] >= r["ttft"] >= length / r["prefill"], "Invalid timing")
            if task == "tools":
                require(r["stop"] == "tool_calls", "Expected a completed client tool call")
            elif limit == 192:
                require(r["stop"] == "length" and r["generated"] == r["reasoning"] == 192
                        and not r["answer"], "Unexpected short case")
        return samples

    def med(samples, field):
        return median(r[field] for r in samples)

    table = ["| Input tokens | Prefill (tok/s) | First token (s) | Writing | Code | Tool call | Pooled decode |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    detail = ["| Input tokens | Task | Output tokens | Reasoning tokens | MTP accepted | Decode min / median / max (tok/s) | HTTP time (s) |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    reference = []
    for length in lengths:
        combined = []
        for task in tasks:
            samples = group(rows, length, task, 192)
            combined.extend(samples)
            first = samples[0]
            fields = ("generated", "reasoning", "digest", "mtp_rounds", "mtp_proposed_tokens",
                      "mtp_accepted_tokens", "stop", "answer")
            require(all(r[k] == first[k] for r in samples for k in fields), "Replay changed")
            if length <= 16384:
                reference.append(dict(first, stage="context_sample"))
            rates = " / ".join(f"{d:.1f}" for d in sorted(r["decode"] for r in samples))
            accept = first["mtp_accepted_tokens"] / first["mtp_proposed_tokens"]
            detail.append(f"| {length:,} | {task} | {first['generated']} | {first['reasoning']} | "
                          f"{accept:.1%} | {rates} | {med(samples, 'wall'):.3f} |")
        rates = " | ".join(f"{med(combined[i:i + 3], 'decode'):.1f}" for i in (0, 3, 6))
        table.append(f"| {length:,} | {med(combined, 'prefill'):,.0f} | {med(combined, 'ttft'):.3f} | "
                     f"{rates} | {pooled_decode(combined):.1f} |")

    require(run["direct_effort"] == "off" and len(run["direct"]) == 6 and run["context_cap"] == 192
            and run["answer_cap"] == 4096 and run["overlaps"] == 0 and run["pauses"] == 0,
            "Wrong answer profile or overlapping traffic")
    longer = ["| 1K input | Mode | Finished answers | Median output | Median reasoning | Pooled decode (tok/s) | Median HTTP time (s) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for mode, records in (("Direct", run["direct"]), ("xhigh", answers)):
        for task in tasks[:2]:
            samples = group(records, 1024, task, 4096)
            done = sum(r["stop"] == "stop" and r["answer"] for r in samples)
            fields = ("generated", "reasoning", "digest", "mtp_rounds", "mtp_proposed_tokens",
                      "mtp_accepted_tokens", "stop", "answer")
            require(all(r[k] == samples[0][k] for r in samples for k in fields), "Answer replay changed")
            if mode == "Direct":
                require(done == 3 and not any(r["reasoning"] for r in samples), "Incomplete direct answer")
            elif task == "writing":
                require(done == 3 and all(0 < r["reasoning"] < r["generated"] for r in samples),
                        "Review xhigh writing completion")
            else:
                require(all(r["stop"] == "length" and not r["answer"] and
                            r["reasoning"] == r["generated"] == 4096 for r in samples), "Review xhigh code limit")
            longer.append(f"| {task.title()} | {mode} | {done}/3 | {med(samples, 'generated'):,} | "
                          f"{med(samples, 'reasoning'):,} | {pooled_decode(samples):.1f} | {med(samples, 'wall'):.3f} |")
    peaks = ["| Fastest single request | Rate (tok/s) | Input tokens | Task | Output tokens |",
             "|---|---:|---:|---|---:|"]
    for metric in ("prefill", "decode"):
        r = max(rows, key=lambda row: row[metric])
        peaks.append(f"| {metric.title()} | {r[metric]:,.1f} | {r['prompt']:,} | {r['task']} | {r['generated']} |")
    return ["\n".join(t) for t in (table, detail, longer, peaks)], reference


def diagnostics(data):
    run = data["live_accuracy_2026_12_29"]["diagnostic_samples"]
    table = ["| Sample | Correct bare answer | Correct allowing bold | Wrong letter or number | Other output |",
             "|---|---:|---:|---:|---:|"]
    for key, name in (("arc_challenge", "ARC-Challenge"), ("gsm8k", "GSM8K")):
        row = run[key]
        n, correct = row["cases"], row["correct_allowing_bold"]
        require(row["incomplete"] == 0 and correct + row["wrong"] + row["other"] == n,
                "Invalid diagnostic counts")
        table.append(f"| {name}, first {n} | {row['exact']} | {correct} | {row['wrong']} | {row['other']} |")
    return "\n".join(table)


def comparison(data):
    tasks = data["comparison_2026_12_28"]
    dist = data["extended_fidelity_2026_12_29"]
    bfcl = data["bfcl_paired_xhigh_extension"]
    full = data["bfcl_full_xhigh_2026_12_29"]["summary"]
    require((dist["targets"], bfcl["episodes"], full["rows"]) == (102400, 200, 800),
            "Unexpected distribution or BFCL sample size")
    table = ["| Configuration | MMLU-Pro | BBH deduction | BFCL matched | BFCL full | PPL | KL from BF16 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, engine, model, agent in (
            ("Transformers BF16", "transformers_bf16", None, None),
            ("Cordite QAT, BF16 engrams", "native", "cordite", "cordite"),
            ("llama.cpp Unsloth", "llama", "llama", "llama_cpp"),
            ("Strata Balanced v3", "strata", "strata", "strata")):
        scores = []
        for key, count, decimals in (("mmlu", 12032, 2), ("logic", 250, 1)):
            row, = [r for r in tasks[key] if r.get("engine") == engine and "correct" in r]
            require(row["rows"] == count and 0 <= row["correct"] <= count, "Invalid choice totals")
            scores.append(f"{row['correct'] / count:.{decimals}%}")
        m = dist["metrics"][model or "cordite"]["pooled"]
        require(m["n"] == dist["targets"], "Incomplete distribution run")
        ppl = m["candidate_ppl" if model else "reference_ppl"]
        kl = f"{m['mean_kl']:.5f}" if model else "0"
        paired = f"{bfcl[agent]['passed']}/200" if agent else "—"
        total = f"{full['passed']}/800" if engine == "native" else "—"
        table.append(f"| {label} | {scores[0]} | {scores[1]} | {paired} | {total} | {ppl:.4f} | {kl} |")
    latest = data["engram_quality_2026_12_30"]
    trial = latest["bfcl"]
    choices = latest["choices"]
    scores = []
    for key, count, digits in (("mmlu", 12032, 2), ("logic", 250, 1)):
        row = choices[key]
        change = row["paired"]
        new = row["fp8"]["correct"]
        require(row["rows"] == count and 0 <= new <= count and
                new - row["bf16"]["correct"] == change["gained"] - change["lost"],
                "Invalid paired choice totals")
        scores.append(f"{new / count:.{digits}%}")
    matched = 0
    for group in trial["categories"]:
        key = group["category"]
        passed = set(trial["passed_ids_by_category"][key])
        require(group["rows"] == 200 and len(passed) == group["passed"] and passed <= set(range(200)),
                "Invalid BFCL group")
        ids = sorted(range(200), key=lambda i: hashlib.sha256(f"multi_turn_{key}_{i}".encode()).digest())
        count = len(passed.intersection(ids[:50]))
        require(count == trial["matched_by_category"][key], "Invalid matched subset")
        matched += count
    total = trial["summary"]["passed"]
    require(not trial["errors"] and trial["summary"]["rows"] == 800 and
            len(trial["categories"]) == 4 and total == sum(g["passed"] for g in trial["categories"]),
            "Incomplete BFCL run")
    metrics = latest["distribution"]["metrics"]["fp8"]["pooled"]
    table.insert(4, f"| Cordite QAT, FP8 engrams | {scores[0]} | {scores[1]} | {matched}/200 | "
                    f"{total}/800 | {metrics['candidate_ppl']:.4f} | {metrics['mean_kl']:.5f} |")
    return "\n".join(table)


def engram_domains(data):
    study = data["engram_quality_2026_12_30"]["distribution"]
    table = ["| Domain | BF16 engram PPL | FP8 engram PPL | BF16 engram KL | FP8 engram KL |",
             "|---|---:|---:|---:|---:|"]
    for key, label in (("wiki", "WikiText"), ("c4", "C4"), ("python", "Python"),
                       ("tools", "Tool calls"), ("gsm8k", "GSM8K"), ("pooled", "Pooled")):
        a, b = (study["metrics"][mode][key] for mode in ("bf16", "fp8"))
        require(a["n"] == b["n"] == (102400 if key == "pooled" else 20480)
                and a["reference_ppl"] == b["reference_ppl"], "Inconsistent teacher-forced results")
        table.append(f"| {label} | {a['candidate_ppl']:.4f} | {b['candidate_ppl']:.4f} | "
                     f"{a['mean_kl']:.5f} | {b['mean_kl']:.5f} |")
    return "\n".join(table)


def ram_tables(data):
    runs = data["ram_speed_2026_12_30"]["profiles"]
    profiles = ("fp8", "bf32", "bf16")
    labels = ("FP8 32 GiB", "BF16 32 GiB", "BF16 16 GiB scenario")
    speed = ["| Workload | FP8 32 GiB | BF16 32 GiB | BF16 16 GiB scenario |",
             "|---|---:|---:|---:|"]
    storage = ["| Profile | Text pass | Median first token | Host miss rate | Mean storage read per request |",
               "|---|---|---:|---:|---:|"]
    samples = {}
    for tag, label in zip(profiles, labels):
        run = runs[tag]
        high = 12 if tag == "bf16" else 28
        ready = run["ready"]
        require((ready["high_gib"], ready["max_gib"], ready["swap"]) == (high, high + 1, 0)
                and ready["engram_format"] == ("fp8" if tag == "fp8" else "bf16")
                and ready["cache_mib"] == (high * 1024 - 1536), "Unexpected memory profile")
        require(not any(run["resources"]["events"][k] for k in ("oom", "oom_kill", "max")),
                "Memory limit event")
        rows = run["samples"]
        require(len(rows) == run["finish"]["requests"] == 63, "Incomplete RAM comparison")
        samples[tag] = {}
        for r in rows:
            require(r["requests"] == 1 and not r["errors"] and r["mtp_rounds"] > 0 and
                    r["generated"] > 1 and r["prefill"] > 0 and r["decode"] > 0, "Invalid request")
            key = (r["kind"], r["task"], r["prompt"], r["repetition"])
            require(key not in samples[tag], "Duplicate RAM trial")
            samples[tag][key] = r
        for kind in ("fresh", "repeat"):
            group = [r for r in rows if r["kind"] == kind]
            hits = sum(r["engram_host_hits"] for r in group)
            misses = sum(r["engram_host_misses"] for r in group)
            rate = f"{misses / (hits + misses):.2%}" if hits + misses else "—"
            reads = sum(r["read_bytes"] for r in group) / (len(group) * 2**20)
            ttft = median(r["ttft"] for r in group)
            storage.append(f"| {label} | {kind.title()} | {ttft:.3f} s | {rate} | {reads:,.1f} MiB |")
    require(samples["fp8"].keys() == samples["bf32"].keys() == samples["bf16"].keys(),
            "Different prompt sets")
    for key, a in samples["bf32"].items():
        b = samples["bf16"][key]
        require(all(a[k] == b[k] for k in ("digest", "generated", "mtp_rounds",
                                            "mtp_proposed_tokens", "mtp_accepted_tokens")),
                "BF16 paired responses or MTP counts differ")
    for prompt, label in (("fresh", "Fresh text"), ("repeat", "Repeated text"),
                          (1024, "1,024"), (8192, "8,192"), (16384, "16,384"),
                          (65536, "65,536"), (261120, "261,120")):
        values = []
        for tag in profiles:
            group = [r for (kind, task, n, rep), r in samples[tag].items()
                     if (n if kind == "context" else kind) == prompt]
            require(len(group) == 9, "Expected nine samples in each group")
            prefill = median(r["prefill"] for r in group)
            tokens = sum(r["generated"] - 1 for r in group)
            seconds = sum((r["generated"] - 1) / r["decode"] for r in group)
            values.append(f"{prefill:,.0f} / {tokens / seconds:.1f}")
        speed.append(f"| {label} | " + " | ".join(values) + " |")
    return "\n".join(speed), "\n".join(storage)


def read_trial(trial, mode, budget, control):
    high, mib = {16: (12, 10752), 32: (28, 27136)}[budget]
    ready = trial["ready"]
    require((ready["high_gib"], ready["max_gib"], ready["swap"], ready["cache_mib"],
             ready["engram_format"], ready["engram_hot_mib"]) ==
            (high, high + 1, 0, mib, "bf16", 186 if mode == "gpu" else 0),
            "Wrong BF16 memory budget")
    require(not trial["offline"]["resident_bytes"] and trial["finish"]["requests"] == 30 and
            not any(trial["resources"]["events"][k] for k in ("max", "oom", "oom_kill")),
            "Invalid BF16 run conditions")
    active = mode not in ("legacy", "gpu", "compressed")
    io = trial["fresh"]
    require(io["uring"] == io["reads"] and bool(io["reads"]) == active and
            ready["engram_hot_sharded"] == (mode == "gpu"), "Wrong BF16 read path")
    samples = trial["samples"]
    require([r["kind"] for r in samples] == ["fresh"] * 9 + ["repeat"] * 9 + ["context"] * 9,
            "Missing BF16 timing samples")
    matches = 0
    for r, ref in zip(samples, control):
        require(all(r[k] == ref[k] for k in ("prompt", "task", "repetition", "kind")) and
                r["requests"] == 1 and not r["errors"] and 0 < r["ttft"] <= r["seconds"] and
                r["generated"] > 1 and r["decode"] > 0 and r["mtp_rounds"] > 0,
                "Unpaired or invalid BF16 response")
        if mode in ("direct", "batch", "split", "legacy"):
            require(all(r[k] == ref[k] for k in ("engram_host_hits", "engram_host_misses")),
                    "BF16 cache behavior changed")
        matches += all(r[k] == ref[k] for k in ("digest", "generated", "mtp_rounds",
                                               "mtp_accepted_tokens", "mtp_proposed_tokens"))
    require(matches == trial["exact"] and (mode == "ramp" or matches == 27),
            "Unexpected change to BF16 outputs")
    prefix = trial["prefix_checks"]
    require([r["size"] for r in prefix] == [8192, 8192, 16384] and
            [r["reused"] for r in prefix] == [0, 8192, 4096 if mode == "ramp" else 0] and
            all(any(r["size"] == s["prompt"] and s["task"] == "writing" and
                    r["digest"] == s["digest"] for s in samples) for r in prefix),
            "Unexpected prefix reuse or output")
    fresh = samples[:9]
    ttft = median(r["ttft"] for r in fresh)
    repeat = median(r["ttft"] for r in samples[9:18])
    reads = sum(r["read_bytes"] for r in fresh) / len(fresh) / 2**20
    prefill = median(r["prefill"] for r in fresh)
    decode = sum(r["generated"] - 1 for r in fresh) / sum((r["generated"] - 1) / r["decode"] for r in fresh)
    return ttft, reads, prefill, decode, repeat, matches


def engram_reads(data):
    study = data["bf16_prefill_reads_2026_12_30"]
    runs = study["trials"]
    modes = dict(legacy="Standard", batch="Buffered batch", direct="Direct batch",
                 protect="Direct + protection + hints", ramp="Direct + smaller graphs",
                 gpu="Standard + GPU rows")
    table = ["| GiB | BF16 loader | Fresh TTFT | Read MiB/request | Fresh prefill | Fresh decode | Repeat TTFT | Matches / 27 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    require(len(runs) == 11 and sorted(study["test_order"]) == sorted(runs), "Incomplete BF16 trials")
    for budget in (16, 32):
        control = runs[f"legacy{budget}"]["samples"]
        for mode, label in modes.items():
            if mode == "gpu" and budget == 32:
                continue
            trial = runs[f"{mode}{budget}"]
            ttft, reads, prefill, decode, repeat, matches = read_trial(trial, mode, budget, control)
            score = "reference" if mode == "legacy" else str(matches)
            table.append(f"| {budget} | {label} | {ttft:.3f} s | {reads:.1f} | {prefill:,.0f} | "
                         f"{decode:.1f} | {repeat:.3f} s | {score} |")
    return "\n".join(table)


def drive_comparison(data):
    study = data["bf16_second_drive_2026_12_30"]
    runs = study["trials"]
    require(study["binary_sha256"] == data["bf16_prefill_reads_2026_12_30"]["binary_sha256"] and
            len(runs) == 5 and sorted(study["test_order"]) == sorted(runs), "Wrong second-drive trials")
    names = {"legacy": "Combined, standard", "direct": "Combined, direct", "split": "Second drive, direct"}
    table = ["| GiB | BF16 source and reader | Ready | Fresh TTFT | Fresh prefill | Fresh decode | Read MiB/request | Repeat TTFT |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for budget in (16, 32):
        control = runs[f"direct{budget}"]["samples"]
        for mode, name in names.items():
            if mode == "legacy" and budget == 16:
                continue
            trial = runs[f"{mode}{budget}"]
            ttft, reads, prefill, decode, repeat, _ = read_trial(trial, mode, budget, control)
            table.append(f"| {budget} | {name} | {trial['ready']['seconds']:.1f} s | {ttft:.3f} s | "
                         f"{prefill:,.0f} | {decode:.1f} | {reads:.1f} | {repeat:.3f} s |")
    return "\n".join(table)


def prompt_staging(data):
    study = data["bf16_prompt_staging_2026_12_30"]
    runs = study["trials"]
    require(len(runs) == 8 and sorted(study["test_order"]) == sorted(runs), "Missing staging trial")
    table = ["| GiB | Read depth | Staging | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill |",
             "|---:|---:|---|---:|---:|---:|---:|---:|"]
    for budget in (16, 32):
        ref = runs[f"control{budget}"]["samples"]
        for mode, depth, active in (("control", 256, False), ("stage", 256, True),
                                    ("deep", 1024, False), ("wide", 1024, True)):
            trial = runs[f"{mode}{budget}"]
            ttft, _, prefill, decode, repeat, _ = read_trial(trial, "direct", budget, ref)
            for key in ("staged_tokens", "reused_rows"):
                value = trial["fresh"][key]
                require((value > 0) == active and trial["repeat"][key] == 2 * value,
                        "Unexpected prompt staging counters")
            warm = median(r["prefill"] for r in trial["samples"][9:18])
            table.append(f"| {budget} | {depth:,} | {'On' if active else 'Off'} | {ttft:.3f} s | "
                         f"{prefill:,.0f} | {decode:.1f} | {repeat:.3f} s | {warm:,.0f} |")
    return "\n".join(table)


def continuous_reads(data):
    study = data["bf16_continuous_reads_2026_12_30"]
    runs = study["trials"]
    require(len(runs) == 6 and sorted(study["test_order"]) == sorted(runs), "Missing read trial")
    table = ["| GiB | Reader | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Early rows |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for budget in (16, 32):
        ref = runs[f"control{budget}"]["samples"]
        for name, label in (("control", "Direct batches"), ("stream", "Continuous"),
                            ("early", "Continuous + early prefetch")):
            trial = runs[f"{name}{budget}"]
            ttft, _, prefill, decode, repeat, _ = read_trial(trial, "direct", budget, ref)
            io = trial["fresh"]
            require(io["staged_tokens"] == sum(r["prompt"] // 32 * 32 for r in ref[:9]) and
                    io["reused_rows"] > 0 and (io["early_rows"] > 0) == (name == "early"),
                    "Unexpected early read or staging path")
            require(trial["repeat"]["reads"] == io["reads"] and
                    trial["repeat"]["early_rows"] == io["early_rows"], "Unexpected repeat reads")
            table.append(f"| {budget} | {label} | {ttft:.3f} s | {prefill:,.0f} | {decode:.1f} | "
                         f"{repeat:.3f} s | {io['early_rows']:,} |")
    return "\n".join(table)


def lossless_cache(data):
    study = data["bf16_lossless_2026_12_30"]
    runs = study["trials"]
    require(study["test_order"] == ["control32", "compressed32"], "Missing compression trial")
    scan = study["scan"]
    require(scan["rows"] == 160003584 and len(scan["exceptions"]) == 128 and
            sum(scan["exceptions"]) == 213000 and
            scan["rows"] * 176 + sum(scan["exceptions"]) * 256 == scan["bytes"] == 28215158784,
            "Unexpected lossless cache payload")
    table = ["| BF16 cache | Ready | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill | Repeat decode |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    control = runs["control32"]["samples"]
    for key, mode, label in (("control32", "direct", "Partial"), ("compressed32", "compressed", "Lossless")):
        trial = runs[key]
        ttft, _, prefill, decode, repeat, _ = read_trial(trial, mode, 32, control)
        full = mode == "compressed"
        ready = trial["ready"]
        require(ready["engram_compressed_bytes"] == (scan["bytes"] if full else 0) and
                ready["engram_host_capacity_rows"] == (scan["rows"] if full else 27136 * 4096) and
                trial["fresh"]["staged_tokens"] > 0 and (trial["fresh"]["early_rows"] == 0) == full and
                (sum(r["engram_host_misses"] for r in trial["samples"]) == 0) == full and
                trial["repeat"]["reads"] == trial["fresh"]["reads"],
                "Unexpected compressed cache execution")
        warm = trial["samples"][9:18]
        pp = median(r["prefill"] for r in warm)
        dp = sum(r["generated"] - 1 for r in warm) / sum((r["generated"] - 1) / r["decode"] for r in warm)
        table.append(f"| {label} | {ready['seconds']:.1f} s | {ttft:.3f} s | {prefill:,.0f} | "
                     f"{decode:.1f} | {repeat:.3f} s | {pp:,.0f} | {dp:.1f} |")
    return "\n".join(table)


def compression_parity(data):
    study = data["cpu_compression_parity_2026_12_31"]
    scan = data["bf16_lossless_2026_12_30"]["scan"]
    raw, packed = study["record"], study["compare"]
    require(raw["host_rows"] == 27136 * 4096 and raw["compressed_bytes"] == 0 and
            packed["host_rows"] == scan["rows"] and packed["compressed_bytes"] == scan["bytes"] and
            raw["misses"] > packed["misses"] == 0 and min(raw["hits"], packed["hits"]) > 0,
            "Wrong cache setup for compression parity")
    require(study["vocabulary"] == 248320 and study["equal_vectors"] == dict(
        prefill=1, draft=1, verify=5, continuation=9 * 32, concurrent=8 * 32, million=8),
        "Incomplete logit comparison")
    require(study["equal_requests"] == 31 and study["images"] == 2 and study["tools"] == 3 and
            study["prefix_hits"] == 1 and study["cached_tokens"] > 0 and
            study["effort"] == "xhigh" and study["seed"] == 42 and study["rounds"] > 0 and
            study["proposed"] >= study["accepted"] > 0 and study["generated"] > 0,
            "Incomplete chat comparison")
    require(math.isfinite(raw["continuation_ppl"]) and
            raw["continuation_ppl"] == packed["continuation_ppl"] >= 1, "Continuation perplexity changed")
    table = ["| BF16 cache | Resident rows | Host misses | Continuation perplexity |",
             "|---|---:|---:|---:|"]
    for mode, trial in (("Partial", raw), ("Lossless", packed)):
        table.append(f"| {mode} | {trial['host_rows']:,} | {trial['misses']:,} | {trial['continuation_ppl']:.8f} |")
    return "\n".join(table)


def gpu_lookup(data):
    study = data["bf16_gpu_lookup_2026_12_30"]
    modes = [0, 1, 2, 3]
    order = modes + modes[::-1]
    rows, logits = study["rows"], study["logits"]
    require([r["mode"] for r in rows] == modes and
            all(r["rows_per_rank"] == 32768 and r["exceptions"] == rows[0]["exceptions"] > 0
                for r in rows), "Incomplete GPU row comparison")
    require([(r["mode"], r["replay"]) for r in logits] == [(m, k) for m in modes for k in range(2)]
            and all(r["vectors"] == 46 and r["vocabulary"] == 248320 for r in logits),
            "Incomplete logit comparison")
    require(study["mapped_host_bytes"] + study["raw_per_gpu_bytes"] == study["engram_compressed_bytes"]
            == data["bf16_lossless_2026_12_30"]["scan"]["bytes"], "Unexpected mapped table payload")
    samples = study["samples"]
    require(len(samples) == 216 and [r["mode"] for r in study["cache"]] == order and
            [r["mode"] for r in study["cache_checks"]] == modes, "Incomplete lookup comparison")
    for i, r in enumerate(samples):
        j = i % 27
        require((r["mode"], r["pass"], r["case"]) == (order[i // 27], i // 108, j)
                and r["kind"] == ("fresh", "repeat", "context")[j // 9]
                and all(r[k] == samples[j][k] for k in
                        ("task", "prompt", "generated", "stop", "rounds", "accepted", "proposed"))
                and r["generated"] > 1 and all(math.isfinite(r[k]) and r[k] > 0 for k in
                                               ("prefill", "decode", "ttft")), "Unmatched lookup request")
    for r in study["cache_checks"] + study["cache"]:
        for key in ("slots", "hits", "misses"):
            require(r[key] > 0 if r["mode"] == 3 else r[key] == 0, "Unexpected GPU cache counters")
    hot = [r for r in study["cache"] if r["mode"] == 3]
    require(all(r["slots"] == 822400 for r in hot) and sum(r["hits"] for r in hot) == 3066042 and
            sum(r["hits"] + r["misses"] for r in hot) == 9762400, "Unexpected hot row hit rate")
    table = ["| Lookup | Fresh TTFT by pass | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill | Repeat decode |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, label in enumerate(("CPU unpack", "CPU gather + GPU unpack", "GPU mapped", "GPU mapped + VRAM")):
        by_pass = [median(r["ttft"] for r in samples if r["mode"] == mode and r["kind"] == "fresh"
                          and r["pass"] == k) for k in range(2)]
        line = f"| {label} | {by_pass[0]:.3f} / {by_pass[1]:.3f} s |"
        for kind in ("fresh", "repeat"):
            group = [r for r in samples if r["mode"] == mode and r["kind"] == kind]
            ttft = median(r["ttft"] for r in group)
            pp = median(r["prefill"] for r in group)
            dp = sum(r["generated"] - 1 for r in group) / sum((r["generated"] - 1) / r["decode"] for r in group)
            line += f" {ttft:.3f} s | {pp:,.0f} | {dp:.1f} |"
        table.append(line)
    return "\n".join(table)


def warp_tables(data):
    study = data["warp_unpack_2026_12_30"]
    runs = study["runs"]
    scan = data["bf16_lossless_2026_12_30"]["scan"]
    require(len(runs) == 3 and scan["bytes"] + scan["rows"] == study["bound_bytes"] <= 27136 << 20,
            "Unexpected split row budget")
    keys = {(m, r, k) for m in range(6) for r in (0, 1) for k in (0, 1)}
    for run in runs:
        for source, modes in (("stress", 8), ("device", 8), ("mapped", 11)):
            test = run[source]
            counts = test["counts"]
            expected = (20326, 196926, 7311) if source == "stress" else (182, 7592, 10)
            require((counts["overflow"], counts["literals"], counts["spills"]) == expected
                    and test["exact_modes"] == modes, "Missing exact row checks")
            times = test["microseconds"]
            require(len(times) == (0 if source == "stress" else 4) and
                    all(len(t) == modes and all(math.isfinite(v) and v > 0 for v in t)
                        for t in times.values()), "Invalid CUDA timings")
        trace = run["trace"]
        require(len(trace) == 24 and {(r["mode"], r["rank"], r["repeat"]) for r in trace} == keys and
                all(r["samples"] == 27 and 0 <= r["hits"] <= 27 * 12096 * 8 and
                    0 <= r["single_hits"] <= 27 * 192 * 8 and r["prefill_us"] > 0 and r["single_us"] > 0
                    for r in trace), "Invalid GPU cache replay")
    first = ["| Source and lookup | Decoder | 1 token | 5 tokens | 2,048 tokens | 8,192 tokens |",
             "|---|---|---:|---:|---:|---:|"]
    for source, label, modes in (("device", "VRAM", (0, 1, 2)), ("mapped", "Mapped RAM", (0, 1, 2)),
                                 ("mapped", "Upload then unpack", (8, 9, 10)),
                                 ("mapped", "Mapped RAM with hash", (3, 4, 6, 7))):
        for m in modes:
            times = [median(x[source]["microseconds"][n][m] for x in runs)
                     for n in ("16", "80", "32768", "131072")]
            title = ("Serial", "Parallel", "BF16 copy", "Serial", "Parallel", "BF16 copy",
                     "Parallel + reciprocal", "BF16 copy + reciprocal", "Serial", "Parallel", "BF16 copy")[m]
            first.append(f"| {label} | {title} | " + " | ".join(f"{t:,.3f}" for t in times) + " |")
    second = ["| VRAM policy | Fresh hit % | Fresh bulk µs | Repeat hit % | Repeat bulk µs | Fresh single µs |",
              "|---|---:|---:|---:|---:|---:|"]
    for m, name in enumerate(("Bypass", "Expanded", "Packed", "Packed 32-way", "32-way bulk only",
                              "32-way bulk only, 64 MiB")):
        cols = []
        for field, repeat in (("hits", 0), ("prefill_us", 0), ("hits", 1), ("prefill_us", 1), ("single_us", 0)):
            pair = []
            for rank in (0, 1):
                values = [r[field] for x in runs for r in x["trace"]
                          if (r["mode"], r["rank"], r["repeat"]) == (m, rank, repeat)]
                if field == "hits":
                    pair.append(f"{100 * sum(values) / (81 * 12096 * 8):.1f}")
                elif field == "single_us":
                    pair.append(f"{median(values):.3f}")
                else:
                    pair.append(f"{median(values):,.0f}")
            cols.append(" / ".join(pair))
        second.append(f"| {name} | " + " | ".join(cols) + " |")
    return "\n".join(first), "\n".join(second)


def grouped_table(data):
    runs = data["warp_unpack_2026_12_30"]["grouped"]["runs"]
    keys = {(m, r, k) for m in range(6) for r in (0, 1) for k in (0, 1)}
    require(len(runs) == 3, "Expected three grouped runs")
    for run in runs:
        require(len(run) == 24 and {(r["mode"], r["rank"], r["repeat"]) for r in run} == keys,
                "Incomplete grouping comparison")
        for r in run:
            require(r["samples"] == 27 and 0 <= r["hits"] <= 27 * 12096 * 8 - r["reused"]
                    and r["reused"] >= 0 and r["reused"] % 8 == 0 and r["single_hits"] == 0
                    and (r["mode"] != 2 or r["hits"] == 0) and (r["mode"] not in (0, 4) or r["reused"] == 0)
                    and 0 < r["prefill_us"] < math.inf and 0 < r["single_us"] < math.inf,
                    "Invalid grouping comparison")
    rows = ["| Cache per rank | Group duplicates | Fresh reads avoided % | Fresh µs | Repeat reads avoided % | Repeat µs |",
            "|---|---|---:|---:|---:|---:|"]
    for m, size in ((2, "None"), (3, "64 MiB"), (0, "102 MiB"), (1, "102 MiB"), (4, "160 MiB"), (5, "160 MiB")):
        columns = [size, "No" if m in (0, 4) else "Yes"]
        for repeat in (0, 1):
            rates, times = [], []
            for rank in (0, 1):
                group = [r for run in runs for r in run if (r["mode"], r["rank"], r["repeat"]) == (m, rank, repeat)]
                avoided = sum(r["hits"] + r["reused"] for r in group)
                rates.append(f"{100 * avoided / (81 * 12096 * 8):.1f}")
                times.append(f"{median(r['prefill_us'] for r in group):,.1f}")
            columns.extend((" / ".join(rates), " / ".join(times)))
        rows.append("| " + " | ".join(columns) + " |")
    return "\n".join(rows)


def parallel_table(data):
    study = data["parallel_lookup_2026_12_30"]
    modes = [0, 2, 4, 5, 6]
    order = [0, 2, 2, 0, 4, 5, 6, 6, 5, 4]
    passes = [0, 0, 1, 1, 0, 0, 0, 1, 1, 1]
    require(study["converted"]["bytes"] == data["warp_unpack_2026_12_30"]["bound_bytes"]
            and study["converted"]["rows"] == 160003584 and study["converted"]["seconds"] > 0,
            "Incomplete full-table conversion")
    require([r["mode"] for r in study["rows"]] == modes and
            all(r["rows_per_rank"] == 32768 and r["exceptions"] > 0 for r in study["rows"]),
            "Missing full-domain row checks")
    require([(r["mode"], r["replay"], r["vectors"], r["vocabulary"]) for r in study["logits"]]
            == [(m, k, 46, 248320) for m in modes for k in (0, 1)], "Missing full logit checks")
    cache = study["cache"]
    require([r["mode"] for r in cache if r["check"]] == modes and
            [r["mode"] for r in cache if not r["check"]] == order, "Missing parallel cache counters")
    for r in cache:
        require(all(r[k] > 0 if r["mode"] >= 5 else r[k] == 0 for k in ("slots", "hits", "misses"))
                and (r["reused"] > 0 if r["mode"] == 6 else r["reused"] == 0), "Unexpected cache path")
    base, samples = study["installed"], study["samples"]
    require(len(base) == 27 and len(samples) == 270, "Incomplete parallel comparison")
    for i, r in enumerate(samples):
        j = i % 27
        b = base[j]
        require((r["mode"], r["pass"], r["case"]) == (order[i // 27], passes[i // 27], j)
                and b["errors"] == 0 and b["requests"] == 1 and r["reference_match"]
                and r["kind"] == ("fresh", "repeat", "context")[j // 9] and r["generated"] > 1
                and all(r[k] == b[k] for k in ("task", "kind", "prompt", "generated"))
                and (r["rounds"], r["accepted"], r["proposed"]) ==
                (b["mtp_rounds"], b["mtp_accepted_tokens"], b["mtp_proposed_tokens"])
                and r["stop"] == samples[j]["stop"]
                and all(0 < x[k] < math.inf for x in (b, r) for k in ("prefill", "decode", "ttft")),
                "Unmatched parallel request")
    table = ["| Lookup | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill | Repeat decode |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    labels = ("Partial cache, HTTP", "CPU unpack", "Serial GPU", "Parallel GPU", "Parallel + cache",
              "Parallel + cache + grouping")
    for m, label in zip([-1] + modes, labels):
        rows = base if m < 0 else [r for r in samples if r["mode"] == m]
        line = f"| {label} |"
        for kind in ("fresh", "repeat"):
            group = [r for r in rows if r["kind"] == kind]
            ttft = median(r["ttft"] for r in group)
            pp = median(r["prefill"] for r in group)
            dp = sum(r["generated"] - 1 for r in group) / sum((r["generated"] - 1) / r["decode"] for r in group)
            line += f" {ttft:.3f} s | {pp:,.0f} | {dp:.1f} |"
        table.append(line)
    return "\n".join(table)


def replay_rows(data):
    """Return just the synthetic reference fields consumed by tests/live_accuracy.py."""
    reference = []
    for row in data["context_decode_2026_12_29"]["context_http"]:
        require(re.fullmatch("[0-9a-f]{64}", row["digest"]), "Missing message digest")
        if row["prompt"] <= 16384:
            reference.append(dict(stage="context_sample", prompt=row["prompt"], task=row["task"],
                                  generated=row["generated"], digest=row["digest"], mtp_rounds=row["rounds"],
                                  mtp_proposed_tokens=row["proposed"], mtp_accepted_tokens=row["accepted"]))
    require(len(reference) == 9, "Missing live replay cases")
    return reference


def concurrency_tables(data):
    run = data["adaptive_concurrency_2026_12_31"]
    require(run["profile"] == data["adaptive_bf16_2026_12_31"]["profile"], "Different serving profiles")
    for key, wanted in (("eight", 88), ("widths", 108)):
        rows = run[key]["rows"]
        log = run[key]["journal"]
        require(log["finished"] == log["prefix_bypasses"] == sum(r["requests"] for r in rows) == wanted
                and log["prefilled"] == sum(r["prefill_tokens"] for r in rows)
                and log["decoded"] == sum(r["decode_tokens"] for r in rows)
                and log["peak_active"] == (8 if key == "eight" else 0) and all(log[k] == 0 for k in (
                    "cached", "peak_queued", "peak_paused", "cancelled", "errors")), "Unexpected traffic")
        for r in rows:
            n = r["requests"]
            require(n == r["prefix_cache_bypasses"] == r["finished_requests"]
                    and not any(r[k] for k in ("rejected", "cancelled", "errors")), "Invalid burst")
            if r["stage"] == "warmup":
                require(key == "eight" and n == 1 and r["decode_tokens"] == 95, "Invalid warmup")
                continue
            require(0 < r["common_tokens"] <= r["decode_tokens"] == r["output"] - n
                    and 0 < r["common_seconds"] <= r["wall"] and math.isfinite(r["wall"]),
                    "Invalid timing or output")
            if key == "eight":
                require(n == 8 and r["output"] == 3072, "Unexpected eight-way load")
            else:
                require(1 <= n <= 8 and r["output"] == n * 256 and r["prefill_tokens"] == n * 28
                        and (n > 2 or r["mtp_rounds"] > 0), "Unexpected width sweep")

    def rates(rows):
        common = sum(r["common_tokens"] for r in rows) / sum(r["common_seconds"] for r in rows)
        wall = sum(r["output"] for r in rows) / sum(r["wall"] for r in rows)
        return common, wall

    timed = [r for r in run["eight"]["rows"] if r["stage"] == "sample"]
    require(len(timed) == 9, "Expected nine bursts")
    eight = ["| Workload | Peak decode | Median decode | Pooled decode | Pooled end to end | MTP rounds |",
             "|---|---:|---:|---:|---:|---:|"]
    for task in ("writing", "mixed", "code", "all"):
        rows = [r for r in timed if task == "all" or r["task"] == task]
        if task != "all":
            require(sorted(r["trial"] for r in rows) == [1, 2, 3], "Missing burst")
        common, wall = rates(rows)
        samples = [r["common_tokens"] / r["common_seconds"] for r in rows]
        eight.append(f"| {task.title()} | {max(samples):.1f} | {median(samples):.1f} | {common:.1f} | "
                     f"{wall:.1f} | {sum(r['mtp_rounds'] for r in rows):,} |")
    claims = (f"{max(samples):.1f} output tokens/s", f"{common:.1f} tokens/s", f"{wall:.1f} tokens/s")
    widths = ["| Clients | Pooled decode | Pooled end to end | MTP rounds by trial |",
              "|---:|---:|---:|---:|"]
    for n in range(1, 9):
        rows = [r for r in run["widths"]["rows"] if r["requests"] == n]
        require([r["trial"] for r in rows] == [1, 2, 3], "Missing width")
        common, wall = rates(rows)
        rounds = " / ".join(str(r["mtp_rounds"]) for r in rows)
        widths.append(f"| {n} | {common:.1f} | {wall:.1f} | {rounds} |")
    return "\n".join(eight), "\n".join(widths), claims


def draft_tables(data):
    trials = data["draft_trials_2026_12_31"]
    policies = {"full": "Full", "small": "70K", "wide": "103K", "prompt": "Prompt only", "adaptive": "Adaptive"}
    modes = ("Direct", "xhigh")

    def pooled(rows, key):
        return sum(r["generated"] - 1 for r in rows) / sum(r["seconds"][key] for r in rows)

    for name, count, seeds in (("coverage", 48, [73, 97, 139]), ("fixed_draws", 12, [127]),
                               ("longer", 16, [211, 271])):
        rows = trials[name]
        keys = set(policies) if name == "coverage" else set(policies) - {"prompt"}
        tasks = {r["task"] for r in rows}
        require(len(rows) == count == len(tasks) * len(modes) * len(seeds)
                and {(r["task"], r["mode"], r["seed"]) for r in rows}
                == {(t, m, s) for t in tasks for m in modes for s in seeds}, "Incomplete draft sweep")
        for r in rows:
            expected = 1024 if name == "longer" and r["prompt"] == 1024 else 384
            require(set(r["seconds"]) == keys and all(0 < v < math.inf for v in r["seconds"].values())
                    and r["generated"] == (512 if name == "fixed_draws" else expected)
                    and set(r["same"]) <= keys - {"full"}, "Invalid draft timing")
            if name == "fixed_draws":
                require(set(r["same"]) == keys - {"full"}, "Fixed draw changed")

    rows = trials["coverage"]
    sweep = ["| Draft policy | Direct | xhigh | Pooled | Same ID hash as full |", "|---|---:|---:|---:|---:|"]
    for key, label in policies.items():
        rates = [pooled([r for r in rows if r["mode"] == mode], key) for mode in modes]
        same = sum(key == "full" or key in r["same"] for r in rows)
        sweep.append(f"| {label} | {rates[0]:.1f} | {rates[1]:.1f} | {pooled(rows, key):.1f} | {same}/48 |")

    longer = ["| Task | Mode | Full | 70K | 103K | Adaptive |", "|---|---|---:|---:|---:|---:|"]
    for task, label in (("switch", "Language switch"), ("cn", "Chinese"), ("code", "Python at 100K"),
                        ("writing", "Story at 100K")):
        for mode in modes:
            rows = [r for r in trials["longer"] if r["task"] == task and r["mode"] == mode]
            require(len(rows) == 2 and all(r["prompt"] == (100352 if task in ("code", "writing") else 1024)
                                           for r in rows), "Review long draft cases")
            rates = " | ".join(f"{pooled(rows, k):.1f}" for k in ("full", "small", "wide", "adaptive"))
            longer.append(f"| {label} | {mode} | {rates} |")

    integrated = ["| Task | Mode | CPU presence, full draft (tok/s) | GPU presence with full draft | GPU presence with adaptive draft |",
                  "|---|---|---:|---:|---:|"]
    for mode in modes:
        for task, label in (("code", "Python LRU"), ("writing", "English story")):
            rows = [r for r in trials["integrated"] if r["task"] == task
                    and r["mode"] == ("off" if mode == "Direct" else mode)]
            require(sorted(r["seed"] for r in rows) == [53, 54, 55], "Review integrated trials")
            rates = " | ".join(f"{len(rows) / sum(1 / r[k] for r in rows):.1f}"
                               for k in ("original", "full", "adaptive"))
            integrated.append(f"| {label} | {mode} | {rates} |")
    return ["\n".join(table) for table in (sweep, longer, integrated)]


def projection_table(data):
    live = data["adaptive_bf16_2026_12_31"]
    bursts = data["adaptive_concurrency_2026_12_31"]
    sustained = data["adaptive_sustained_2026_12_31"]
    table = ["| Run | Requests | MTP rounds | 70K projections | 103K projections | Full projections |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, calls, rows in (
        ("Context sweep", live["mtp"]["context"], live["context"]),
        ("Long xhigh", live["mtp"]["answers"], live["answers"]),
        ("Long direct", live["mtp"]["direct"], live["direct"]),
        ("Eight clients with warmup", bursts["eight"]["mtp"], bursts["eight"]["rows"]),
        ("Width sweep", bursts["widths"]["mtp"], bursts["widths"]["rows"]),
        ("Sustained with warmup", sustained["mtp"], None),
    ):
        counts = [calls[k] for k in ("draft_70k", "draft_103k", "draft_full")]
        require(calls["copy_rounds"] == 0 and min(counts) >= 0
                and calls["rounds"] <= sum(counts) <= 4 * calls["rounds"], "Review draft projections")
        if rows is None:
            requests = sustained["journal"]["finished"]
        else:
            requests = sum(r.get("requests", 1) for r in rows)
            require(calls["rounds"] == sum(r["mtp_rounds"] for r in rows), "Check MTP totals")
            if "mtp_proposed_tokens" in rows[0]:
                require(sum(counts) == sum(r["mtp_proposed_tokens"] for r in rows), "Check proposal totals")
        table.append(f"| {name} | {requests} | {calls['rounds']:,} | "
                     f"{counts[0]:,} | {counts[1]:,} | {counts[2]:,} |")
    return "\n".join(table)


def sustained_table(data):
    run = data["adaptive_sustained_2026_12_31"]
    rows = run["rows"]
    log = run["journal"]
    require(run["profile"] == data["adaptive_bf16_2026_12_31"]["profile"]
            and run["output"] == 2048 and run["skip"] == 128 and len(rows) == 6
            and log["finished"] == 49 and log["decoded"] == 95 + 48 * 2047
            and log["peak_active"] == 1 and all(log[k] == 0 for k in (
                "cached", "peak_queued", "peak_paused", "cancelled", "errors")),
            "Review sustained workload or traffic")
    table = ["| Pass | Writing tokens/s | Code tokens/s | Median TTFT writing / code | p95 gap writing / code |",
             "|---|---:|---:|---:|---:|"]
    for i in range(3):
        w, c = rows[2*i:2*i+2]
        require(w["suite"] == c["suite"] == i+1 and (w["kind"], c["kind"]) == ("writing", "code")
                and all(0 < r[k] < math.inf for r in (w, c)
                        for k in ("tps", "median_ttft_s", "p50_gap_ms", "p95_gap_ms")), "Bad sustained pass")
        table.append(f"| {i+1} | {w['tps']:.2f} | {c['tps']:.2f} | "
                     f"{1000*w['median_ttft_s']:.0f} / {1000*c['median_ttft_s']:.0f} ms | "
                     f"{w['p95_gap_ms']:.2f} / {c['p95_gap_ms']:.2f} ms |")
    writing, code = (median(r["tps"] for r in rows if r["kind"] == k) for k in ("writing", "code"))
    require(run["medians"] == {"writing": writing, "code": code}, "Wrong sustained medians")
    table.append(f"| Median rate | **{writing:.2f}** | **{code:.2f}** | | |")
    return "\n".join(table)


def default_comparison(data):
    def rates(prefix):
        run = data[prefix + "_bf16_2026_12_31"]
        concurrency = data[prefix + "_concurrency_2026_12_31"]

        result = {}
        for key, mode in (("direct", "Direct"), ("answers", "xhigh")):
            for task in ("writing", "code"):
                rows = [r for r in run[key] if r["task"] == task]
                result[f"{mode} {task}, 4,096 cap"] = pooled_decode(rows)
        for n in (1024, 8192, 16384, 65536, 261120):
            result[f"xhigh mix, {n:,} input"] = pooled_decode([r for r in run["context"] if r["prompt"] == n])
        bursts = [r for r in concurrency["eight"]["rows"] if r["stage"] == "sample"]
        result["Eight clients, common decode"] = (sum(r["common_tokens"] for r in bursts)
                                                  / sum(r["common_seconds"] for r in bursts))
        result["Eight clients, end to end"] = sum(r["output"] for r in bursts) / sum(r["wall"] for r in bursts)
        return result

    before, after = rates("live"), rates("adaptive")
    table = ["| Workload | Control tok/s | Adaptive profile tok/s | Change |", "|---|---:|---:|---:|"]
    for label, rate in before.items():
        table.append(f"| {label} | {rate:.1f} | {after[label]:.1f} | {after[label]/rate-1:+.1%} |")
    return "\n".join(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true", help="Print JSON for tests/live_accuracy.py --reference")
    mode.add_argument("--bf16-reference", action="store_true", help="Print the adaptive compressed BF16 replay cases")
    mode.add_argument("--check", action="store_true", help="Fail if the published tables differ")
    args = parser.parse_args()
    data = json.loads((ROOT / "docs/3090-nvlink.json").read_text())
    headline, paired, prefill = serving(data)
    reference = replay_rows(data)
    (live, detail, longer, peaks), bf16_reference = live_serving(data)
    if args.reference or args.bf16_reference:
        print(json.dumps(bf16_reference if args.bf16_reference else reference, indent=2))
        return
    report = "docs/BENCHMARKS.md"
    rates, reads = ram_tables(data)
    kernel, trace = warp_tables(data)
    eight, widths, claims = concurrency_tables(data)
    sweep, long_drafts, integrated = draft_tables(data)
    for file, table in (("docs/RESEARCH.md", sweep), ("docs/RESEARCH.md", long_drafts),
                        ("docs/RESEARCH.md", integrated), (report, default_comparison(data)),
                        (report, projection_table(data)), (report, sustained_table(data)),
                        (report, eight), (report, widths), ("README.md", live), ("README.md", peaks), ("README.md", longer),
                        (report, detail), (report, headline), (report, comparison(data)), (report, diagnostics(data)),
                        (report, paired), (report, prefill), (report, engram_domains(data)),
                        (report, rates), (report, reads), (report, engram_reads(data)),
                        (report, drive_comparison(data)), (report, prompt_staging(data)),
                        (report, continuous_reads(data)), (report, lossless_cache(data)),
                        (report, compression_parity(data)), (report, gpu_lookup(data)),
                        ("docs/RESEARCH.md", kernel), ("docs/RESEARCH.md", trace),
                        ("docs/RESEARCH.md", grouped_table(data)), (report, parallel_table(data))):
        if args.check:
            require((ROOT / file).read_text().count(table) == 1, f"Review the benchmark table in {file}")
        else:
            print(table, end="\n\n")
    if args.check:
        readme = (ROOT / "README.md").read_text().split("## Quick start", 1)[0]
        rows = data["adaptive_bf16_2026_12_31"]["context"]
        longest = [r for r in rows if r["prompt"] == 261120]
        short = [r for r in rows if r["prompt"] == 1024]
        prefill_8k = median(r["prefill"] for r in rows if r["prompt"] == 8192)
        guide = (ROOT / "docs/PERFORMANCE.md").read_text()
        catalog = guide.split("## Optimization catalog", 1)[1].split("## Profile switches", 1)[0]
        count = catalog.count("\n- **")
        require(f"catalog groups {count} optimizations" in catalog
                and (ROOT / "README.md").read_text().count(f"{count} optimizations") == 2,
                "Review the optimization count")
        for claim in (*claims, f"{count} optimizations", f"{prefill_8k:,.0f} tokens/s median at 8K",
                      f"{pooled_decode(short):.1f} tokens/s pooled at 1K",
                      f"{max(r['prefill'] for r in rows):,.0f} tokens/s peak prefill",
                      f"{max(r['decode'] for r in rows):.1f} tokens/s peak decode",
                      f"pooled decode reached **{pooled_decode(longest):.1f} tokens/s"):
            require(claim in " ".join(readme.split()), "Review the README headline")
        print("Thirty-one benchmark tables and both serving profiles match the aggregate data.")


if __name__ == "__main__":
    main()
