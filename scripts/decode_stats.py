#!/usr/bin/env python3
"""Summarize a decode_profile Nsight Systems SQLite export offline."""

import argparse
import bisect
import json
import collections
from pathlib import Path
import re
import sqlite3


def summarize(db):
    rows = collections.defaultdict(list)
    for device, start, end, name, signature in db.execute("""
        SELECT k.deviceId, k.start, k.end, s.value, d.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS s ON s.id=k.shortName
        LEFT JOIN StringIds AS d ON d.id=k.demangledName
    """):
        if name == "grouped_expert" and signature:
            # The last template parameter selects gate/up or down. Keep
            # unfamiliar demangler formats under the original short name.
            direction = re.search(r",\s*(?:\(bool\))?(0|1|true|false)\s*>", signature)
            if direction:
                name = "grouped_down" if direction[1] in {"1", "true"} else "grouped_gate"
        rows[device].append((start, end, name))
    for activity in ("MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + activity
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            for device, start, end in db.execute(f"SELECT deviceId, start, end FROM {table}"):
                rows[device].append((start, end, activity))
    if len(rows) != 2:
        raise ValueError("Expected two GPUs. Check capture range and graph node tracing.")
    totals = collections.Counter()
    for device, events in sorted(rows.items()):
        events.sort()
        steps = sum(name == "local_top" for _, _, name in events)
        if steps != 4:
            raise ValueError(f"Expected four shortlist kernels on GPU {device}, got {steps}")
        start = frontier = events[0][0]
        total = busy = 0
        for a, b, name in events:
            busy += max(0, b - max(a, frontier))
            frontier = max(frontier, b)
            total += b - a
            totals[name] += (b - a) / (steps * len(rows) * 1e6)
        span = frontier - start
        print(f"GPU {device} ms/step", *(f"{key}={ns / (steps * 1e6):.3f}" for key, ns in
              [("span", span), ("sum", total), ("busy", busy),
               ("overlap", total - busy), ("gap", span - busy)]))
    print("Mean ms/step per GPU by activity (can overlap)")
    for name, ms in totals.most_common():
        print(f"{ms:8.4f}  {name}")


def busy_time(intervals):
    """Union duration. Overlapping CUDA operations count once."""
    busy = frontier = 0
    for a, b in sorted(intervals):
        busy += max(0, b - max(a, frontier))
        frontier = max(frontier, b)
    return busy


def category(name, grid, repair):
    if name in {"MEMCPY", "MEMSET"}:
        return "copies"
    if repair:
        return "draft_repair"
    if name in {"hc_down", "hc_up", "inject", "norm", "residual_norm"}:
        return "mixers"
    if name in {"delta", "conv", "gated_norm"}:
        return "recurrent"
    if name in {"router_shared", "route_shared"}:
        return "router_shared"
    if name in {"grouped_expert", "draft_expert", "swiglu", "collect_decode", "decode_mix", "combine"}:
        return "routed"
    if name in {"stage_index", "index_project", "score_blocks", "select_exact"} or (
            name == "dense" and grid == 80):
        return "index"
    if name in {"score_keys", "attend", "rope_kv"}:
        return "attention"
    if name == "project" or (name == "dense" and grid == 128):
        return "projections"
    if name == "planes_mv" and grid > 10000:
        return "vocab"
    return name


def stages(db):
    """Assign device intervals to non-overlapping synchronous NVTX calls."""
    ranges = db.execute("""
        SELECT start, end, COALESCE(text, s.value) AS label
        FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON s.id=n.textId
        WHERE label LIKE 'probe/%' AND end IS NOT NULL ORDER BY start
    """).fetchall()
    expected = {f"probe/{n}/{op}": count for n in (1024, 8192, 16384, 65536, 261120)
                for op, count in [("draft/1", 30)] + [(f"verify/{i}", 3) for i in range(2, 6)]}
    if collections.Counter(label for _, _, label in ranges) != expected:
        raise ValueError("Incomplete stage ranges. Check NVTX tracing and capture range.")
    starts = [a for a, _, _ in ranges]
    calls = [collections.defaultdict(list) for _ in ranges]

    def assign(device, a, b, name, grid=0):
        i = bisect.bisect_right(starts, a) - 1
        if i >= 0 and b <= ranges[i][1]:
            calls[i][device].append((a, b, name, grid))

    for event in db.execute("""
        SELECT deviceId, start, end, s.value, gridX
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS s ON s.id=k.shortName
    """):
        assign(*event)
    for activity in ("MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + activity
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            for event in db.execute(f"SELECT deviceId, start, end FROM {table}"):
                assign(*event, activity)
    totals = collections.defaultdict(collections.Counter)
    for (start, end, label), devices in zip(ranges, calls):
        if len(devices) != 2:
            raise ValueError(f"{label} needs both GPUs")
        row = totals[label]
        row["wall"] += end - start
        intervals = []
        summed = 0
        for device, events in sorted(devices.items()):
            local = [(a, b) for a, b, _, _ in events]
            intervals.extend(local)
            busy = busy_time(local)
            row[f"busy_{device}"] += busy
            summed += busy
            top = 0
            for a, b, name, grid in sorted(events):
                group = category(name, grid, top > 0)
                row[f"gpu{device}/{group}"] += b - a
                row[f"mean/{group}"] += (b - a) / 2
                row[f"kernel/{name}"] += (b - a) / 2
                top += name == "local_top"
            if top != 1:
                raise ValueError(f"{label} expected one shortlist on GPU {device}, got {top}")
        union = busy_time(intervals)
        span = max(b for _, b in intervals) - min(a for a, _ in intervals)
        row["span"] += span
        row["single_busy"] += 2 * union - summed
        row["both_busy"] += summed - union
        row["neither_busy"] += span - union
    return {label: {k: round(v / (expected[label] * 1e6), 6) for k, v in sorted(row.items())}
            for label, row in sorted(totals.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--stages", action="store_true", help="Analyze --trace-stages and print JSON in ms per call")
    args = parser.parse_args()
    path = args.trace.resolve(strict=True)
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        if args.stages:
            print(json.dumps(stages(db), indent=2))
        else:
            summarize(db)
    finally:
        db.close()
