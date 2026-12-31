"""Summarize the four logs from one check_warp_unpack experiment."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    lines = path.read_text().splitlines()
    if not lines[-1].startswith("complete free_MiB "):
        raise ValueError(f"Incomplete experiment in {path}")
    return [line.split() for line in lines if line != "ready"]


def kernel(path, source):
    lines = read(path)
    expected = "mapped" if source == "mapped" else "device"
    modes = 11 if source == "mapped" else 8
    if lines[0][:4] != ["source", expected, "rows", "131072"]:
        raise ValueError("Wrong row sample")
    counts = {key: int(value) for key, value in zip(lines[0][4::2], lines[0][5::2]) if key != "free_MiB"}
    exact = [r[1:] for r in lines if r[0] == "exact"]
    if exact != [[str(i), "131072"] for i in range(modes)]:
        raise ValueError("Incomplete row check")
    times = [r[1:] for r in lines if r[0] == "us"]
    sizes = [] if source == "stress" else [16, 80, 32768, 131072]
    if len(times) != len(sizes) * 13 * modes:
        raise ValueError("Incomplete timing grid")
    result = {}
    for n in sizes:
        medians = []
        for m in range(modes):
            group = [(int(i), float(t)) for a, b, i, t in times if int(a) == m and int(b) == n]
            if [i for i, _ in group] != list(range(13)) or not all(math.isfinite(t) and t > 0 for _, t in group):
                raise ValueError("Bad timing sample")
            medians.append(round(median(t for i, t in group if i), 6))
        result[str(n)] = medians
    return dict(counts=counts, exact_modes=modes, microseconds=result)


def trace(path, grouped=False):
    lines = read(path)
    label = "grouped" if grouped else "trace"
    if lines[0][:4] != ["source", label, "rows", "131072"]:
        raise ValueError("Wrong replay type")
    samples = []
    for row in lines:
        if row[0] != "sample":
            continue
        if len(row) != 10 + int(grouped):
            raise ValueError("Wrong replay column count")
        samples.append((*map(int, row[1:7]), float(row[7]), int(row[8]), float(row[9]),
                        int(row[10]) if grouped else 0))
    expected = {(m, t, r, i) for m in range(6) for t in range(3) for r in range(2) for i in range(18)}
    if len(samples) != len(expected) or {s[:4] for s in samples} != expected:
        raise ValueError("Incomplete trace grid")
    slots = ([593920, 593920, 0, 372800, 932032, 932032] if grouped else
             [0, 411200, 593920, 593920, 593920, 372800])
    for m, _, _, _, capacity, hits, us, single, step, reused in samples:
        if (capacity != slots[m] or not 0 <= hits <= 12096 * 8 - reused or not 0 <= single <= 192 * 8 or
                reused < 0 or reused % 8 or (m in (0, 4) and reused) or
                ((grouped or m in (0, 4, 5)) and single) or (not capacity and hits) or
                not math.isfinite(us + step) or min(us, step) <= 0):
            raise ValueError("Invalid trace result")
    report = []
    for mode in range(6):
        for rank in range(2):
            for repeat in range(2):
                group = [s for s in samples if s[0] == mode and s[2] == rank and s[3] // 9 == repeat]
                report.append(dict(mode=mode, rank=rank, repeat=repeat, samples=len(group),
                                   hits=int(sum(s[5] for s in group)), prefill_us=median(s[6] for s in group),
                                   single_hits=int(sum(s[7] for s in group)), single_us=median(s[8] for s in group)))
                if grouped:
                    report[-1]["reused"] = sum(s[9] for s in group)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="Log filename prefix before -stress, -device, -mapped and -cache.log")
    parser.add_argument("--grouped", action="store_true", help="Summarize a single --trace-grouped log instead")
    args = parser.parse_args()
    if args.grouped:
        print(json.dumps(trace(Path(args.prefix), grouped=True), indent=2, allow_nan=False))
        return
    results = {key: kernel(Path(f"{args.prefix}-{key}.log"), key) for key in ("stress", "device", "mapped")}
    results["trace"] = trace(Path(f"{args.prefix}-cache.log"))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
