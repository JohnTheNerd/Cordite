"""Prepare the public CPU/GPU lookup fixture from the distribution sample."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from ram_speed import text_cases
from workloads import context_cases, fixture, query


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary")
    p.add_argument("--config")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, help="Write 27 chat requests for check_pack_gpu")
    p.add_argument("--trace", type=Path, help="Write nine raw 12K histories for check_warp_unpack")
    p.add_argument("--parity", action="store_true", help="Include vision and prefix cases for check_compression_parity")
    args = p.parse_args()
    if not args.output and not args.trace:
        p.error("Select --output or --trace")
    if args.parity and not (args.output and args.trace):
        p.error("--parity requires --output and --trace")
    if args.output and not (args.binary and args.config):
        p.error("--output requires --binary and --config")
    dataset = json.loads(args.dataset.read_bytes())
    if args.trace:
        histories = []
        for group in range(3):
            for domain in ("wiki", "c4", "python"):
                blocks = [x + y for k, _, x, y, _ in dataset if k == domain]
                tokens = [t for block in blocks[group * 24:(group + 1) * 24] for t in block]
                if len(tokens) != 12288:
                    p.error(f"Expected 24 complete blocks for {domain} group {group}")
                histories.append(" ".join(map(str, tokens)))
        with args.trace.open("x") as f:
            f.write("\n".join(histories) + "\n")
    if not args.output:
        return
    offline = SimpleNamespace(args=args, model="qwen4-35b-a3b")
    docs = list(text_cases(offline, dataset))
    cases = [dict(kind=kind, task=domain, body=body)
             for kind in ("fresh", "repeat") for _, domain, body in docs]
    cases.extend(dict(kind="context", task=task, body=body)
                 for _, task, body in context_cases(offline.model, 16384))
    if args.parity:
        for fmt, left, right in [("PNG", "red", "blue"), ("JPEG", "blue", "red")]:
            url = f"data:image/{fmt.lower()};base64," + fixture(fmt, left, right)
            parts = [dict(type="image_url", image_url=dict(url=url)),
                     dict(type="text", text="Name the two colors from left to right. Only color names.")]
            body = dict(model=offline.model, messages=query(parts), seed=42, reasoning_effort="xhigh",
                        max_tokens=1024, cache_salt="")
            cases.append(dict(kind="image", task="vision", body=body, colors=[left, right]))
        for kind in ("cold", "prefix"):
            body = dict(cases[0]["body"], cache_salt="compression-parity")
            cases.append(dict(kind=kind, task="wiki", body=body))
    with args.output.open("x") as f:
        json.dump(cases, f)


if __name__ == "__main__":
    main()
