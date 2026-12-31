"""Local CLI benchmarks on public synthetic fixtures.

Each process loads once and replays a prompt with fresh state and the same
seed. Pass --all for all 16 prompts. No token IDs or responses are stored.
"""
import argparse
import re
import statistics
import subprocess

from baseline import CODE, WRITING


def prefill(args):
    # Fixed raw retrieval input. This is a low-diversity cache-friendly case.
    prompt = ("The secret color is orange.\n" + " sky" * 16372 +
              "\nThe secret color is")
    cmd = [
        "scripts/guarded.sh", args.binary, "generate", "--config", args.config,
        "--cache-mib", str(args.cache_mib), "--graphs", "--count", "12",
        "--temperature", "0", "--repeat", str(args.repeat),
    ]
    proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True)
    print(proc.stderr, end="", flush=True)
    proc.check_returncode()
    times = re.findall(r"prompt_tokens=(\d+) ttft_s=(\S+)", proc.stderr)
    if len(times) != args.repeat or any(int(n) != 16384 for n, _ in times):
        raise ValueError("Unexpected prefill length or missing timing")
    rates = [int(n) / float(t) for n, t in times]
    print(f"prefill_first_tps={rates[0]:.2f} "
          f"prefill_warm_median_tps={statistics.median(rates[1:]):.2f} "
          f"last_output_contains_color={'orange' in proc.stdout.lower()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="local.toml")
    parser.add_argument("--cache-mib", type=int, default=64)
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--prefill-16k", action="store_true",
                        help="Run only a 16,384-token target-only retrieval prompt")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--staged", action="store_true",
                        help="Stop drafting early on low-confidence proposals")
    parser.add_argument("--seeded", action="store_true")
    parser.add_argument("--chat", action="store_true",
                        help="Use one user turn and normal stop tokens. Rates exclude the first token.")
    parser.add_argument("--binary", default="build/sm86/cordite")
    args = parser.parse_args()
    if args.prefill_16k:
        if args.repeat < 2 or args.all or args.chat or args.seeded or args.staged:
            parser.error("Use --prefill-16k alone with at least two trials")
        return prefill(args)
    if args.count <= 133 or args.repeat < 2:
        parser.error("Use at least 134 output tokens and two trials")
    cmd = [
        "scripts/guarded.sh", args.binary, "generate", "--config", args.config,
        "--cache-mib", str(args.cache_mib), "--chat" if args.chat else "--benchmark",
        "--staged" if args.staged else "--adaptive",
        "--count", str(args.count), "--repeat", str(args.repeat),
        # Keep historical chat and raw benchmarks on the same distribution.
        "--temperature", "1", "--top-k", "20", "--top-p", "0.95", "--seed", "42",
        "--presence-penalty", "0",
    ]
    if not args.seeded:
        cmd.append("--rejection")
    for name, fixtures in (("writing", WRITING), ("code", CODE)):
        totals = [[0, 0.] for _ in range(args.repeat)]
        for i, prompt in enumerate(fixtures if args.all else fixtures[:1]):
            print(name, i+1, flush=True)
            proc = subprocess.run(cmd, input=prompt, text=True, stderr=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL)
            print(proc.stderr, end="", flush=True)
            proc.check_returncode()
            times = re.findall(r"sustained_tokens=(\d+) sustained_s=(\S+)", proc.stderr)
            if args.chat:
                results = re.findall(r"generated=(\d+) decode_tps=(\S+)", proc.stderr)
                times = [(int(n) - 1, (int(n) - 1) / float(rate) if int(n) > 1 else 0.0)
                         for n, rate in results]
            if len(times) != args.repeat:
                raise ValueError("Missing sustained timing")
            for total, (tokens, seconds) in zip(totals, times):
                total[0] += int(tokens)
                total[1] += float(seconds)
        if any(seconds <= 0 for _, seconds in totals):
            raise ValueError("No measurable decode interval")
        for trial, (tokens, seconds) in enumerate(totals):
            metric = "decode_tps" if args.chat else "sustained_tps"
            print(name, "first" if trial == 0 else f"warm{trial}",
                  f"{metric}={tokens / seconds:.2f}", flush=True)
        median = statistics.median(tokens / seconds for tokens, seconds in totals[1:])
        print(name, "warm_median", f"{metric}={median:.2f}", flush=True)


if __name__ == "__main__":
    main()
