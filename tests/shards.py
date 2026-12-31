"""Compare synthetic decode on NVLink peers inside scripts/guarded.sh."""
import argparse
import statistics
import sys

from release import ROOT, Monitor, Trial, check, report

sys.path.insert(0, str(ROOT / "scripts"))
from baseline import CODE, WRITING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("config")
    parser.add_argument("--reverse", action="store_true")
    parser.set_defaults(cache_mib=128, hot_mib=3341, warm=False)
    args = parser.parse_args()
    expected = {}
    with Monitor():
        for shard in (args.reverse, not args.reverse):
            args.shard_hot = shard
            trial = Trial(args)
            with trial.running():
                check(trial.call("/server_info")["engram_hot_sharded"] == shard,
                      "For a mirrored control set shard_hot = false in the config")
                for name, prompt in (("writing", WRITING[0]), ("python", CODE[0])):
                    rates = []
                    for _ in range(4):
                        reply = trial.call("/generate", {
                            "text": prompt,
                            "sampling_params": dict(seed=42, temperature=1., top_k=20, top_p=.95,
                                                    ignore_eos=True, max_new_tokens=384),
                        })
                        ids = reply["output_ids"]
                        check(len(ids) == 384 and ids == expected.setdefault(name, ids),
                              f"Token mismatch on {name}")
                        rates.append(reply["meta_info"]["completion_tokens_per_second"])
                    report(layout="sharded" if shard else "mirrored", fixture=name, rates=rates,
                           warm=statistics.median(rates[1:]),
                           occupied=trial.call("/server_info")["engram_shard_rows"])


if __name__ == "__main__":
    main()
