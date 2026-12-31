"""Run inside scripts/guarded.sh."""
import argparse
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary")
parser.add_argument("config")
parser.add_argument("--reverse", action="store_true")
parser.add_argument("--shard-hot", action="store_true", help="Compare both layouts on NVLink")
parser.add_argument("--pressure", action="store_true", help="Use deliberately small caches")
parser.add_argument("--auto", action="store_true",
                    help="Compare host-only and automatic NVLink caching with Tensor Cores and vision")
args = parser.parse_args()
if args.auto and (args.pressure or args.shard_hot):
    parser.error("--auto runs its own pair of layouts")
if args.auto:
    modes = [(0, "tensor"), ("auto", "tensor")]
elif args.pressure:
    modes = [(0, "mirror"), (1, "mirror"), (1, "sharded")]
elif args.shard_hot:
    modes = [(0, "mirror"), (3341, "mirror"), (3341, "sharded")]
else:
    modes = [(mib, "mirror") for mib in ([0, 1024, 3341] if args.reverse else [0, 1, 1024, 3341])]
if args.reverse:
    modes.reverse()

expected = None
for mib, layout in modes:
    cmd = [args.binary, args.config, str(mib), "871" if args.reverse else "617", layout]
    if args.pressure:
        cmd.append("pressure")
    out = subprocess.check_output(cmd)
    if len(out) != 21 * 248320 * 4:
        raise RuntimeError("Truncated output")
    if expected is None:
        expected = out
    elif out != expected:
        raise RuntimeError(f"Hot cache changed logits for {mib} MiB {layout}")
print("All 21 full-vocabulary buffers matched across tested configurations")
