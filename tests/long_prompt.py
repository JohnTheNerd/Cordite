"""Optional long retrieval smoke test. This can take hours at full length."""
import argparse
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary")
parser.add_argument("config")
parser.add_argument("--length", type=int, default=262145)
args = parser.parse_args()
length = args.length
if not 256 <= length <= 1048576 - 32:
    parser.error("length must be in [256, 1048544]")
text = "The secret color is orange.\n" + " sky" * (length - 12) + "\nThe secret color is"
cmd = ["scripts/guarded.sh", args.binary, "generate", "--config", args.config, "--long-kv",
       "--staged", "--cache-mib", "128", "--count", "32", "--temperature", "0"]
proc = subprocess.run(cmd, input=text, text=True, capture_output=True)
print(proc.stderr, end="")
proc.check_returncode()
storage = "bf16" if length + 32 <= 262144 else "fp8_e5m2"
assert f"kv_storage={storage} index=bf16" in proc.stderr
n, seconds = re.search(r"prompt_tokens=(\d+) ttft_s=(\S+)", proc.stderr).groups()
assert int(n) == length
found = "orange" in proc.stdout.lower()
print(f"input={length} prefill_tps={length / float(seconds):.2f} found_color={found}")
assert found
