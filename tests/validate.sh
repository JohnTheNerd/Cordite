#!/usr/bin/env bash
# Run in a private idle window. The inputs are fixed synthetic prompts.
set -euo pipefail
cd "$(dirname "$0")/.."
binary=build/sm86/cordite
config=$1
python_bin=${PYTHON:-python3}
export OMP_NUM_THREADS=6
ctest --preset sm86 --output-on-failure
"$binary" inspect --config "$config"
CUDA_VISIBLE_DEVICES="" "$python_bin" tests/checkpoint.py "$binary" "$config"
"$python_bin" - "$config" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import tomllib
with open(sys.argv[1], "rb") as f:
    cfg = tomllib.load(f)
if cfg.get("engram_format", "bf16") == "bf16":
    subprocess.run(["build/sm86/check_cache", cfg["model"], cfg.get("engrams", cfg["model"])], check=True)
index = json.loads((Path(cfg["model"]) / "model.safetensors.index.json").read_bytes())
if any(key.endswith(".ngram_embedding.weight_scale") for key in index["weight_map"]):
    subprocess.run(["build/sm86/check_cache", cfg["model"], "--fp8"], check=True)
PY
scripts/guarded.sh "$binary" hardware
scripts/guarded.sh build/sm86/check_device
"$python_bin" tests/score.py "$binary" "$config"
check_path() {
    printf 'def fibonacci(n: int) -> int:\n    ' |
        scripts/guarded.sh "$binary" generate --config "$config" --cache-mib 64 --count 128 --ids \
            --temperature 1 --seed 2026 "$@" | sha256sum
}
eager=$(check_path --eager)
graphs=$(check_path --graphs)
host=$(check_path --graphs --host)
adaptive=$(check_path --adaptive --repeat 2)
host_mtp=$(check_path --depth 1 --host)
staged=$(check_path --staged --repeat 2)
[[ "$eager" == "$graphs" && "$eager" == "$host" && "$eager" == "$adaptive" && "$eager" == "$host_mtp" && "$eager" == "$staged" ]] || { echo 'Generation mismatch' >&2; exit 1; }
echo 'Seeded eager, graph, adaptive, forced host and staged MTP token IDs matched'

# Exercise partial acceptance after the dense-to-sparse boundary, using
# varied keys and a sampled continuation. Never print the generated IDs.
sparse_path() {
    "$python_bin" - <<'PY' |
import random
words = "red green blue yellow white black purple orange".split()
print(" ".join(random.Random(911).choices(words, k=2096)))
print("Write a long original story about the keeper of a lighthouse. Chapter One")
PY
        scripts/guarded.sh "$binary" generate --config "$config" --cache-mib 64 --count 192 --ids \
            --temperature 1 --seed 42 "$@" | sha256sum
}
plain=$(sparse_path --graphs)
spec=$(sparse_path --staged --repeat 2)
[[ "$plain" == "$spec" ]] || { echo 'Sparse rollback mismatch' >&2; exit 1; }
echo 'Sparse rollback matched target-only generation'

# A long verbatim copy exercises prompt lookup. Require actual proposals,
# and compare the entire greedy output to the target-only path.
copy_path() {
    {
        printf 'Copy this Python code exactly. Output only the code.\n\n'
        for i in {1..24}; do
            printf 'def example_%d(x):\n    return x * %d + %d\n\n' "$i" "$i" "$((i+5))"
        done
    } | scripts/guarded.sh "$binary" generate --config "$config" --cache-mib 64 \
            --chat --count 256 --temperature 0 --ids "$@" | sha256sum
}
copy_plain=$(copy_path --graphs)
report=$(copy_path --depth 4 --lookup 2>&1)
grep -Eq '^lookup_proposals=[1-9][0-9]*$' <<<"$report" || { echo 'Lookup unused' >&2; exit 1; }
grep -Fxq "$copy_plain" <<<"$report" || { echo 'Prompt lookup mismatch' >&2; exit 1; }
echo 'Prompt lookup exercised and matched greedy target-only output'
"$python_bin" tests/prefix.py "$binary" "$config"
