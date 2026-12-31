"""Reserve the full context and run a short chat. This is not a long-prompt test."""
import json
import subprocess
import sys

binary, config = sys.argv[1:]
args = ["--config", config, "--chat"]
text = "Answer with only the capital of France, without punctuation."
prompt = subprocess.check_output([binary, "encode", *args], text=True, input=text)
size = len(prompt.split())
for capacity in (262144, 1048576):
    result = subprocess.run(
        ["scripts/guarded.sh", "timeout", "120", binary, "generate", *args,
         "--count", str(capacity - size), "--cache-mib", "64", "--long-kv",
         "--json", "--temperature", "0", "--staged"],
        text=True, input=text, capture_output=True, timeout=150,
    )
    if result.returncode:
        print(result.stderr, file=sys.stderr)
    result.check_returncode()
    expected = "bf16" if capacity == 262144 else "fp8_e5m2"
    assert f"kv_storage={expected} index=bf16" in result.stderr
    reply = json.loads(result.stdout)
    assert reply["content"].strip().lower() == "paris" and not reply["incomplete_reasoning"]
    memory = next(s for s in result.stderr.split() if s.startswith("rank_device_bytes="))
    print(f"reserved={capacity} input={size} storage={expected} {memory} answer matched")
