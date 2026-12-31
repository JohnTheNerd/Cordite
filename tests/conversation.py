"""Guarded multi-turn chat and cache check using public synthetic inputs."""
import json
import subprocess
import sys

binary, config = sys.argv[1:]
messages = [
    {"role": "developer", "content": "Always answer in a single word, with no punctuation."},
    {"role": "user", "content": "The capital of France is Paris. What is the capital of Italy?"},
    {"role": "assistant", "content": " Rome ", "reasoning_content": " Italy has Rome as its capital. "},
    {"role": "user", "content": "What was the capital of France I mentioned earlier?"},
]
data = "".join(json.dumps({"messages": messages, "cache_salt": salt}) + "\n"
               for salt in ("session", "session", "different"))
for effort in ("off", "low"):
    command = ["scripts/guarded.sh", binary, "generate", "--messages", "--batch",
               "--effort", effort, "--config", config, "--cache-mib", "64", "--staged",
               "--count", "512", "--temperature", "0"]
    result = subprocess.check_output(command, input=data, text=True, timeout=180)
    rows = [json.loads(line) for line in result.splitlines()]
    assert len(rows) == 3
    assert [r.pop("cached_tokens") for r in rows] == [0, (rows[0]["prompt_tokens"]-1)//32*32, 0]
    first = rows[0]
    assert first["prompt_tokens"] > 32 and all(row == first for row in rows)
    assert ("reasoning_content" in first) == (effort != "off")
    assert not first["incomplete_reasoning"]
    assert first["content"].strip().rstrip(".").lower() == "paris"
    print(effort, "chat answer and salt isolation passed", first["completion_tokens"], "tokens")
