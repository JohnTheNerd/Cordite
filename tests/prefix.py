"""Run guarded sequential cache tests on synthetic, sampled continuations."""
import json
import random
import subprocess
import sys

binary, config = sys.argv[1:]
base = ["scripts/guarded.sh", binary, "generate", "--config", config,
        "--cache-mib", "128", "--temperature", "1", "--seed", "42", "--count", "96"]
words = "red green blue yellow white black purple orange".split()
rng = random.Random(911)
story = " ".join(rng.choices(words, k=2096))
long = story + "\nWrite a long original story about the keeper of a lighthouse. Chapter One\n"
short = " sky" * 128 + " dog"
branch = " sky" * 128 + " cat"
items = [
    (short, "a", 0), (short, "a", 128), (branch, "a", 96),
    (" sky" * 65, "a", 64), (short, "a", 64), (short, "b", 0),
    (" moon" + short, "b", 0), (short, None, 0), (short, None, 0),
    (long, "c", 0), (long, "c", "last"), (long + "Once", "c", "last"),
    (long, "c", "last"), (long, "", 0), (long, "", 0),
    (branch, "d", 0), (" sky" * 65, "e", 0), (long + "Once", "f", 0),
    ("The", "f", 0), ("The", "f", 0),
]
payload = "".join(json.dumps({"prompt": text, **({"cache_salt": salt} if salt is not None else {})})
                  + "\n" for text, salt, _ in items)


def run(text, *flags):
    return subprocess.check_output([*base, *flags], input=text, text=True, timeout=300)


def exercise(*flags):
    proc = subprocess.run([*base, "--batch", *flags], input=payload, text=True,
                          capture_output=True, timeout=300, check=True)
    tensor = "tensor_prefill_rows=" in proc.stderr
    outputs = [json.loads(line) for line in proc.stdout.splitlines()]
    fresh = {}
    restored = 0
    assert len(outputs) == len(items)
    for i, ((text, _, expected), response) in enumerate(zip(items, outputs)):
        # With a 128-token graph the first snapshot includes the whole
        # shared prefix. A different successor invalidates it. The shorter
        # branch also changes the first graph shape.
        if tensor and i in (2, 3, 4):
            expected = 0
        if expected == "last":
            expected = (min(outputs[i - 1]["prompt_tokens"], response["prompt_tokens"]) - 1) // 32 * 32
            assert expected >= 2048
        assert response["cached_tokens"] == expected, (i, expected, response["cached_tokens"])
        assert 0 < len(response["output_ids"]) <= 96
        if expected == 0:
            fresh[text] = response["output_ids"]
        restored += expected
    for i, ((text, _, _), response) in enumerate(zip(items, outputs)):
        assert response["output_ids"] == fresh[text], f"Fresh and cached outputs differ at {i}"
    print(*flags, f"{len(outputs)} requests, {restored} restored tokens, fresh outputs matched")
    return fresh


plain = exercise("--graphs")
assert plain[long] == list(map(int, run(long, "--graphs", "--ids").split()))
assert plain == exercise("--staged", "--lookup")
exercise("--staged", "--rejection")
