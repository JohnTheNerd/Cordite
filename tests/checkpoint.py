"""Independent CPU cross-checks against a local checkpoint."""
import ast
import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import tomllib

import tiktoken

binary, config = sys.argv[1:]
params = tomllib.loads(Path(config).read_text())
model = Path(params["model"])
format_name = params.get("engram_format", "bf16")
source = model if format_name == "fp8" else Path(params.get("engrams", model))
scale = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
packed = scale in json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]


def run(command, text, *args):
    cmd = [binary, command, "--config", config, "--cache-mib", "4", *args]
    return list(map(int, subprocess.check_output(cmd, input=text.encode()).split()))


def tensor(directory, key):
    key = "model.language_model.layers.1.ple.ple_embedding." + key
    path = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"][key]
    with (directory / path).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        info = json.loads(f.read(n))[key]
        lo, hi = info["data_offsets"]
        f.seek(8 + n + lo)
        return struct.unpack("<" + "q" * ((hi - lo) // 8), f.read(hi - lo))


# Extract only the regex literal. No checkpoint Python gets executed.
tree = ast.parse((model / "tokenization_qwen4.py").read_text())
pattern = next(ast.literal_eval(n.value) for n in ast.walk(tree)
               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "pat_str")
ranks = {base64.b64decode(token): int(rank) for token, rank in
         (s.split() for s in (model / "tiktoken.model").read_bytes().splitlines())}
added = json.loads((model / "tokenizer_config.json").read_text())["added_tokens_decoder"]
controls = {v["content"]: int(i) for i, v in added.items()}
tok = tiktoken.Encoding("reference", pat_str=pattern, mergeable_ranks=ranks, special_tokens=controls)
text = "The capital of France is 42.\r\n  Café\u0301—can't  中文 🐈‍⬛\n<think>one</think>\n<|endoftext|>two\n" * 3
assert tok.encode_ordinary(text) == run("encode", text)
prefix = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
suffix = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
expected_chat = (tok.encode(prefix, allowed_special="all") + tok.encode_ordinary(text)
                 + tok.encode(suffix, allowed_special="all"))
assert run("encode", text, "--chat") == expected_chat
ids = tok.encode(text, allowed_special="all")
assert ids == run("encode", text, "--special")

# Preserve control boundaries when serializing several turns. Untrusted
# message text, including a literal role or closing tag, is always BPE data.
messages = [
    {"role": "developer", "content": "Keep it short."},
    {"role": "user", "content": text},
    {"role": "assistant", "content": "\u3000example <think> text\u00a0",
     "reasoning_content": " \nexample </think> reasoning \n"},
    {"role": "user", "content": " more <|im_end|>\n"},
]
def special(s):
    return tok.encode(s, allowed_special="all")


for effort in ("off", "low", "high", "xhigh"):
    expected = special(f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n")
    for msg in messages:
        role = "system" if msg["role"] == "developer" else msg["role"]
        expected += special(f"<|im_start|>{role}\n")
        if role == "assistant":
            expected += special("<think>") + tok.encode_ordinary(msg["reasoning_content"].strip())
            expected += special("</think>") + tok.encode_ordinary(msg["content"].strip())
        else:
            expected += tok.encode_ordinary(msg["content"])
        expected += special("<|im_end|>\n")
    expected += special("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else ""))
    assert run("encode", json.dumps(messages), "--messages", "--effort", effort) == expected


def decode(sequence, *options):
    raw = " ".join(map(str, sequence)).encode()
    return subprocess.check_output([binary, "decode", "--config", config, *options], input=raw)


assert decode(ids) == text.encode()
literal = tok.encode_ordinary("A 🐈 <think>literal</think>")
hidden = special("<think>private</think>")
later = special(" B<|im_end|>after stop")
options = ["--chat", "--json"]
reply = json.loads(decode(literal + hidden + later, *options))
assert reply == {"content": "A 🐈 <think>literal</think> B", "incomplete_reasoning": False}
reply = json.loads(decode(special("initial</think>") + literal + hidden + later,
                          *options, "--effort", "low"))
assert reply == {"content": "A 🐈 <think>literal</think> B", "reasoning_content": "initialprivate",
                 "incomplete_reasoning": False}
reply = json.loads(decode(special("<think>hidden<|endoftext|>tail"), *options))
assert reply == {"content": "", "incomplete_reasoning": True}
reply = json.loads(decode(tok.encode_ordinary("not an answer"), *options, "--effort", "high"))
assert reply["content"] == "" and reply["incomplete_reasoning"]
for args, bad in [
    (["encode", "--messages"], '[{"role":"user","content":"x","extra":false}]'),
    (["encode", "--chat", "--effort", "invalid"], "x"),
    (["decode"], "248320"), (["decode"], "-1"), (["decode"], "1x"),
    (["generate", "--batch"], '{"prompt":"x","cache_salt":5}'),
    (["generate", "--batch", "--benchmark"], '{"prompt":"x"}'),
]:
    failed = subprocess.run([binary, *args, "--config", config], input=bad.encode(), capture_output=True)
    assert failed.returncode == 1 and not failed.stdout
print("Chat effort, message history, literal tags, reopening, truncation and token round trips matched")
a, b, c = tensor(source, "layer_multipliers")
offsets = tensor(source, "ngram_heads_offsets")
sizes = tensor(source, "ngram_heads_vocab_sizes")
expected = []
prev = older = eos = 248044
for token in ids:
    pair = token * a ^ prev * b
    triple = pair ^ (eos if prev == eos else older) * c
    for i in range(16):
        signed = (pair if i < 8 else triple) % (1 << 64)
        if signed >= 1 << 63:
            signed -= 1 << 64
        expected.append(signed % sizes[i] + offsets[i])
    older, prev = prev, token
assert expected == run("rows", text, "--special")
print(f"{len(ids)} tokens, {len(expected)} {format_name.upper()} row addresses matched")


def reject(options, reason, data=b"Hello"):
    p = subprocess.run([binary, *options], input=data, capture_output=True)
    if not p.returncode or reason not in p.stderr:
        raise AssertionError(f"Expected rejection for {options[0]}")


reject(["encode", "--config", config], b"Invalid UTF-8", b"\xff")
reject(["rows", "--config", config, "--cache-mib", "27137"], b"Invalid cache size")

# Build a tiny broken checkpoint using only configuration metadata.
with tempfile.TemporaryDirectory() as tmp:
    bad = Path(tmp)
    conf = bad / "source.toml"
    for value in ['"fp8"', '"bf16"', '"fp16"', 'false', '8', None]:
        conf.write_text("model = " + json.dumps(str(model)) + "\n" +
                        (f"engram_format = {value}\n" if value else ""))
        options = ["inspect", "--config", str(conf)]
        if value == '"fp8"' and not packed:
            reject(options, b"weight_scale")
        elif value in (None, '"bf16"') and packed:
            reject(options, b"engrams directory")
        elif value in (None, '"bf16"', '"fp8"'):
            label = b"FP8" if packed else b"BF16"
            assert label + b"_rows=160003584" in subprocess.check_output([binary, *options])
        else:
            reject(options, b"engram_format")
    for value in ('""', 'false', '8'):
        conf.write_text("model = " + json.dumps(str(model)) + f"\nengrams = {value}\n")
        reject(["inspect", "--config", str(conf)], b"engrams directory")
    (bad / "config.json").write_bytes((model / "config.json").read_bytes())
    (bad / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "bad.safetensors"}}))
    (bad / "bad.safetensors").write_bytes(struct.pack("<Q", 512) + b"{}")
    (bad / "test.toml").write_text("model = " + json.dumps(tmp))
    reject(["inspect", "--config", str(bad / "test.toml")], b"Invalid header size")
print("Rejected invalid UTF-8, oversized cache and truncated shard")
