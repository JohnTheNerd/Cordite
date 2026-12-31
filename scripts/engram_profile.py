#!/usr/bin/env python3
"""Build optional BF16 warmup hints from public token sequences, one per line."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import sys

PREFIX = "model.language_model.layers.1.ple.ple_embedding."
EOS = 248044


def metadata(root):
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]

    def read(name, size):
        key = PREFIX + name
        filename = index[key]
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Invalid shard name")
        with (root / filename).open("rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            if not 0 < n <= 16 << 20:
                raise ValueError("Invalid shard header")
            info = json.loads(f.read(n))[key]
            start, end = info["data_offsets"]
            if info["dtype"] != "I64" or info["shape"] != [size] or start < 0 or end - start != size * 8:
                raise ValueError("Invalid hash metadata")
            f.seek(8 + n + start)
            return struct.unpack(f"<{size}Q", f.read(size * 8))

    return read("layer_multipliers", 3), read("ngram_heads_offsets", 16), read("ngram_heads_vocab_sizes", 16)


def signed(x):
    return (x + (1 << 63)) % (1 << 64) - (1 << 63)


def profile(meta, lines, limit):
    (a, b, c), offsets, sizes = meta
    counts = Counter()
    total = 0
    for line in lines:
        prev = older = EOS
        for word in line.split():
            token = int(word)
            if not 0 <= token < 248320:
                raise ValueError("Expected native token IDs")
            pair = signed(a * token ^ b * prev)
            triple = signed(pair ^ c * (EOS if prev == EOS else older))
            counts.update(offset + (pair if i < 8 else triple) % size
                          for i, (offset, size) in enumerate(zip(offsets, sizes)))
            older, prev = prev, token
            total += 1
            if total > 100000:
                raise ValueError("Use a sample of at most 100,000 public tokens")
    # Avoid filling RAM with one-off rows. Group reads by file offset.
    return sorted(row for row, n in counts.most_common(limit) if n > 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=32768)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1048576:
        parser.error("Choose 1 to 1,048,576 rows")
    ids = profile(metadata(args.model), sys.stdin, args.limit)
    if not ids:
        parser.error("No repeated rows in this sample")
    with args.output.open("x") as f:
        for row in ids:
            print(row, file=f)
    print(f"Selected {len(ids)} warmup rows")
