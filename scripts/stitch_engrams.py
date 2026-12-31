#!/usr/bin/env python3
"""Build a combined Cordite checkpoint or extract its BF16 table for a second drive."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile

PLE = "model.language_model.layers.1.ple.ple_embedding."
TABLE = PLE + "ngram_embedding."
SCALE = TABLE + "weight_scale"
ROWS = (1250028, 128)
PARTS = 128
INDEX = "model.safetensors.index.json"
WIDTH = {"I32": 4, "I64": 8, "BF16": 2, "F32": 4, "F8_E4M3": 1}
SHARD_BYTES = 5_000_000_000
CHANGE = "Repacked Cyankiwi QAT with original Qwen4 BF16 engrams. Removed the FP8 scale."
TABLE_COPY = "Extracted the BF16 engram table and lookup metadata without conversion."
HASH_FIELDS = (("layer_multipliers", 3), ("ngram_heads_offsets", 16), ("ngram_heads_vocab_sizes", 16))
ASSETS = (
    ".gitattributes", "LICENSE", "LICENSE-UPSTREAM", "README-tokenizer.md",
    "configuration.json", "encoding_qwen4.py", "generation_config.json",
    "preprocessor_config.json", "processing_qwen4.py", "processor_config.json",
    "qwen4_detector.py", "tiktoken.model", "tokenization_qwen4.py",
    "tokenizer_config.json", "video_preprocessor_config.json",
)
COMPAT = ("chat_template.jinja", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
CARD = """---
base_model:
- cyankiwi/Qwen4-35B-A3B-QAT
- Qwen/Qwen4-35B-A3B
license: other
license_link: LICENSE
license_name: cyankiwi-community-model-license-1.0
tags:
- cordite
- safetensors
---

# Qwen4-35B-A3B QAT with BF16 engrams

This derivative combines the packed experts, text, MTP and vision weights from
[cyankiwi](https://huggingface.co/cyankiwi/Qwen4-35B-A3B-QAT) with the
128 original BF16 engram tensors from [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B).
The export replaces the FP8 table, removes its scale and dtype override,
joins any split experts in numeric order and rebuilds the shards and index.
The packed weights, scales and zero points retain their QAT-checkpoint bytes.

## Compatibility

The loader must support Qwen4 MoE with BF16 engrams, mixed INT4/INT5
experts and fused gate and up projections in the packed Cyankiwi layout.
Other layouts may require a weight adapter or conversion.

## Example with Cordite

Run `build/sm86/cordite serve --model /path/to/checkpoint`. For TOML,
point `model` at the downloaded directory, set `engram_format = "bf16"`
and omit `engrams`. The RAM cache can be smaller than the table.

See [LICENSE](LICENSE) and [LICENSE-UPSTREAM](LICENSE-UPSTREAM) for the source terms.
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    size: int
    dtype: str
    shape: tuple

    def copy_into(self, digest, output):
        with self.path.open("rb") as f:
            f.seek(self.offset)
            remaining = self.size
            while remaining:
                chunk = f.read(min(4 << 20, remaining))
                require(chunk, f"Short read in {self.path.name}")
                if output is not None:
                    output.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)

    def transfer(self, output=None):
        digest = hashlib.sha256()
        self.copy_into(digest, output)
        return digest.digest()


@dataclass(frozen=True)
class JoinedTensor:
    parts: tuple
    dtype: str
    shape: tuple

    @property
    def size(self):
        return WIDTH[self.dtype] * math.prod(self.shape)

    def transfer(self, output=None):
        digest = hashlib.sha256()
        for part in self.parts:
            part.copy_into(digest, output)
        return digest.digest()


def fuse_experts(tensors, layers=40, experts=256):
    """Stream split packed projections in expert order, gate before up within each expert."""
    if not any(".mlp.experts." in k and k.endswith(".weight_packed") for k in tensors):
        return tensors
    result = tensors.copy()
    for layer in range(layers):
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        first = prefix + "0.gate_proj.weight_"
        require(all(first + s in result and len(result[first + s].shape) == 2
                    for s in ("packed", "scale")), f"Missing or incompatible layer {layer}")
        bits = result[first + "packed"].shape[1] * 32 // 2048
        groups = result[first + "scale"].shape[1]
        require((bits, groups) in {(4, 32), (4, 16), (5, 16)}, "Unsupported expert format")
        for name, projections, rows, width in (("gate_up", ("gate", "up"), 512, 2048),
                                                ("down", ("down",), 2048, 512)):
            count = width * groups // 2048
            for suffix, dtype, shape in (
                ("packed", "I32", (rows, width * bits // 32)),
                ("scale", "BF16", (rows, count)),
                ("zero_point", "I32", (rows * bits // 32, count)),
            ):
                key = prefix + name + "_proj_" + suffix
                require(key not in result, f"Mixed fused and split experts at {key}")
                parts = []
                for i in range(experts):
                    for proj in projections:
                        src = f"{prefix}{i}.{proj}_proj.weight_{suffix}"
                        part = result.pop(src, None)
                        require(part and part.shape == shape and part.dtype == dtype,
                                f"Missing or incompatible tensor {src}")
                        parts.append(part)
                result[key] = JoinedTensor(tuple(parts), dtype,
                                           (experts, len(projections) * shape[0], shape[1]))
    require(not any(".mlp.experts." in k and k.endswith((".weight_packed", ".weight_scale",
                                                         ".weight_zero_point")) for k in result),
            "Unexpected split expert tensors")
    return result


def catalog(root):
    index = read_json(root / INDEX)
    mapping = index["weight_map"]
    tensors = {}
    for name in sorted(set(mapping.values())):
        require(name == Path(name).name and name.endswith(".safetensors"), "Unsafe shard name")
        path = root / name
        with path.open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            require(0 < length <= 16 << 20, "Invalid header length")
            header = json.loads(f.read(length), object_pairs_hook=unique)
            payload = os.fstat(f.fileno()).st_size - 8 - length
        header.pop("__metadata__", None)
        end = 0
        for key, desc in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            require(mapping.get(key) == name and key not in tensors, f"Index mismatch for {key}")
            lo, hi = desc["data_offsets"]
            shape, dtype = tuple(desc["shape"]), desc["dtype"]
            require(all(type(x) is int and x > 0 for x in shape), f"Invalid shape for {key}")
            require(type(lo) is int and type(hi) is int and lo == end and hi <= payload
                    and hi - lo == WIDTH[dtype] * math.prod(shape), f"Invalid extent for {key}")
            tensors[key] = Tensor(path, 8 + length + lo, hi - lo, dtype, shape)
            end = hi
        require(end == payload, f"Trailing data in {name}")
    require(mapping.keys() == tensors.keys(), "Incomplete checkpoint index")
    total = sum(t.size for t in tensors.values())
    require(index.get("metadata", {}).get("total_size", total) == total, "Index size mismatch")
    return tensors


def select(qat, bf16):
    config = read_json(qat / "config.json")
    original = read_json(bf16 / "config.json")
    text = config["text_config"]
    require(text.get("model_type") == "qwen4_moe_text" and text["split_ngram_parts"] == PARTS
            and text.pop("ple_embedding_dtype", None) == "float8_e4m3fn"
            and text == original["text_config"] and config["vision_config"] == original["vision_config"]
            and config["quantization_config"]["quant_method"] == "compressed-tensors",
            "Expected matching Qwen4 QAT and original BF16 configurations")
    for name in ("tiktoken.model", "tokenizer_config.json"):
        require((qat / name).read_bytes() == (bf16 / name).read_bytes(), f"Different {name}")
    packed, source = catalog(qat), catalog(bf16)
    for field, size in HASH_FIELDS:
        a, b = packed[PLE + field], source[PLE + field]
        require(a.shape == b.shape == (size,) and a.dtype == b.dtype == "I64"
                and a.transfer() == b.transfer(), f"PLE hash mismatch for {field}")
    rows = {f"{TABLE}shard_{i}.weight" for i in range(PARTS)}
    for tensors, dtype, extra in ((packed, "F8_E4M3", {SCALE}), (source, "BF16", set())):
        require({k for k in tensors if k.startswith(TABLE)} == rows | extra,
                "Unexpected engram tensor set")
        for k in rows:
            require(tensors[k].shape == ROWS and tensors[k].dtype == dtype, f"Invalid {dtype} {k}")
    require(packed[SCALE].dtype == "BF16" and packed[SCALE].shape == (1,), "Invalid FP8 scale")
    out = fuse_experts({k: v for k, v in packed.items() if not k.startswith(TABLE)})
    require(any(k.endswith("_packed") for k in out) and any(k.startswith("mtp.") for k in out)
            and any(k.startswith("model.visual.") for k in out), "Missing packed experts, MTP or vision")
    out.update((k, v) for k, v in source.items() if k in rows)
    return config, out


def select_table(source):
    text = read_json(source / "config.json")["text_config"]
    require(text.get("model_type") == "qwen4_moe_text" and text["split_ngram_parts"] == PARTS,
            "Expected a Qwen4 checkpoint")
    tensors = catalog(source)
    rows = {f"{TABLE}shard_{i}.weight" for i in range(PARTS)}
    require({key for key in tensors if key.startswith(TABLE)} == rows,
            "Expected an unscaled BF16 engram table")
    for key in rows:
        require(tensors[key].dtype == "BF16" and tensors[key].shape == ROWS, f"Invalid BF16 {key}")
    for field, size in HASH_FIELDS:
        key = PLE + field
        require(key in tensors and tensors[key].dtype == "I64" and tensors[key].shape == (size,),
                f"Invalid hash metadata for {field}")
        rows.add(key)
    return {"text_config": text}, {k: v for k, v in tensors.items() if k in rows}


def groups(tensors):
    group, size = {}, 0
    for key, t in tensors.items():
        # Keep the table in separate shards so no row crosses a sector.
        if group and (size + t.size > SHARD_BYTES or
                      key.startswith(TABLE) != next(iter(group)).startswith(TABLE)):
            yield group
            group, size = {}, 0
        group[key] = t
        size += t.size
    if group:
        yield group


def write_shard(path, group, change=CHANGE):
    header = {"__metadata__": {"format": "pt", "modification": change}}
    offset = 0
    for key, t in group.items():
        header[key] = dict(dtype=t.dtype, shape=t.shape, data_offsets=[offset, offset + t.size])
        offset += t.size
    data = json.dumps(header, separators=(",", ":")).encode()
    alignment = 4096 if next(iter(group)).startswith(TABLE) else 8
    data += b" " * (-(8 + len(data)) % alignment)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(data)))
        f.write(data)
        hashes = {key: t.transfer(f) for key, t in group.items()}
        f.flush()
        os.fsync(f.fileno())
    return hashes


def assets(qat, bf16, dest):
    names = list(ASSETS)
    if (qat / "tokenizer-compat").is_dir():
        (dest / "tokenizer-compat").mkdir()
        names.extend("tokenizer-compat/" + f for f in COMPAT)
    for root, prefix in ((qat, "QAT"), (bf16, "BF16")):
        for name in ("README.md", "NOTICE", "NOTICE.txt", "LICENSE"):
            if (root / name).is_file() and not (name == "LICENSE" and root == qat):
                shutil.copyfile(root / name, dest / f"{prefix}-{name}")
    for name in names:
        shutil.copyfile(qat / name, dest / name)
    (dest / "README.md").write_text(CARD, encoding="utf-8")


def stitch(qat, bf16, output):
    """Omit the QAT input to copy just the BF16 engram data."""
    require(not os.path.lexists(output), "Output already exists")
    require(all(not output.resolve().is_relative_to(p.resolve()) for p in (qat, bf16) if p is not None),
            "Output must be outside the source directories")
    config, tensors = select_table(bf16) if qat is None else select(qat, bf16)
    change = TABLE_COPY if qat is None else CHANGE
    total = sum(t.size for t in tensors.values())
    require(shutil.disk_usage(output.parent).free > total + (128 << 20), "Insufficient disk space")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stitch-") as tmp:
        dest = Path(tmp)
        if qat is not None:
            assets(qat, bf16, dest)
        write_json(dest / "config.json", config)
        mapping, hashes = {}, {}
        shards = list(groups(tensors))
        for i, group in enumerate(shards, 1):
            name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            hashes.update(write_shard(dest / name, group, change))
            mapping.update(dict.fromkeys(group, name))
            print(f"Wrote {name}", flush=True)
        write_json(dest / INDEX, dict(metadata=dict(total_size=total, modification=change),
                                      weight_map=mapping))
        print("Checking every tensor against its source SHA-256", flush=True)
        output_tensors = catalog(dest)
        require(output_tensors.keys() == tensors.keys(), "Output key mismatch")
        for key, t in output_tensors.items():
            original = tensors[key]
            require(t.dtype == original.dtype and t.shape == original.shape
                    and t.transfer() == hashes[key], f"Output verification failed for {key}")
        require(not os.path.lexists(output), "Output already exists")
        dest.rename(output)
    print(f"Verified {len(tensors):,} tensors, {total:,} payload bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--qat", type=Path, help="Packed QAT model to combine with the BF16 table")
    mode.add_argument("--engrams-only", action="store_true", help="Write only the table and its lookup metadata")
    parser.add_argument("--bf16", type=Path, required=True, help="Original BF16 or combined checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stitch(args.qat, args.bf16, args.output)
