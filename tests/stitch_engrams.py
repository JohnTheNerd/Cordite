"""Exercise a miniature export with the same keys and dtypes as the real PLE table."""
import json
import io
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stitch_engrams as export


def fixture(root, packed):
    root.mkdir()
    for name in export.ASSETS:
        (root / name).write_text(name)
    (root / "private.toml").write_text("placeholder")
    text = dict(model_type="qwen4_moe_text", split_ngram_parts=128)
    config = dict(text_config=text, vision_config={})
    if packed:
        config["quantization_config"] = dict(quant_method="compressed-tensors")
        text["ple_embedding_dtype"] = "float8_e4m3fn"
    export.write_json(root / "config.json", config)
    tensors = {}
    data = bytearray()

    def add(key, dtype, shape, payload):
        start = len(data)
        data.extend(payload)
        tensors[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    for field, n in [("layer_multipliers", 3), ("ngram_heads_offsets", 16), ("ngram_heads_vocab_sizes", 16)]:
        add(export.PLE + field, "I64", [n], bytes(8 * n))
    for i in range(128):
        add(export.TABLE + f"shard_{i}.weight", "F8_E4M3" if packed else "BF16",
            [2, 4], bytes([i]) * (8 if packed else 16))
    if packed:
        add(export.SCALE, "BF16", [1], b"xx")
        add("layer.gate_up_proj_packed", "I32", [1], b"abcd")
    for key in ("model.visual.a", "mtp.b", "lm_head.weight"):
        add(key, "BF16", [1], b"ab" if packed else b"cd")
    header = json.dumps(tensors).encode()
    header += b" " * (-len(header) % 8)
    name = "part.safetensors"
    (root / name).write_bytes(struct.pack("<Q", len(header)) + header + data)
    export.write_json(root / export.INDEX, dict(weight_map=dict.fromkeys(tensors, name)))


class Stitch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.qat, self.bf16, self.dest = (Path(tmp.name) / p for p in ("qat", "bf16", "out"))
        fixture(self.qat, True)
        fixture(self.bf16, False)
        for attr, value in (("ROWS", (2, 4)), ("SHARD_BYTES", 850)):
            p = patch.object(export, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def run_export(self):
        export.stitch(self.qat, self.bf16, self.dest)

    def test_split_experts(self):
        prefix = "model.language_model.layers.0.mlp.experts."
        for bits, group in ((4, 64), (4, 128), (5, 128)):
            tensors = {}
            src = self.qat / "parts"
            with src.open("wb") as f:
                for i in sorted(range(12), key=str):
                    for j, proj in enumerate(("gate", "up", "down")):
                        rows, width = (2048, 512) if j == 2 else (512, 2048)
                        for suffix, dtype, shape in (
                            ("packed", "I32", (rows, width * bits // 32)),
                            ("scale", "BF16", (rows, width // group)),
                            ("zero_point", "I32", (rows * bits // 32, width // group)),
                        ):
                            key = f"{prefix}{i}.{proj}_proj.weight_{suffix}"
                            size = math.prod(shape) * export.WIDTH[dtype]
                            tensors[key] = export.Tensor(src, f.tell(), size, dtype, shape)
                            f.write(bytes([3 * i + j]) * size)
            joined = export.fuse_experts(tensors, layers=1, experts=12)
            self.assertEqual(len(joined), 6)
            self.assertIs(export.fuse_experts(joined), joined)
            for key, tensor in joined.items():
                out = io.BytesIO()
                tensor.transfer(out)
                self.assertEqual(out.tell(), tensor.size)
                order = (2,) if "down_proj" in key else (0, 1)
                values = [3 * i + j for i in range(12) for j in order]
                self.assertEqual(out.getvalue()[::tensor.size // len(values)], bytes(values))
            with self.assertRaises(ValueError):
                export.fuse_experts({**joined, **tensors}, layers=1, experts=12)
            del tensors[prefix + "10.down_proj.weight_zero_point"]
            with self.assertRaises(ValueError):
                export.fuse_experts(tensors, layers=1, experts=12)

    def test_complete(self):
        self.run_export()
        a, b, c = map(export.catalog, (self.qat, self.bf16, self.dest))
        notice = export.read_json(self.dest / export.INDEX)["metadata"]["modification"]
        self.assertIn("BF16", notice)
        self.assertNotIn("Cordite", notice)
        for path in {tensor.path for tensor in c.values()}:
            with path.open("rb") as f:
                length, = struct.unpack("<Q", f.read(8))
                self.assertEqual(json.loads(f.read(length))["__metadata__"]["modification"], notice)
        self.assertEqual(c.keys(), a.keys() - {export.SCALE})
        self.assertGreater(len({t.path for t in c.values()}), 1)
        engrams = {t.path for k, t in c.items() if k.startswith(export.TABLE)}
        self.assertFalse(engrams.intersection(t.path for k, t in c.items() if not k.startswith(export.TABLE)))
        for path in engrams:
            self.assertEqual(min(t.offset for t in c.values() if t.path == path) % 4096, 0)
        for key, t in c.items():
            ref = (b if key.startswith(export.TABLE) else a)[key]
            self.assertEqual((t.dtype, t.shape, t.transfer()), (ref.dtype, ref.shape, ref.transfer()))
        self.assertFalse((self.dest / "private.toml").exists())
        conf = export.read_json(self.dest / "config.json")
        self.assertNotIn("ple_embedding_dtype", conf["text_config"])
        self.assertIn("quantization_config", conf)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_export()

    def test_hash_mismatch(self):
        t = export.catalog(self.bf16)[export.PLE + "layer_multipliers"]
        with t.path.open("r+b") as f:
            f.seek(t.offset)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.run_export()

    def test_table_copy(self):
        self.run_export()
        source = export.catalog(self.dest)
        copy = self.dest.parent / "table"
        export.stitch(None, self.dest, copy)
        table = export.catalog(copy)
        self.assertEqual(len(table), 131)
        self.assertEqual(table.keys(), {k for k in source if k.startswith(export.PLE)})
        self.assertEqual(export.read_json(copy / "config.json")["text_config"],
                         export.read_json(self.dest / "config.json")["text_config"])
        self.assertFalse((copy / "tiktoken.model").exists())
        for key, t in table.items():
            self.assertEqual(t.transfer(), source[key].transfer())
            if key.startswith(export.TABLE):
                self.assertEqual(min(a.offset for a in table.values() if a.path == t.path) % 4096, 0)
        self.assertEqual(export.catalog(self.dest), source)
        with self.assertRaisesRegex(ValueError, "already exists"):
            export.stitch(None, self.dest, copy)

    def test_table_copy_rejects_fp8(self):
        with self.assertRaisesRegex(ValueError, "unscaled BF16"):
            export.stitch(None, self.qat, self.dest)
        self.assertFalse(self.dest.exists())

    def test_table_copy_rejects_missing_metadata(self):
        tensors = export.catalog(self.bf16)
        del tensors[export.PLE + "layer_multipliers"]
        with patch.object(export, "catalog", return_value=tensors):
            with self.assertRaisesRegex(ValueError, "hash metadata"):
                export.stitch(None, self.bf16, self.dest)

    def test_incompatible(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            export.stitch(self.qat, self.bf16, self.qat / "sub")
        with self.assertRaisesRegex(ValueError, "configurations"):
            export.stitch(self.bf16, self.qat, self.dest)
        (self.bf16 / "tiktoken.model").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "tiktoken"):
            self.run_export()

    def test_truncated(self):
        with (self.bf16 / "part.safetensors").open("r+b") as f:
            f.truncate(f.seek(0, 2) - 1)
        with self.assertRaisesRegex(ValueError, "extent"):
            self.run_export()

    def test_bad_shard(self):
        export.write_json(self.qat / export.INDEX, dict(weight_map={"a": "../part.safetensors"}))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            self.run_export()

    def test_corruption_before_readback(self):
        writer = export.write_shard

        def corrupt(path, group, change):
            hashes = writer(path, group, change)
            with path.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"!")
            return hashes

        with patch.object(export, "write_shard", corrupt):
            with self.assertRaisesRegex(ValueError, "verification failed"):
                self.run_export()
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.dest.parent.glob(".stitch-*")))


if __name__ == "__main__":
    unittest.main()
