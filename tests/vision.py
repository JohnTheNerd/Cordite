"""Compare all merged patches with a float32 CPU implementation on a fixed non-square image.
Run under scripts/guarded.sh.
"""
import io
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch.nn import functional as F

binary, config = sys.argv[1:]
root = Path(tomllib.loads(Path(config).read_text())["model"])
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
h, w = 16, 20
y, x = np.indices((h * 16, w * 16))
pixels = np.stack((x, y, 9 * (x // 5 + y // 6)), axis=-1).astype(np.uint8)
buf = io.BytesIO()
Image.fromarray(pixels).save(buf, "PNG")
native = subprocess.check_output([binary, config], input=buf.getvalue())
torch.set_num_threads(6)
actual = torch.frombuffer(bytearray(native), dtype=torch.bfloat16).float().view(-1, 2048)


def weight(name):
    key = "model.visual." + name
    with safe_open(root / index[key], framework="pt", device="cpu") as source:
        return source.get_tensor(key).float()


def bf(v):
    return v.bfloat16().float()


def linear(key, value):
    return bf(F.linear(value, weight(key + ".weight").flatten(1), weight(key + ".bias")))


def norm(key, value):
    return bf(F.layer_norm(value, (1152,), weight(key + ".weight"), weight(key + ".bias"), 1e-6))


def reorder(value):
    return value.reshape(h // 2, 2, w // 2, 2, -1).transpose(1, 2).reshape(h * w, -1)


img = bf(torch.from_numpy(pixels).float() / 127.5 - 1)
patches = img.reshape(h, 16, w, 16, 3).permute(0, 2, 4, 1, 3).unsqueeze(3).expand(-1, -1, -1, 2, -1, -1)
state = linear("patch_embed.proj", reorder(patches))
grid = weight("pos_embed.weight").T.reshape(1, 1152, 48, 48)
pos = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=True)
state = bf(state + bf(reorder(pos[0].permute(1, 2, 0))))
coords = reorder(torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"), -1))
angle = (coords.float().unsqueeze(-1) * 10000 ** (-torch.arange(18).float() / 18)).reshape(h * w, 1, 36)


def rotate(v):
    a, b = v.chunk(2, -1)
    return bf(torch.cat([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()], -1))


for i in range(27):
    layer = f"blocks.{i}."
    qkv = linear(layer + "attn.qkv", norm(layer + "norm1", state))
    q, k, v = qkv.view(-1, 3, 16, 72).unbind(1)
    scores = torch.einsum("ihd,jhd->hij", rotate(q), rotate(k)) / (72 ** .5)
    attention = bf(torch.einsum("hij,jhd->ihd", scores.softmax(-1), v).reshape(-1, 1152))
    state = bf(state + linear(layer + "attn.proj", attention))
    mid = linear(layer + "mlp.linear_fc1", norm(layer + "norm2", state))
    state = bf(state + linear(layer + "mlp.linear_fc2", bf(F.gelu(mid, approximate="tanh"))))
mid = linear("merger.linear_fc1", norm("merger.norm", state).reshape(-1, 4608))
expected = linear("merger.linear_fc2", bf(F.gelu(mid)))
cos = F.cosine_similarity(expected, actual)
print("patches", len(cos), "mean cosine", cos.mean().item(), "min cosine", cos.min().item(),
      "relative L2", float((expected - actual).norm() / expected.norm()))
assert torch.isfinite(actual).all() and cos.mean() > .99 and cos.min() > .95
