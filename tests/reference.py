"""Fixed synthetic prompt checks.

Run with the fixed synthetic 'probe' output on stdin, or pass the path to
its output. No checkpoint Python is imported. Keep intermediates in memory.
"""
import argparse
import json
from pathlib import Path
import sys
import tomllib

import torch
import torch.nn.functional as F

torch.set_num_threads(6)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", type=Path)
parser.add_argument("trace", type=Path, nargs="?")
parser.add_argument("--match-sm86", action="store_true",
                    help="Reproduce scalar SM86 reductions and require exact routes and logits")
parser.add_argument("--count", type=int, default=1, choices=range(1, 5),
                    help="Number of synthetic input tokens, matching probe --count")
args = parser.parse_args()
tokens = [760, 2614, 315, 9822][:args.count]
if args.count != 1 and not args.match_sm86:
    parser.error("Multi-position oracle requires --match-sm86")
ordered = args.match_sm86
params = tomllib.loads(args.config.read_text())
trace = bytearray(args.trace.read_bytes() if args.trace else sys.stdin.buffer.read())
assert len(trace) == 40*4 + 320*4 + 248320*4
native_rms = torch.frombuffer(trace, dtype=torch.float32, count=40)
native_routes = torch.frombuffer(trace, dtype=torch.int32, count=320, offset=160).view(40, 8)
native_logits = torch.frombuffer(trace, dtype=torch.float32, offset=1440)


class Weights:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.mapping = json.loads((self.directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def get(self, name, start=None, count=1):
        shard = self.mapping[name]
        if shard not in self.files:
            f = (self.directory / shard).open("rb")
            size = int.from_bytes(f.read(8), "little")
            self.files[shard] = (f, size + 8, json.loads(f.read(size)))
        f, offset, header = self.files[shard]
        info = header[name]
        shape = info["shape"]
        lo, hi = info["data_offsets"]
        if start is not None:
            stride = (hi - lo) // shape[0]
            lo += stride * start
            hi = lo + count * stride
            shape = [count, *shape[1:]]
        f.seek(offset + lo)
        dtype = {"I32": torch.int32, "I64": torch.int64, "BF16": torch.bfloat16,
                 "F8_E4M3": torch.float8_e4m3fn}[info["dtype"]]
        return torch.frombuffer(bytearray(f.read(hi - lo)), dtype=dtype).reshape(shape)


model = Weights(params["model"])
fp8_engrams = params.get("engram_format", "bf16") == "fp8"
table = model if fp8_engrams or "engrams" not in params else Weights(params["engrams"])
base = "model.language_model."
prefix = base


def get(name):
    return model.get(prefix + name)


# Only the order-matched check uses GPU elementary functions. The matrix
# products, unpacking, selection and recurrence remain independent CPU code.
def sigmoid(x):
    return torch.sigmoid(x.cuda()).cpu() if ordered else x.sigmoid()


def rsqrt(x):
    return torch.rsqrt(x.cuda()).cpu()


def silu(x):
    return F.silu(x.cuda()).cpu() if ordered else F.silu(x)


def bf(x):
    return x.bfloat16().float()


def reduce32(x):
    for stride in (16, 8, 4, 2, 1):
        x = x[..., :stride] + x[..., stride:2*stride]
    return x[..., 0]


def dot(w, x):
    if not ordered:
        return w.float() @ x.flatten()
    # Assign successive columns to 32 lanes as in the scalar CUDA path.
    tiles = w.float().reshape(-1, x.numel() // 32, 32)
    inputs = x.reshape(-1, 32)
    accum = torch.zeros_like(tiles[:, 0])
    for i in range(tiles.shape[1]):
        accum.addcmul_(tiles[:, i], inputs[i])
    return reduce32(accum)


def linear(name, x):
    return bf(dot(get(name + ".weight"), x))


def norm(x, name):
    scale = get(name + ".weight").float().view_as(x) + 1
    if not ordered:
        return bf(F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6) * scale)
    partial = torch.zeros_like(x[:, :256])
    for piece in x.split(256, dim=-1):
        partial.addcmul_(piece, piece)
    sq = reduce32(F.pad(reduce32(partial.view(4, 8, 32)), (0, 24)))
    return bf(x * rsqrt(sq[:, None] / 2048 + 1e-6) * scale)


def mix(x, name):
    r = norm(x, name + "hc_norm")
    t = bf(silu(linear(name + "input_mix_weight_down", r) / 4))
    g = bf(sigmoid(linear(name + "input_mix_weight_up", t))).view_as(r)
    return bf(bf(g * r).mean(0)), r


def inject(x, r, y, name):
    weights = bf(sigmoid(linear(name + "block_inject_weight", r) / 4))
    return bf(x + bf(2 * weights[:, None] * y))


def convolve(x, weight, dilation):
    # Use an explicit list, independent of the device circular buffer.
    history.append(x)
    result = torch.zeros_like(x)
    for tap in range(4):
        pos = len(history) - 1 - (3 - tap) * dilation
        if pos >= 0:
            result.addcmul_(history[pos], weight[:, 0, tap].reshape_as(x))
    return bf(silu(bf(result)))


def ple(x, pos):
    path = prefix + "ple.ple_embedding."
    a, b, c = table.get(path + "layer_multipliers").flatten().tolist()
    offsets = table.get(path + "ngram_heads_offsets").flatten().tolist()
    sizes = table.get(path + "ngram_heads_vocab_sizes").flatten().tolist()
    token = tokens[pos]
    previous = tokens[pos - 1] if pos else 248044
    older = tokens[pos - 2] if pos >= 2 else 248044
    rows = []
    for i, (o, size) in enumerate(zip(offsets, sizes)):
        h = token * a ^ previous * b ^ (older * c if i >= 8 else 0)
        h = (h + 2**63) % 2**64 - 2**63
        shard, row = divmod(h % size + o, 1250028)
        rows.append(table.get(path + f"ngram_embedding.shard_{shard}.weight", row))
    if fp8_engrams:
        scale = table.get(path + "ngram_embedding.weight_scale").float()
        rows = [(r.float() * scale).bfloat16() for r in rows]
    emb = torch.cat(rows).flatten().float()
    k = norm(linear("ple.key_proj", emb).view_as(x), "ple.norm_key")
    q = norm(x, "ple.norm_query")
    s = bf(bf(bf(q * k).sum(-1)) / 2048**0.5)
    gate = bf(sigmoid(s.sign() * bf(s.abs().clamp_min(1e-6).sqrt())))
    z = bf(linear("ple.value_proj", emb) * gate[:, None])
    w = get("ple.conv1d.weight").float()
    return bf(x + bf(z + convolve(norm(z, "ple.norm_conv"), w, 3)))


def block_sum(x):
    lanes = reduce32(x.reshape(*x.shape[:-1], -1, 32))
    return reduce32(F.pad(lanes, (0, 32 - lanes.shape[-1])))


def rotate(x, name, position):
    scale = rsqrt(block_sum(x.square())[:, None] / 256 + 1e-6)
    y = bf(x * scale * (1 + get("self_attn." + name + "_norm.weight").float()))
    angle = position * torch.pow(10000000., -torch.arange(32, device="cuda").float() / 32.)
    c, s = bf(angle.cos().cpu()), bf(angle.sin().cpu())
    left, right = y[:, :32], y[:, 32:64]
    return bf(torch.cat((bf(left * c) - bf(right * s),
                         bf(right * c) + bf(left * s), y[:, 64:]), dim=-1))


def causal(x, query, value):
    key = linear("self_attn.k_proj", x).view(2, 256)
    pos = len(kv)
    q = rotate(query, "q", pos)
    kv.append((rotate(key, "k", pos), value))
    scores = torch.stack([block_sum(q * k.repeat_interleave(8, 0)) for k, _ in kv]) / 16
    scores = bf(scores)
    probs = torch.exp((scores - scores.amax(0)).cuda()).cpu()
    probs = bf(probs / sum(probs.unbind(0)))
    out = torch.zeros_like(q)
    for prob, (_, v) in zip(probs, kv):
        out.addcmul_(v.repeat_interleave(8, 0), prob[:, None])
    return bf(out)


def attention(x, full):
    if full:
        q_gate = linear("self_attn.q_proj", x).view(16, 512)
        v = linear("self_attn.v_proj", x).view(2, 256)
        out = causal(x, q_gate[:, :256], v) if len(tokens) > 1 else v.repeat_interleave(8, 0)
        return linear("self_attn.o_proj", bf(out * bf(sigmoid(q_gate[:, 256:]))))
    p = "linear_attn."
    qkv = linear(p + "in_proj_qkv", x)
    q, k, v = convolve(qkv, get(p + "conv1d.weight").float(), 1).view(-1, 128).split([16, 16, 32])
    beta = bf(sigmoid(linear(p + "in_proj_b", x)))
    z = linear(p + "in_proj_z", x).view(32, 128)
    weight = get(p + "norm.weight").float()
    if not ordered:
        cos = (q*k).sum(-1) / ((q.square().sum(-1)+1e-6)*(k.square().sum(-1)+1e-6)).sqrt()
        y = bf(v * (beta*cos.repeat_interleave(2)/128**0.5)[:, None])
        return linear(p + "out_proj", bf(bf(bf(F.rms_norm(y, (128,), eps=1e-6)) * weight) * z.sigmoid()))

    def squares(x):
        lanes = reduce32(x.square().reshape(-1, 4, 32))
        return reduce32(F.pad(lanes, (0, 28)))[:, None]

    # Even with zero initial state the native path forms the outer product
    # before it projects onto q. Collapsing it to a cosine changes rounding.
    q = (q * rsqrt(squares(q) + 1e-6)) * (128**-0.5)
    k = k * rsqrt(squares(k) + 1e-6)
    k = k.repeat_interleave(2, 0)
    q = q.repeat_interleave(2, 0)
    if len(history) > 1:
        a = linear(p + "in_proj_a", x)
        u = (a + get(p + "dt_bias").float()).cuda()
        log_a = get(p + "A_log").float().cuda()
        delta = u.clamp_min(0) + torch.log1p(torch.exp(-u.abs()))
        decay = torch.exp(-torch.exp(log_a) * delta).cpu()
        state.mul_(decay[:, None, None])
        partial = torch.zeros(32, 8, 128)
        for i in range(0, 128, 8):
            partial.addcmul_(state[:, i:i+8], k[:, i:i+8, None])
        v = v - sum(partial.unbind(1))
    updates = v * beta[:, None]
    state.add_(k[:, :, None] * updates[:, None, :])
    partial = torch.zeros(32, 8, 128)
    for i in range(0, 128, 8):
        partial.addcmul_(state[:, i:i+8], q[:, i:i+8, None])
    y = bf(sum(partial.unbind(1)))
    y = bf(bf(y * rsqrt(squares(y) / 128 + 1e-6)) * weight) * sigmoid(z)
    return linear(p + "out_proj", bf(y))


def unpack(words, bits, width):
    # Expand individual bits then regroup, independent of the CUDA cross-word shifts.
    raw = words.unsqueeze(-1).bitwise_right_shift(torch.arange(32, dtype=torch.int32)) & 1
    return (raw.reshape(-1, width, bits) * (1 << torch.arange(bits, dtype=torch.int32))).sum(-1, dtype=torch.int32)


def expert(kind, idx, x):
    name = prefix + "mlp.experts." + kind + "_proj"
    w, scale, zero = (model.get(name + "_" + k, idx)[0] for k in ("packed", "scale", "zero_point"))
    bits = w.shape[-1]*32 // x.numel()
    a = unpack(w, bits, x.numel()).view(*scale.shape, -1)
    z = unpack(zero.T, bits, scale.shape[0]).T
    w = bf((a - z.unsqueeze(-1)) * scale.float().unsqueeze(-1)).flatten(1)
    if ordered and kind == "down":
        return bf(dot(w[:, :256], x[:256]) + dot(w[:, 256:], x[256:]))
    return bf(dot(w, x))


def mlp(x):
    p = "mlp.shared_expert."
    gate = bf(sigmoid(linear("mlp.shared_expert_gate", x)))
    act = bf(silu(linear(p + "gate_proj", x)))
    shared = bf(linear(p + "down_proj", bf(act * linear(p + "up_proj", x))) * gate)
    scores = bf(dot(get("mlp.gate.weight"), x))
    ranked = scores.argsort(descending=True, stable=True)[:8]
    probs = scores[ranked].softmax(0)
    if ordered:
        probs = torch.exp((scores[ranked] - scores[ranked[0]]).cuda()).cpu()
        probs /= sum(probs.unbind())
    ids, order = ranked.sort()
    out = torch.zeros_like(shared)
    for idx, weight in zip(ids.tolist(), bf(probs[order])):
        g, u = expert("gate_up", idx, x).chunk(2)
        vec = expert("down", idx, bf(bf(silu(g)) * u))
        out = bf(out + bf(vec * weight))
    return bf(shared + out), ids


residuals = [model.get(base + "embed_tokens.weight", token).float().repeat(4, 1)
             for token in tokens]
matches, shared, max_error = 0, 0, 0
for layer in range(40):
    prefix = base + f"layers.{layer}."
    history, kv = [], []
    state = torch.zeros(32, 128, 128)
    if layer == 1:
        residuals = [ple(x, pos) for pos, x in enumerate(residuals)]
        history = []
    a, m = "attn_hyper_connection.", "mlp_hyper_connection."
    for pos, x in enumerate(residuals):
        y, r = mix(x, a)
        x = inject(x, r, attention(y, layer % 4 == 3), a)
        y, r = mix(x, m)
        block, ids = mlp(y)
        x = inject(x, r, block, m)
        residuals[pos] = x
    rms = x.square().mean().sqrt().item()
    error = abs(native_rms[layer].item()/rms - 1)
    max_error = max(max_error, error)
    matches += (ids == native_routes[layer]).sum().item()
    shared += len(set(ids.tolist()).intersection(native_routes[layer].tolist()))
    if layer < 3 or layer % 10 == 9:
        print(f"layer={layer} rms_rel_error={error:.6g} ordered_routes={matches}/{8*(layer+1)}", flush=True)
prefix = base
x, _ = mix(x, "hyper_connection_mixer.")
logits = torch.cat([dot(model.get("lm_head.weight", i, 4096 if i+4096 <= 248320 else 248320-i), x)
                    for i in range(0, 248320, 4096)])
cos = F.cosine_similarity(logits.double(), native_logits.double(), 0).item()
print(f"max_rms_relative_error={max_error:.6g} logits_cosine={cos:.8f} max_logit_delta={(native_logits-logits).abs().max():.6g}")
print(f"shared_experts={shared}/320 ordered_experts={matches}/320")
print(f"cpu_top1={logits.argmax()} cuda_top1={native_logits.argmax()}")
assert logits.argmax() == native_logits.argmax()
if ordered:
    if matches != 320 or not torch.equal(logits, native_logits):
        raise AssertionError("Scalar arithmetic mismatch on fixed probe")
    print("All 320 ordered routes and 248320 logits match")
