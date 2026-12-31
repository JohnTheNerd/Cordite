"""Offline layer streaming for tests/quality.py."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from release import check, report

BASE = "model.language_model."
TABLE = BASE + "layers.1.ple.ple_embedding.ngram_embedding."


def unpack(words, bits, width):
    """Little-endian INT4/5, including values straddling adjacent words."""
    check(bits in (4, 5) and words.shape[-1] * 32 == bits * width, "Unexpected packed shape")
    offset = torch.arange(width, device=words.device, dtype=torch.int32) * bits
    i, shift = offset // 32, offset % 32
    low = words.index_select(-1, i)
    high = words.index_select(-1, (i + 1).clamp_max(words.shape[-1] - 1))
    # Widen before shifting to avoid sign extension and shifts by the word size.
    return ((((low.long() & 0xffffffff) >> shift) | (high.long() << (32 - shift)))
            & ((1 << bits) - 1)).int()


class Weights:
    def __init__(self, path, packed=False):
        self.root = Path(path)
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.packed = packed

    def get(self, name, device="cuda"):
        with safe_open(self.root / self.map[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).to(device)

    def expert(self, name, shape):
        words, scale, zero = (self.get(name + "_" + suffix)
                              for suffix in ("packed", "scale", "zero_point"))
        experts, rows, width = shape
        bits = words.shape[-1] * 32 // width
        z = unpack(zero.transpose(-1, -2), bits, rows).transpose(-1, -2)
        check(z.shape == scale.shape, "Zero point and scale mismatch")
        result = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        for start in range(0, experts, 8):
            part = slice(start, start + 8)
            raw = unpack(words[part], bits, width).reshape(*scale[part].shape, -1)
            restored = (raw - z[part, ..., None]) * scale[part, ..., None].float()
            result[part].copy_(restored.flatten(-2))
        return result

    def load(self, module, prefix):
        values = {}
        for short, value in module.state_dict().items():
            name = prefix + short
            if name == TABLE + "weight":
                continue
            if self.packed and short in ("mlp.experts.down_proj", "mlp.experts.gate_up_proj"):
                values[short] = self.expert(name, value.shape)
            else:
                values[short] = self.get(name)
        missing, extra = module.load_state_dict(values, strict=False, assign=True)
        check(not extra and all(prefix + key == TABLE + "weight" for key in missing),
              "Unexpected layer parameters")
        return module.eval()


def gather(table, ids):
    # Keep the reference model's hash and convolution. Replace only its
    # giant embedding lookup with row reads from the selected checkpoint.
    flat = ids.flatten().cpu()
    result = torch.empty(len(flat), 128, dtype=torch.bfloat16)
    shards = flat // 1250028
    if table.packed:
        scale = table.get(TABLE + "weight_scale", "cpu").float()
    for shard in shards.unique().tolist():
        matrix = table.get(TABLE + f"shard_{shard}.weight", "cpu")
        index = torch.where(shards == shard)[0]
        offsets = flat[index] % 1250028
        if table.packed:
            check(matrix.dtype == torch.float8_e4m3fn, "Unexpected packed engram dtype")
            selected = matrix.view(torch.uint8)[offsets].view(torch.float8_e4m3fn)
            result[index] = (selected.float() * scale).bfloat16()
        else:
            result[index] = matrix[offsets]
    return result.view(*ids.shape, 128).to(ids.device)


@torch.inference_mode()
def forward(path, original, prompts, fixtures, packed, letters, *, capture=False, batch_tokens=8192,
            fp8_engrams=False):
    from transformers.models.qwen4_exp import modeling_qwen4_exp as q

    check(not capture or not fixtures, "Layer comparisons require independent prefixes")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = Weights(path, packed)
    table = weights if packed and fp8_engrams else Weights(original)
    cfg = q.Qwen4ExpTextConfig(**json.loads((Path(original) / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    rotary = q.Qwen4ExpTextRotaryEmbedding(cfg).cuda()
    inputs = []
    embedding = weights.get(BASE + "embed_tokens.weight")
    # Right padding cannot influence earlier positions. Read only the last
    # real question position. Both teacher-forced sources have equal lengths.
    if fixtures:
        batches = [prompts, [prefix + labels[:-1] for prefix, labels in fixtures]]
    else:
        # Bucket by length and cap temporary attention and expert buffers.
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
        batches = []
        for idx in order:
            prompt = prompts[idx]
            if not batches or (len(batches[-1]) + 1) * len(batches[-1][0]) > batch_tokens:
                batches.append([])
            batches[-1].append(prompt)
    for batch in batches:
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(p) for p in batch], batch_first=True).cuda()
        n = ids.shape[1]
        check(n <= 2048, "Reference is limited to short, dense contexts")
        x = embedding[ids].repeat(1, 1, cfg.hc_count)
        positions = torch.arange(n, device="cuda").expand(3, len(batch), n)
        mask = torch.full((1, 1, n, n), -torch.inf, device="cuda", dtype=x.dtype).triu(1)
        inputs.append([ids, rotary(x, positions), mask.expand(len(batch), 1, n, n), x])
    del embedding
    if capture:
        hidden = torch.empty((len(prompts), cfg.num_hidden_layers, cfg.hidden_size * cfg.hc_count),
                             dtype=torch.float32, device="cpu")
        routes = torch.empty((len(prompts), cfg.num_hidden_layers, cfg.num_experts_per_tok),
                             dtype=torch.int32, device="cpu")
    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = q.Qwen4ExpTextDecoderLayer(cfg, i)
        weights.load(layer, BASE + f"layers.{i}.")
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding.forward = lambda ids: gather(table, ids)
        if capture:
            selected = []
            hook = layer.mlp.gate.register_forward_hook(
                lambda mod, args, output: selected.append(output[2]))
            start = 0
        for batch, group in zip(batches, inputs):
            ids, rope, mask, x = group
            group[3] = layer(x, position_embeddings=rope, attention_mask=mask, ple_input_ids=ids)
            if capture:
                check(len(selected) == 1, "Expected one expert routing result")
                last = [len(p) - 1 for p in batch]
                rows = list(range(len(batch)))
                dest = order[start:start + len(batch)]
                hidden[dest, i] = group[3][rows, last].float().cpu()
                picked = selected.pop().reshape(*ids.shape, cfg.num_experts_per_tok)
                routes[dest, i] = picked[rows, last].int().cpu()
                start += len(batch)
        if capture:
            hook.remove()
            check(start == len(prompts), "Incomplete reference batch")
        del layer
        if i % 10 == 9:
            report(stage="transformers", packed=packed, layers=i + 1,
                   peak_allocated_mib=torch.cuda.max_memory_allocated() >> 20)
    with torch.device("meta"):
        mixer = q.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    weights.load(mixer, BASE + "hyper_connection_mixer.")
    head = weights.get("lm_head.weight")
    if not fixtures:
        chunks = []
        for batch, group in zip(batches, inputs):
            last = [len(p) - 1 for p in batch]
            mixed = mixer(group[3][range(len(batch)), last].unsqueeze(1))
            scores = torch.nn.functional.linear(mixed, head).float().squeeze(1)
            chunks.append(scores.cpu() if capture else scores[:, letters.tolist()].cpu())
        ranked = torch.cat(chunks)[torch.tensor(order).argsort()]
        check(torch.isfinite(ranked).all().item(), "Non-finite choices")
        if capture:
            check(torch.isfinite(hidden).all().item(), "Non-finite layer activations")
            return hidden.numpy(), routes.numpy(), ranked.numpy()
        return ranked.numpy()
    last = [len(p) - 1 for p in prompts]
    arc = mixer(inputs[0][3][range(len(prompts)), last].unsqueeze(1))
    scores = torch.nn.functional.linear(arc, head).float().squeeze(1)
    check(torch.isfinite(scores).all().item(), "Non-finite reference logits")
    x = mixer(inputs[1][3][:, -len(fixtures[0][1]):])
    logits = torch.nn.functional.linear(x, head).float()
    greedy = scores.argmax(-1).cpu().numpy()
    ranked = letters[scores[:, letters.tolist()].argmax(-1).cpu().numpy()]
    return (greedy, ranked), logits.cpu().numpy()


@torch.inference_mode()
def model_forward(path, original, prompts, packed, *, batch_tokens=32768, choice_ids=None,
                  teacher_rows=0, score_batch=None, teacher_lengths=None, fp8_engrams=False):
    """Run Transformers with layer-wise weight offload.

    For variable teacher windows, pass each prefix followed by all but
    the last label. score_batch receives one original prompt index and
    its contiguous FP32 rows at a time, in length-bucketed order.
    """
    from transformers import AutoConfig, AutoModelForMultimodalLM
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = Weights(path, packed)
    table = weights if packed and fp8_engrams else Weights(original)
    cfg = AutoConfig.from_pretrained(original, local_files_only=True)
    check(cfg.model_type == "qwen4_moe", "Expected the original Qwen4 MoE config")
    with torch.device("meta"):
        model = AutoModelForMultimodalLM.from_config(
            cfg, attn_implementation="eager", experts_implementation="eager", dtype=torch.bfloat16)
    model.eval()
    text = model.model.language_model
    text.rotary_emb = Qwen4MoeTextRotaryEmbedding(text.config).cuda()
    weights.load(text.embed_tokens, BASE + "embed_tokens.")
    weights.load(text.hyper_connection_mixer, BASE + "hyper_connection_mixer.")
    weights.load(model.lm_head, "lm_head.")
    report(stage="model_forward", model=type(model).__name__, packed=packed,
           attention=text.config._attn_implementation, experts=text.config._experts_implementation,
           batch_tokens=batch_tokens)
    stream = teacher_lengths is not None
    if stream:
        check(not teacher_rows and choice_ids is None and callable(score_batch)
              and len(teacher_lengths) == len(prompts) > 0
              and all(0 < n <= min(256, len(p)) for n, p in zip(teacher_lengths, prompts)),
              "Invalid variable teacher windows")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    batches = []
    for ix in order:
        check(0 < len(prompts[ix]) <= min(2048, batch_tokens), "Unexpected prompt size")
        if (not batches or (stream and len(batches[-1]) >= 40)
                or (len(batches[-1]) + 1) * len(prompts[batches[-1][0]]) > batch_tokens):
            batches.append([])
        batches[-1].append(ix)
    capture = choice_ids is None and not teacher_rows and not stream
    if teacher_rows:
        check(choice_ids is None and len(batches) == 1 and 0 < teacher_rows <= 256
              and len(prompts) <= 2 and all(len(p) >= teacher_rows for p in prompts),
              "Invalid teacher window")
    elif capture:
        shape = (len(prompts), len(text.layers))
        hidden = torch.full((*shape, text.config.hidden_size * text.config.hc_count), torch.nan)
        routes = torch.full((*shape, text.config.num_experts_per_tok), -1, dtype=torch.int32)
        scores = torch.full((len(prompts), text.config.vocab_size), torch.nan)
    elif not stream:
        letters = torch.as_tensor(choice_ids, device="cuda", dtype=torch.long)
        choices = torch.full((len(prompts), len(letters)), torch.nan)
        greedy = torch.full((len(prompts),), -1, dtype=torch.long)

    def instrument(layer, i):
        def load(mod, args):
            weights.load(mod, BASE + f"layers.{i}.")
            if mod.ple is not None:
                mod.ple.ple_embedding.ngram_embedding.forward = lambda ids: gather(table, ids)

        def capture_routes(mod, args, output):
            chosen = output[2].reshape(*ids.shape, -1)
            routes[batch, i] = chosen[rows, last].int().cpu()

        def unload(mod, args, output):
            if capture:
                hidden[batch, i] = output[rows, last].float().cpu()
            mod.to("meta")
            if i % 10 == 9:
                report(stage="model_layers", packed=packed, batch=index, layers=i + 1,
                       peak_allocated_mib=torch.cuda.max_memory_allocated() >> 20)

        layer.register_forward_pre_hook(load)
        if capture:
            layer.mlp.gate.register_forward_hook(capture_routes)
        layer.register_forward_hook(unload)

    for i, layer in enumerate(text.layers):
        instrument(layer, i)
    for index, batch in enumerate(batches):
        # Right padding never precedes a scored token. Project only the last
        # real token per history using the model's logits_to_keep interface.
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(prompts[i]) for i in batch], batch_first=True).cuda()
        rows = torch.arange(len(batch), device="cuda")
        last = torch.tensor([len(prompts[i]) - 1 for i in batch], device="cuda")
        positions = last[:, None]
        width = max(teacher_lengths[i] for i in batch) if stream else teacher_rows
        if width:
            # Only the last n rows of each sequence are scored. Index
            # zero fills unused leading positions of shorter sequences.
            positions = (positions - torch.arange(width - 1, -1, -1, device="cuda")).clamp_min(0)
        result = model(input_ids=ids, use_cache=False, logits_to_keep=positions)
        if stream:
            check(result.logits.shape == (len(batch), width, text.config.vocab_size),
                  "Incorrect variable teacher positions")
            for pos, ix in enumerate(batch):
                score_batch(ix, result.logits[pos, -teacher_lengths[ix]:].float().cpu().numpy())
            del result
            continue
        if teacher_rows:
            check(result.logits.shape == (len(batch), teacher_rows, text.config.vocab_size),
                  "Incorrect teacher positions")
            return result.logits.float().cpu()[torch.tensor(batch).argsort()].numpy()
        logits = result.logits[:, 0].float()
        if capture:
            scores[batch] = logits.cpu()
        else:
            check(torch.isfinite(logits).all(), "Nonfinite reference scores")
            choices[batch] = logits.index_select(1, letters).cpu()
            greedy[batch] = logits.argmax(1).cpu()
            if score_batch is not None:
                score_batch(batch, logits.cpu().numpy())
    if stream:
        return
    if not capture:
        return choices.numpy(), greedy.numpy()
    return hidden.numpy(), routes.numpy(), scores.numpy()


@torch.inference_mode()
def layer_operations(path, original, tokens, driver):
    """Compare kernels independently on the same layer-0 activations. No trace files."""
    import subprocess
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(original, local_files_only=True).text_config
    weights = Weights(path, True)
    base = BASE + "layers.0."
    n = len(tokens)
    check(4 <= n <= 1024 and cfg.hc_count == 4 and cfg.hidden_size == 2048, "Unexpected layer shape")
    with torch.device("meta"):
        attn = q.Qwen4MoeTextGatedDeltaNet(cfg, 0)
        hc = q.Qwen4MoeTextGatedResidual(cfg)
        mlp_hc = q.Qwen4MoeTextGatedResidual(cfg)
        router = q.Qwen4MoeTextTopKRouter(cfg)
    for mod, key in ((attn, "linear_attn"), (hc, "attn_hyper_connection"),
                     (mlp_hc, "mlp_hyper_connection"), (router, "mlp.gate")):
        weights.load(mod, base + key + ".")
    residual = weights.get(BASE + "embed_tokens.weight")[tokens].repeat(1, 4).unsqueeze(0)
    normed = hc.hc_norm(residual)
    low = torch.nn.functional.silu(hc.input_mix_weight_down(normed) / 4)
    gates = hc.block_inject_weight(normed)
    x, _, inject = hc(residual)
    qkv = attn.in_proj_qkv(x)
    conv = q.causal_conv1d_forward(attn.conv1d, qkv.transpose(1, 2), None, 0,
                                   activation=attn.activation).transpose(1, 2)
    captured = {}
    def capture(module, inputs, output):
        captured.update(core=inputs[0].reshape(n, -1), z=inputs[1].reshape(n, -1),
                        gated=output.reshape(n, -1))
    hook = attn.norm.register_forward_hook(capture)
    try:
        block = attn(x)
    finally:
        hook.remove()
    post = residual + (block.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
    mlp, _, _ = mlp_hc(post)
    logits, probs, chosen = router(mlp)
    ids, order = chosen.sort(-1)

    def pack(v):
        return v.unflatten(-1, (-1, 8, 32)).transpose(-2, -1).flatten(-3)

    def rank(v):
        return torch.cat((v[..., :1024], v[..., 2048:3072], v[..., 4096:6144]), -1)

    # Match the first rank's shard. Send the reference activation again at
    # every operation boundary so earlier numerical errors cannot propagate.
    fields = (residual, hc.hc_norm.weight, pack(normed), pack(hc.input_mix_weight_down.weight),
              pack(hc.block_inject_weight.weight), pack(low), pack(hc.input_mix_weight_up.weight),
              pack(x), pack(rank(attn.in_proj_qkv.weight.T).T), rank(qkv),
              attn.in_proj_a(x)[..., :16], attn.in_proj_b(x)[..., :16],
              rank(attn.conv1d.weight[:, 0].T).T, attn.A_log[:16], attn.dt_bias[:16],
              rank(conv), captured["core"][:, :2048], captured["z"][:, :2048], attn.norm.weight,
              pack(captured["gated"]), pack(attn.out_proj.weight[:1024]), block, gates,
              pack(mlp), pack(router.weight))
    check(all(v.dtype == torch.bfloat16 for v in fields), "Unexpected checkpoint precision")
    payload = n.to_bytes(4, "little") + b"".join(v.contiguous().view(torch.uint16).cpu().numpy().tobytes()
                                                for v in fields)
    payload += logits.float().cpu().numpy().tobytes()
    raw = subprocess.check_output([driver, "--layer-ops"], input=payload, timeout=180)
    offset = 0

    def compare_op(name, reference, dtype=torch.bfloat16):
        nonlocal offset
        ref = reference.reshape(n, -1).float().cpu()
        result = torch.frombuffer(bytearray(raw[offset:offset + ref.numel() * dtype.itemsize]),
                                  dtype=dtype).reshape_as(ref)
        offset += ref.numel() * dtype.itemsize
        actual = result.to(reference.dtype).float()
        check(torch.isfinite(actual).all() and torch.isfinite(ref).all(), "Nonfinite operation")
        delta = actual - ref
        report(stage="layer_operation", name=name, elements=ref.numel(),
               changed=int((delta != 0).sum()), rows_changed=int((delta != 0).any(-1).sum()),
               max_abs=float(delta.abs().max()),
               relative_l2=float(delta.norm() / ref.norm().clamp_min(1e-20)))
        return actual

    compare_op("rms", pack(normed))
    compare_op("mix_down_silu", pack(low))
    compare_op("injection_projection", gates)
    compare_op("mix_up_reduce", pack(x))
    compare_op("qkv", rank(qkv))
    compare_op("prefill_conv_delta", captured["core"][:, :2048])
    compare_op("conv_silu", rank(conv))
    compare_op("delta", captured["core"][:, :2048])
    compare_op("gated_norm", pack(captured["gated"][:, :2048]))
    compare_op("out_projection", block[..., :1024])
    compare_op("residual", post)
    compare_op("router_bf16", logits, torch.float32)
    selected = compare_op("expert_ids", ids, torch.int32)
    compare_op("expert_weights", probs.gather(1, order), torch.float32)
    check(offset == len(raw), "Unexpected operation output length")
    check(torch.equal(selected.long(), ids.cpu()), "Expert selection differs on identical logits")
