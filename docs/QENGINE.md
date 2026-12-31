# QEngine research and transferable techniques

Reviewed 2026-12-27 at [6c62e6d](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab). Source inspection only. No QEngine binaries or weights were run here.
Rates quoted from that project use its own hardware and methodology.
The numbers in this review cannot rank it against Cordite. For the
measured implementation here, see the [optimization catalog](PERFORMANCE.md#optimization-catalog)
and [live BF16 timings](BENCHMARKS.md#live-bf16-throughput).
See the [Cordite experiments](RESEARCH.md) for native measurements
and the [matched comparisons](BENCHMARKS.md#three-engines-on-two-rtx-3090s)
for engines tested on the same hardware.

## Where the speed comes from

The [model report](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/models/qwen4-35b-a3b.md#benchmarks)
gives A-KF single stream rates of 487.4 code and 298.4 narrative tokens/s on
one 3090, 672.4 and 403.4 on two. Those are ten-run means with DFlash2.
The 10K TTFT of 0.59–0.62 s on two cards comes from an older release.
A separate [same-session test](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/models/qwen4-35b-a3b.md#dflash2-drafter)
on checkpoint A moves from 474.7 to 607.7 on code with DFlash2 and
403.6 to 405.3 on narrative. That suggests profiling the target itself
for writing. Do not subtract across releases or checkpoint families.

A-KF uses nonuniform 4-bit experts and INT8 dense weights. Other important
differences include FP8 KV, a screened target head and different token
distributions. Our checkpoint uses mixed INT4/5 experts, BF16 dense weights
and original BF16 engrams. Treat the reported rates as research leads.

## Ideas worth testing with the current math

The shared implementation lives under [qfn](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn).
Check the QE_Q35 build guards. A switch listed for the shared family
can have a different default on Qwen4.

| Technique and source | Where it transfers | Test or constraint |
|---|---|---|
| [Build future embedding rows](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/prefill_ngram.h) using reusable workers and two pinned buffers | Models with CPU-resident lookup tables | Match the complete n-gram history including chunk seams. Our independent spare-buffer test gained 1.9% warm. Test cold storage separately. |
| [Expert job lists and ordered slot sums](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/moe_prefill.cuh) | Routed MoE with deterministic top-k | Group tokens by expert for weight reuse. Keep indices back to original token and route order. Atomics can fill lists, but avoid an unordered floating-point sum. |
| [Specialize tiles for the actual number of hits](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/moe_prefill_quant.cuh) | Skewed expert loads | Their quantized path covers up to 64 tokens with asynchronous staging and swizzled shared memory. Try adapting the scheduling and staging to BF16. Measure padding waste, registers, bank conflicts and occupancy. |
| [Alternate prompt chunks between GPUs](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/prefill_batch_cp.cuh) | Replicated layers with causal state and fast peer links | Send the changed KV rows, finished index blocks and recurrent history after each layer. Require bounds checks, ordered publication and a test at partial block boundaries. Full replicas of our weights exceed 24 GiB per card. |
| [Borrow unused KV storage](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/memory_lend.cuh) | Engines with distinct prefill and decode phases | Separate persistent state from temporary storage. Protect live and cached prefixes, graph addresses and rollback state. Test low-memory fallback before enabling. |
| [Defer recurrent state commits](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/attention_dn.cuh) | Recurrent and hybrid models with speculation | Retain enough information to apply only accepted updates. Compare the resulting state after a rejection at every position, including across a convolution boundary. |
| [Match long repeated spans](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/drafter_lookup.cuh) | Copy-heavy code and document editing | Verify copied tokens, back off on misses and track saved draft time. Our lookup path has a shorter verification limit. Measure on fresh prose too. |

## Speculation and precision

[The block drafter](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/drafter_dfl.cuh#L624-L699)
predicts a conditional acceptance probability for each draft position
from confidence calibrated on observed accepts. Multiply those estimates
through position j to estimate survival S(j). Choose the width k maximizing
(1 + sum of S(j) through k) / measured step time(k). Fit those times on
the intended hardware at several context lengths and concurrency levels.
An autoregressive MTP drafter also pays for each extra draft. Include that
time when deciding whether to stop early. Record realized accepted length,
time per output and rollback cost on held-out prompts.

The [0.23 GB/card figure](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/models/qwen4-35b-a3b.md#dflash2-drafter)
applies to their implementation. It uses an INT4 draft body, an INT8 head
path and a short rolling context. A full-precision integration with
verification graphs, activation taps and retained states needs its own
peak measurement. A proposal-only quantization can be compatible with
exact sampling if verification accounts for the actual proposal law.
This is separate from changing target logits.

[Their target head](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/step.cuh#L296-L328) can screen vocabulary rows
with INT4 and rescore shortlisted rows using BF16 weights on the host.
A token missed by screening cannot win rescoring. Exact scores for a
subset alone do not guarantee the full target distribution. Keep full
target evaluation here. Similarly, their W4A8 prefill path, FP8 KV and
[optional precision settings](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/models/qwen4-35b-a3b.md)
need separate quality decisions. No such switch has been applied here.

## Other model families worth borrowing from

- [Q27 transport calibration](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/q27/step_calibrate.inc) times complete
  model steps using peer and host paths separately for one and four
  sequences. For a portable engine, key this choice by topology and batch
  bucket. Include the full graph and check outputs before keeping a faster
  route. Local CUDA peer access alone says little about latency.
- [Q27 snapshot eviction](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/q27/kv_snap_policy.h) separates end states
  from intermediate recurrent checkpoints. Giving each a quota protects
  short conversations against a long document filling every slot. Test
  alternating long and short requests and count avoided replay tokens.
- [Flash-Next expert residency](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/tier_cache.cuh) keeps a stable
  host copy and updates an address table as hot groups become resident.
  This is useful for larger sparse models. Keep all experts in VRAM
  here while they fit. Do not assume an embedding cache has the same
  locality as a routed group cache.
- [DeepSeek memory accounting](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/dsv4/memory_guard.h) can exercise
  decisions about reclaimable space in a CPU test. Model-specific data
  structures vary, but accounting for occupied slots before resizing
  temporary buffers carries over.

For a new port first measure a deterministic reference, warm and cold
TTFT, target-only decode, verification cost by width, accepted-prefix
histograms and peak memory on each device. Hold token IDs and output
length fixed for timing. Check logits, state and ordered routing before
comparing decoded text. Replay with rollback, cache reuse and odd tails.

## What transferred to Cordite

Compared with the previous native kernels on the first 16K input, grouping
32 tokens per gate/up tile and writing the activation directly improved
1.993 s to 1.902 s. The 32-token tile reuses each unpacked BF16 weight
across two MMA instructions on different token groups. Its output matched
the 16-token control. These numbers come from this project, on its own
mixed INT4/5 checkpoint. See [the experiment log](RESEARCH.md) for accuracy
checks against the scalar reference and limits on cross-engine comparisons.
