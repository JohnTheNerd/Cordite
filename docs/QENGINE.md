# Cordite and QEngine design comparison

This comparison uses [QEngine source at 6c62e6d](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab).
Only Cordite ran in these tests. QEngine's [model report](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/models/qwen4-35b-a3b.md#benchmarks)
covers different weights, arithmetic and drafting. See the [matched
benchmarks](BENCHMARKS.md#three-engines-on-two-rtx-3090s) for engines
measured on the same hardware.

## What transferred to Cordite

Grouping tokens by expert lets several matrix operations share one
unpacked weight. In a Cordite comparison on one 16K input, grouping
32 tokens per gate/up tile and writing the activation directly cut
prefill from **1.993 to 1.902 seconds**. The output matched the
16-token control. The [serving kernel](../src/tensor/gate32.cuh)
handles 64 routes by 32 output channels per warp. A [tile sweep](RESEARCH.md#kernel-experiments)
shows why increasing to 128 routes can hurt performance.

## Shared techniques and differences

| QEngine source | Cordite implementation | Benefit and limit |
|---|---|---|
| [Build future embedding rows](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/prefill_ngram.h) | [Host lookahead](PERFORMANCE.md#engram-placement) overlaps gathering with the active graph. | Reuses known rows only if both predecessor IDs match across the chunk boundary. CPU-managed GPU caching competes with lookahead. |
| [Expert job lists and ordered slot sums](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/moe_prefill.cuh) | [Grouped jobs](DECODE_PROFILE.md#grouped-expert-results) return results to their original token and route slots. | Cuts traced expert time by about 19% at eight streams. Collecting jobs adds work. |
| [Specialize tiles for the actual number of hits](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/moe_prefill_quant.cuh) | [Tensor Core prefill](PERFORMANCE.md#prefill) uses packed INT4 and INT5 weights with BF16 fragments. | Wider output tiles save activation reads. Increasing routed tokens per tile can reduce throughput. |
| [Alternate prompt chunks between GPUs](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/prefill_batch_cp.cuh) | [Two GPU ranks](PERFORMANCE.md#loading-and-communication) split projections and assign whole experts by parity. | Full replicas exceed 24 GiB per card. Sharing weights across devices requires peer communication. |
| [Borrow unused KV storage](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/memory_lend.cuh) | [Short KV](PERFORMANCE.md#context-and-reuse) lends space to prefill plans, prepared matrices and hot rows. | Long KV reclaims storage, clears snapshots and replays active histories. |
| [Defer recurrent state commits](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/attention_dn.cuh) | [Rollback slots](RESEARCH.md#rollback-and-peer-writes) preserve accepted state after rejection. | Direct reads avoid a 31 MiB copy per rank in short KV. Sharing buffers in long KV can require a copy. |
| [Match long repeated spans](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/drafter_lookup.cuh) | [History copying](SERVING.md#decode-scheduling) proposes exact continuations before a learned draft. | Helps near-verbatim edits. Matching costs time even on fresh prose. The target verifies every proposal. |

## Speculation and precision

QEngine's [block drafter](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/drafter_dfl.cuh#L624-L699)
estimates how many proposals will survive verification at each width.
Cordite's [autoregressive MTP](PERFORMANCE.md#speculation-and-sampling)
pays for a separate call per learned proposal. It adapts depth to
acceptance and can stop extending a chain after a low-confidence
proposal. Compare [time per round and tokens emitted](DECODE_PROFILE.md#draft-acceptance)
to see which cost dominates.

The QEngine [target head](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/step.cuh#L296-L328)
can screen vocabulary rows with INT4 before BF16 rescoring. A token
missed at screening cannot win. Cordite reduces the vocabulary only
for eligible **drafts**. Its target scores all 248,320 IDs. Compact
transfers select candidates after scoring, saving host bandwidth.
[Rejection correction](RESEARCH.md#request-local-draft-vocabulary)
allows even a token absent from the draft to be sampled.
