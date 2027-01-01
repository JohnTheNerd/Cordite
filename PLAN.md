# Cordite design goals

Cordite targets interactive Qwen4-35B-A3B inference on two RTX 3090s.
A useful speedup has to survive real sampling, variable output lengths,
tool calls, images and a growing conversation. The [request path](docs/ARCHITECTURE.md)
explains how those features share a single process.

See the [optimization catalog](docs/PERFORMANCE.md#optimization-catalog) for the implementation and measured effects.

## Features and constraints

| Goal | Current implementation | Evidence |
|---|---|---|
| Run without a Python serving stack | C++20, CUDA and ahead-of-time SM86 kernels with packed INT4/INT5 experts | [Build and checkpoints](README.md#build) |
| Fit the engram table on smaller hosts | Use a bounded disk-backed cache or the full lossless BF16 table in RAM. Optional FP8 and GPU caching use different paths | [Cache comparison](docs/BENCHMARKS.md#lossless-bf16-cache) |
| Serve multiple conversations | Up to eight active requests share context. The default scheduler batches three or more ready decoders | [Throughput by client count](docs/BENCHMARKS.md#when-does-mtp-switch-off) · [Shared context](docs/BENCHMARKS.md#shared-context-under-load) |
| Preserve long input capacity | Long KV can switch the shared pool from BF16 to E5M2 | [Full-window retrieval](docs/BENCHMARKS.md#full-window-retrieval) |
| Speed up sampled generation | Adaptive coverage and depth reduce proposal work. The target keeps its full vocabulary. GPU presence penalties preserve compact transfers for eligible direct requests | [Paired trials](docs/RESEARCH.md#request-local-draft-vocabulary) · [Decode profile](docs/DECODE_PROFILE.md) |
| Work with existing clients | Text, images, tool calls and streaming through a documented set of API routes | [Supported behavior](docs/SERVING.md#behavior-at-a-glance) |

## How to judge a change

Use the [sustained decode test](docs/BENCHMARKS.md#sustained-single-stream-decode)
for a single stream. The targets are 200 tokens/s for writing and 300
for code with 2,048 forced output tokens. The warm BF16 profile reaches
233.36 and 348.59 at the median across three passes. Also measure
[time to a finished answer](docs/BENCHMARKS.md#longer-reply-checks)
and [concurrent throughput](docs/BENCHMARKS.md#eight-clients-on-the-live-bf16-service).
They can move in opposite directions. In the [BF16 comparison](docs/BENCHMARKS.md#bf16-decode-profiles)
the adaptive profile gained 49.8% in direct code decode and lost 5.0%
in simultaneous eight-client decode.

1. **Check correctness first.** Compare token IDs, packed weights, row
   addresses, cache behavior and rollback. Test changes to floating-point
   arithmetic against [independent references](docs/RELEASE_CHECKS.md#numerical-comparison).
   Report divergence even if the most likely token stays the same.
2. **Measure the whole request.** Report cold initialization, prefill,
   first visible answer, sustained decode and concurrent stream gaps.
   Include prompt and output lengths, cache hits, MTP acceptance and
   the distribution of measurements.
3. **Account for memory.** Report RAM, pinned allocations, storage reads,
   free VRAM per GPU and any change in KV precision or usable context.
   Check warmup, long requests and images under load.
4. **Check client behavior.** Exercise streaming and buffered responses,
   cancellation, tool-result turns and reuse across growing prompts.
   Use synthetic inputs and mock external services.

## Limits of the evidence

| Decision | What to check on your workload |
|---|---|
| Choose an engram format | [Paired choice and distribution tests](docs/BENCHMARKS.md#what-changes-with-the-engram-table) isolate the table. Sampled agent runs also vary in build, cache and random draws. |
| Tune for long context | The [FP8 kernel comparison](docs/BENCHMARKS.md#sampled-throughput-with-three-kernel-changes) shows faster decode and slower prefill. Interleave controls to check sensitivity to run order. |
| Enable two-client batching | Compare [predictable and varied output](docs/BENCHMARKS.md#copying-and-two-client-batching) and measure each caller’s latency. |
| Size a partial host cache | [Single-stream timings](docs/BENCHMARKS.md#host-ram-and-engram-speed) depend on storage, workload and topology. Test concurrent misses. |
| Use the full context window | [Retrieval](docs/BENCHMARKS.md#full-window-retrieval) covers one record in repetitive text. Measure multiple independent records on representative documents. |

## Design references

These sources describe related techniques. See [Cordite’s measurements](docs/RESEARCH.md)
for the implementations evaluated here and the [QEngine comparison](docs/QENGINE.md)
for differences in precision and scheduling.

| Project | Related techniques |
|---|---|
| [Strata](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md) | Prompt lookup drafting, adaptive execution and reducing unnecessary verification |
| [Strata dual-3090](https://github.com/q8atnight/strata-dual-3090/blob/main/dual3090/README.md) | NVLink workload splitting, recurrent prefill parallelism and exactness gates |
| [Basalt](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md) | Compact engram caches, asynchronous row loading and memory-aware scheduling |
| [Dual-3090 vLLM optimizations](https://github.com/lulakien/qwen4-35b-a3b-2x3090) | SM86 small GEMMs, fused routing, GDN kernels, copy-engine transfers and overlapped reductions |
| [NInfer](https://github.com/ashalliants/ninfer-3090/blob/master/docs/maintainer/qwen4-exp-model.md) | Native model implementation, independent arithmetic references and quantization interfaces |
| Existing SGLang fork | Working checkpoint semantics, embedding reader, adaptive MTP, KV management and measured kernel improvements |
