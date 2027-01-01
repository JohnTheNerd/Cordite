# Cordite design goals

Cordite targets interactive Qwen4-35B-A3B inference on two RTX 3090s.
A useful speedup has to survive real sampling, variable output lengths,
tool calls, images and a growing conversation. The [request path](docs/ARCHITECTURE.md)
explains how those features share a single process.

See the [optimization catalog](docs/PERFORMANCE.md#optimization-catalog) for the implementation and measured effects.

## What shipped

| Goal | Current implementation | Evidence |
|---|---|---|
| Run without a Python serving stack | C++20, CUDA and ahead-of-time SM86 kernels with packed INT4/INT5 experts | [Build and checkpoints](README.md#build) |
| Fit the engram table on smaller hosts | Use a bounded disk-backed cache or the full lossless BF16 table in RAM. Optional FP8 and GPU caching use different paths | [Cache comparison](docs/BENCHMARKS.md#lossless-bf16-cache) |
| Serve multiple conversations | Up to eight active requests share context. The default scheduler batches three or more ready decoders | [Throughput by client count](docs/BENCHMARKS.md#when-does-mtp-switch-off) · [Shared context](docs/BENCHMARKS.md#shared-context-under-load) |
| Preserve long input capacity | Long KV can switch the shared pool from BF16 to E5M2 | [Full-window retrieval](docs/BENCHMARKS.md#full-window-retrieval) |
| Speed up sampled generation | Adaptive coverage and depth reduce proposal work. The target keeps its full vocabulary. GPU presence penalties preserve compact transfers for eligible direct requests | [Paired trials](docs/RESEARCH.md#request-local-draft-vocabulary) · [Decode profile](docs/DECODE_PROFILE.md) |
| Work with existing clients | Text, images, tool calls and streaming through a documented set of API routes | [Supported behavior](docs/SERVING.md#behavior-at-a-glance) |

## How to judge a change

The [sustained decode test](docs/BENCHMARKS.md#sustained-single-stream-decode)
uses raw completions with 2,048 forced tokens per request. The
adaptive BF16 build reached **233.36 tokens/s for writing** and
**348.59 for code** at the median across three passes, clearing
the original targets of 200 and 300. The earlier run reached 202.79
and 291.64. Use [normal chat timing](docs/BENCHMARKS.md#longer-reply-checks)
to assess completion time and [multi-client throughput](docs/BENCHMARKS.md#eight-clients-on-the-live-bf16-service)
to assess concurrent load. The nine-burst rate fell 5.0% in the rerun.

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

## Open questions

- Can repeated sampled BFCL runs isolate the effect of engram precision?
  The [paired choice and distribution tests](docs/BENCHMARKS.md#what-changes-with-the-engram-table)
  isolate the table. The two sampled agent runs also differ in build
  and cache settings.
- Can the [December 29 FP8 decode gains](docs/BENCHMARKS.md#sampled-throughput-with-three-kernel-changes)
  survive an interleaved comparison while recovering the observed prefill loss?
- Can two eligible decoders improve on the [measured two-client dip](docs/BENCHMARKS.md#when-does-mtp-switch-off)
  without increasing either caller’s time to first token?
- How do the [single-stream RAM results](docs/BENCHMARKS.md#host-ram-and-engram-speed)
  change under mixed traffic, slower storage and systems without NVLink?
- How reliably can the model retrieve multiple independent records over
  the full window with less repetitive input?

## Earlier design references

The original roadmap identified the following techniques for investigation.
The [experiment log](docs/RESEARCH.md) records outcomes and discarded
approaches. See the [QEngine review](docs/QENGINE.md) for a separate
source comparison.

| Project | Ideas to evaluate |
|---|---|
| [Strata](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md) | Prompt lookup drafting, adaptive execution and reducing unnecessary verification |
| [Strata dual-3090](https://github.com/q8atnight/strata-dual-3090/blob/main/dual3090/README.md) | NVLink workload splitting, recurrent prefill parallelism and exactness gates |
| [Basalt](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md) | Compact engram caches, asynchronous row loading and memory-aware scheduling |
| [Dual-3090 vLLM optimizations](https://github.com/lulakien/qwen4-35b-a3b-2x3090) | SM86 small GEMMs, fused routing, GDN kernels, copy-engine transfers and overlapped reductions |
| [NInfer](https://github.com/ashalliants/ninfer-3090/blob/master/docs/maintainer/qwen4-exp-model.md) | Native model implementation, independent arithmetic references and quantization interfaces |
| Existing SGLang fork | Working checkpoint semantics, embedding reader, adaptive MTP, KV management and measured kernel improvements |
