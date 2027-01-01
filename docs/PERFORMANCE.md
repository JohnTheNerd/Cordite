# Performance optimizations

The [current speed results](BENCHMARKS.md#live-bf16-throughput) use
[compressed BF16 rows](DEPLOYMENT.md#warm-bf16-profile). The
[December 29 kernel comparison](BENCHMARKS.md#context-and-speculative-decode)
uses the [FP8 configuration](DEPLOYMENT.md#measured-fp8-profile). Use this guide to trace a result
back to the work the engine does, the conditions that enable it and the
evidence for it. The [benchmark report](BENCHMARKS.md) covers whole
requests. The [decode profile](DECODE_PROFILE.md) isolates individual
operations. A faster kernel can still make a request slower.

| If you are investigating… | Start with |
|---|---|
| Startup, RAM or storage reads | [Weight layout](#loading-and-communication) and [engram placement](#engram-placement) |
| Time to first token | [Input processing](#input-processing) and [prefill](#prefill) |
| A drop at long context | [Sparse attention](#sparse-attention), [KV layout](#context-and-reuse) and [draft acceptance](#speculation-and-sampling) |
| Single-user decode | [Small batches](#decode-kernels) and [speculation](#speculation-and-sampling) |
| Throughput under load | [Scheduling](#scheduling) and [prefix checkpoints](#context-and-reuse) |
| Settings to try | [Profile switches](#profile-switches) and [negative results](#trade-offs-and-discarded-experiments) |

## Optimization catalog

**Two 24 GiB cards, one model, a million shared positions.** Three
decisions do much of the work. Keep the expert weights packed, put
the original BF16 engrams in a lossless host cache, and reuse the
long-context allocation for speed while requests are short. At long
context, give that space back to KV. The [live run](BENCHMARKS.md#live-bf16-throughput)
shows the combination in service through 261,120 input tokens.

The catalog groups 74 optimizations by execution stage, including options
for other memory budgets. Each bullet describes a specific execution
choice. Where we measured it, the link gives the workload, control
and scope. Some numbers describe the combined path. Kernel times,
whole-request times and rates from different builds cannot be added.
Entries without figures have no isolated measurement here.

- [Weights and communication](#fitting-and-moving-the-weights)
- [Engram cache and I/O](#engrams-from-storage-to-the-first-layer)
- [Prompt processing and vision](#prefill-attention-and-vision)
- [Generating and sharing context](#decode-speculation-and-scheduling)
- [Trials with mixed or negative results](#trade-offs-and-discarded-experiments)

### Fitting and moving the weights

- **Load mixed precision directly.** Keep INT4 groups of 64 and 128, INT5 groups of 128, BF16 dense matrices and per-group scale and zero-point data. Select kernels by layer format.
- **Repack once at load time.** Transpose expert tiles, arrange quantization parameters for warp reads and unpack the required groups inside matrix kernels.
- **Skip redundant BF16 reads.** Separate bit planes for the head and selected attention projections. Flag tiles that can reconstruct a plane without fetching it. [Lossless layout tests](RESEARCH.md#lossless-layout-and-speculative-execution) cover the extra metadata.
- **Split dense projections.** Divide attention heads and vocabulary rows across devices so each GPU produces its part of the result.
- **Keep experts on their owning GPU.** On the peer Tensor Core path, assign alternating experts to each card. Route the work to the weights and combine the partial results.
- **Communicate directly.** Publish peer results into their destination buffers. Overlap the two ranks with streams and events. Alternate pinned host buffers on the scalar fallback.
- **Reuse the weight-loading arena.** A [loader revision](RESEARCH.md#short-chat-experiments) reclaimed 462.75 MiB per GPU by reusing storage that held checkpoint metadata. Temporary storage during loading and steady-state allocations have different lifetimes.
- **Capture both GPUs in CUDA Graphs.** Reuse pinned inputs and replay the dependency graph across layers. Specialize graphs by width, draft or target work, and compact or full logits. Capture wide shapes on demand.
- **Plan around other VRAM users.** Check both cards, peer access, NVLink, display headroom and vision placement. Try eight slots first, then two. [Placement rules](DEPLOYMENT.md#automatic-memory-sizing) also account for cgroup memory limits.

### Engrams from storage to the first layer

- **Compress the original BF16 table losslessly.** Pack common exponents into fixed slots, preserve exceptions verbatim and expand directly by row ID. The [paired test](BENCHMARKS.md#lossless-bf16-cache) fit **38.15 GiB into 26.28 GiB**, lifted fresh-document prefill **28.0%** and cut median first-token latency **354 ms**. Warmup took 59.6 seconds longer.
- **Avoid work on a fully resident table.** Skip miss sorting, LRU maintenance and speculative disk reads. Validate all rows during packing. [Inference parity](BENCHMARKS.md#cpu-compression-inference-parity) covered 559 score vectors and 31 responses.
- **Keep smaller RAM budgets usable.** Use an eight-way host cache and a disk-backed miss path. Pack tags and LRU rank into one byte when possible. At 24 GiB of BF16 rows, [metadata fell from 480 to 96 MiB](RESEARCH.md#larger-host-engram-cache--2026-12-28).
- **Warm sequentially.** Read contiguous spans at startup. Optional [profile-guided warmup](../scripts/engram_profile.py) prioritizes frequently requested row IDs for partial caches.
- **Coalesce row requests.** Resolve duplicate rows together, distribute independent reads among workers and commit fills in token order.
- **Plan reads from known tokens.** Hash the prompt ahead of execution, batch by shard and offset, coalesce adjacent ranges and optionally use buffered or aligned direct io_uring. [Direct batches](BENCHMARKS.md#bf16-prefill-read-experiments) reduced fresh median TTFT from **3.59 to 2.41 s** under the 16 GiB scenario.
- **Separate the table from the main checkpoint.** Keep the combined model portable while reading an aligned table from another drive. The [two-drive comparison](BENCHMARKS.md#bf16-table-on-a-second-drive) cut partial-cache TTFT **34.2% at 16 GiB** and **10.5% at 32 GiB**. Drive and layout both changed.
- **Refill the I/O queue continuously.** Start first-tile reads after prefix selection, overlap storage with GPU work and reuse completed slots. [Continuous reads](BENCHMARKS.md#continuous-reads-and-early-prefetch) saved 98 ms at 16 GiB but alone slowed fresh reads at 32 GiB.
- **Stage a rolling prompt window.** Overlap layer one with the initial gather, retain repeated rows in host scratch and upload upcoming tiles. At queue depth 1,024, [staging](BENCHMARKS.md#rolling-prompt-staging) saved 38 ms at 32 GiB and 21 ms at 16 GiB. A shallower queue regressed at 16 GiB.
- **Look ahead by graph.** Gather the next chunk while the current graph runs. Match both predecessor IDs across chunk boundaries. Optional smaller first graphs start overlap earlier and may change rounding.
- **Use three tiers when appropriate.** Mirror hot GPU rows or assign exclusive owners over NVLink. Batch transfers, double-buffer scalar windows and copy wide inputs to their final location. [Automatic promotion](BENCHMARKS.md#automatic-gpu-row-cache) uses RAM hits, mixed IDs, peer overflow, pressure-driven shrinkage and idle growth.
- **Read packed FP8 directly on the GPU.** For a complete mapped FP8 table, hash IDs in a warp, probe GPU tags, fetch host rows on misses and publish to both ranks. The CPU path uses a 256-entry expansion table. [Mapped lookup](BENCHMARKS.md#gpu-lookup-with-the-full-fp8-table) showed mixed results. FP8 changes model inputs and is optional.

### Prefill, attention and vision

- **Avoid repeat tokenizer work.** Resolve whole pieces first. A ranked merge queue and neighbor links update only affected pairs.
- **Keep the vision encoder resident.** Batch patch projections, combine QKV work, fuse bias with activation or residual addition and merge four patches at a time. Transfer features via mapped pinned memory.
- **Select the widest fitting graph.** Run Tensor Core prefill on up to 8,192 rows in BF16 KV and 1,024 in long KV.
- **Keep aligned tails on Tensor Cores.** After at least 64 positions an aligned 32-row continuation can use the wide path. On 16 [tool development prompts](RESEARCH.md#keeping-a-32-token-tail-on-tensor-cores), mean total variation from restored QAT fell from **0.10945 to 0.06612**. Short standalone prompts retain the scalar path.
- **Group short remainders.** Use causal verification graphs to finish small prefill tails. One [16-token continuation](BENCHMARKS.md#automatic-prefix-reuse) after a 16K base fell from **65.96 to 39.96 ms**.
- **Skip unused vocabulary projections.** During ordinary generation, run the language model head only for the final prompt position. Earlier positions still update the model state.
- **Reuse temporary allocations.** Alias buffers with disjoint lifetimes. [Short-tier scratch reuse](ARCHITECTURE.md#what-is-resident) freed 384 MiB per GPU, funding 370 MiB of prepared projections.
- **Prepare repeatedly used matrices.** Keep checkpoint-order activations for cuBLAS, assemble attention outputs once per tier and optionally precompute another 484 MiB of mixer and attention layouts per GPU. Fuse column restoration with plane unpacking where possible.
- **Split residual mixing over peers.** Divide hyper-connection rows, combine previous-layer injection with normalization, and publish packed tiles directly.
- **Pack residual projection fragments.** Vectorize the reads feeding projection, sigmoid, mixing and peer publication. In a [kernel test](RESEARCH.md#kernel-experiments), the two links took 0.436 and 0.448 ms versus 0.566 and 0.571 ms before packing, excluding layout preparation.
- **Interleave recurrent output stores.** Publish 16 bytes at a time while local work proceeds. The same test measured 0.341 versus 0.442 ms in either direction.
- **Pipeline all 30 recurrent layers.** Group convolution history, normalize queries and keys, keep state columns in registers, issue future loads early and delay output reduction while retaining FP32 update order.
- **Build expert jobs on the GPU.** Group top-eight routes by owner. Reuse unpacked gate, up and down weights across Tensor Core fragments. An earlier [32-token gate/up tile](QENGINE.md#what-transferred-to-cordite) cut one 16K prefill from 1.993 to 1.902 s.
- **Tune routed tiles for SM86.** The [current gate/up kernel](../src/tensor/gate32.cuh) handles 64 routes by 32 output channels per warp. Doubling the channel width cut the INT4 group-128 kernel from 3.02 to 1.82 ms on the first GPU in a [tile sweep](RESEARCH.md#kernel-experiments).
- **Prefetch INT5 low bits.** Duplicate the upper bits for cheaper integer extraction. The same isolated test fell from 2.46 to 2.39 ms on the first GPU.
- **Balance shared and routed experts.** Split shared work at widths of at least 1,024. Order paired rows by expert ownership, combine the shared input copy with routed permutation and preserve the original summation order.
- **Bound attention value work.** Maintain one compressed BF16 key per four committed tokens. Select 512 blocks when needed, include the causal tail and preserve deterministic ties. Scanning the index still grows with context.
- **Share sparse keys across queries.** Reuse a tile across 32 queries instead of four. A [one-million-position scoring kernel](BENCHMARKS.md#splitting-sparse-prefill-over-nvlink) fell from **5.97 to 2.48 ms** for 256 queries on one GPU.
- **Split sparse prefill over NVLink.** Rank half the queries per device in bounded bands. Exchange just 2 KiB of ordered indices per sparse query. Decode ranks locally.
- **Refine exact cutoffs with histograms.** Resolve ties by earliest position and sort winners. At 250,000 candidates, [exact selection](BENCHMARKS.md#sparse-attention-selection) fell from **3.80 to 1.38 ms** on exponential scores and **3.79 to 1.72 ms** on uniform scores.
- **Tune score fragments and loop unrolling.** The [fused score path](../src/tensor/score.cuh) uses 24 warps and three fragments per warp. [Paired kernel medians](RESEARCH.md#wider-expert-tiles-and-fused-hyper-connections--2026-12-27) fell from 5.96/5.95 to 4.91/4.98 ms across the two GPUs.
- **Reuse sparse block addresses.** Stage 128 probabilities per head, read four consecutive values for each full block and handle the partial tail separately. The [8,192-row kernel](RESEARCH.md#kernel-experiments) fell from 6.63 to 5.99 ms.
- **Fuse attention operations.** Combine normalization, rotary transforms and KV publication. Keep eight heads on chip for score and softmax, pad shared strides, vectorize value reads and specialize the two KV types.

### Decode, speculation and scheduling

- **Fuse router and shared-expert work.** Use specialized [small-batch kernels](../src/tensor/decode.cuh) for the repacked gate, up and down weights.
- **Share mixer loads.** Reuse each weight across four independent accumulators in the eight-row graph.
- **Group routes across eight streams.** Bucket 64 selections by expert and process up to four rows per job. In an [earlier BF16 comparison](BENCHMARKS.md#eight-streams-compared-with-sglang), common decode rose **11.6% on code** and **4.7% on mixed prompts**, with a 0.2% drop on writing.
- **Group independent decoders at intermediate widths.** With `group_decode`, share expert reads across four to seven rows. A [six-client trial](BENCHMARKS.md#copying-and-two-client-batching) improved aggregate direct decode from **503.1 to 537.0 tok/s**.
- **Group repeated experts during MTP verification.** Share reads across two to five causal positions. [Fixed-history rounds](BENCHMARKS.md#isolating-speculative-work) took **3.92% less time** at the median across three lengths.
- **Precompute the static part of draft embeddings.** Split original and projected tables across NVLink peers and borrow startup scratch. The same fixed-history test measured **0.84% lower round latency**.
- **Adapt speculation to acceptance.** Adjust draft depth from one to four and stop early on low confidence. Verify the proposed chain and its successor in one target pass.
- **Adapt draft coverage during generation.** Start from the last 64 prompt IDs. Every eight committed positions, revisit the choice of 70K, 103K or full using the target probability mass outside each reduced vocabulary. A [48-pair sweep](RESEARCH.md#request-local-draft-vocabulary) lifted pooled decode from **242.5 to 255.9 tok/s** over full drafts.
- **Balance reduced projections across GPUs.** On NVLink peers with room, [copy selected weight rows](ARCHITECTURE.md#decode) to GPU 1 at startup. The fallback uses the original local rows. Both layouts passed candidate and probability checks. Only the balanced layout has speed measurements.
- **Copy from the request history.** Opt in to [verified copying](BENCHMARKS.md#copying-and-two-client-batching) before the learned draft. A near-verbatim Python edit rose from **421.5 to 469.4 tok/s** with adaptive drafts. Fresh prose may have no matches.
- **Draft from repeated input.** Optional [prompt lookup](SERVING.md#decode-scheduling) proposes matching continuations from the prompt. The target still checks the proposed tokens.
- **Commit only accepted state.** Retain the matching hidden state, select rollback buffers for convolution and recurrent state, and overwrite rejected KV later. Rejection sampling corrects the distribution on a miss.
- **Read rollback state in place.** In short KV, feed the selected slot directly to convolution and DeltaNet on the next step. An [earlier implementation](RESEARCH.md#tracking-the-remaining-decode-cost) copied about **31 MiB per rank** after a rejected suffix.
- **Share rollback buffers at long context.** The [eight-slot long layout](ARCHITECTURE.md#queueing-and-reuse) keeps eight live states and shares four temporary rollback states across serial verifications. Each lane retains one saved prefix. Partial acceptance can require a copy.
- **Publish down-projection results directly.** Peer writes move FP32 expert partials and BF16 activations. In an [incremental decode comparison](RESEARCH.md#tracking-the-remaining-decode-cost), direct expert publication moved Python from 299.6 to 303.4 tok/s.
- **Transfer compact exact candidates.** Sort vocabulary tiles on the GPU and merge top candidates on the CPU. Eligible rows transfer **62,464 instead of 993,280 bytes** per position. Fall back to full scores when sampling or constraints require them.
- **Apply presence before candidate selection.** Subtract the FP32 penalty on the GPU so eligible direct requests can keep compact transfers. With full drafts, [Python decode](RESEARCH.md#integrated-checks) rose from **225.7 to 302.6 tok/s** and writing from **152.4 to 186.8**.
- **Parallelize verification mixers.** Give each position a warp on the same weight row. [Isolated round latency](DECODE_PROFILE.md#parallel-mixers-and-sparse-indexing) fell **2.49% at 8K**.
- **Keep index queries in registers.** Interleave four head reductions and align nearby blocks on the same keys. Round latency fell **6.06% at 261,120 tokens** in that sweep.
- **Batch exact selector reads.** Load eight stripes before histogram updates. Round latency fell **2.48% at 261,120** but rose 0.47% at 16K. Together the three kernels lifted [pooled HTTP decode](BENCHMARKS.md#sampled-throughput-with-three-kernel-changes) **12.2% at 261,120** in the FP8 comparison. Prefill fell 0.5% there.
- **Share one KV allocation.** Lend capacity to graphs, matrices and optional hot rows at short context. Switch from 262,144 BF16 to 1,048,576 E5M2 positions under pressure. This changes precision and requires replay.
- **Grow and compact in place.** Reserve four-token-aligned spans, reclaim unused margins and idle snapshots, and borrow scalar scratch for overlapping KV copies. Keep recurrent state with the lane.
- **Cache graph-compatible prefixes.** Retain a wide checkpoint and rotate shorter tails. Match cache scope and token history before restoring the longest compatible span.
- **Resume exact repeats at the output head.** Use the saved hidden state to sample the next token. [Exact 16K repeats](BENCHMARKS.md#automatic-prefix-reuse) reached **1.87 ms** median server time to first token across five repeats.
- **Repair just the last draft group on append.** Reuse the prior terminal checkpoint and rebuild the affected draft index and KV. In one [16K plus one token comparison](BENCHMARKS.md#automatic-prefix-reuse), first-token latency fell from **790.40 to 15.15 ms**.
- **Reuse the loaded model for CLI batches.** Keep weights and graphs across prompts and optionally split a graph to capture an interior checkpoint.
- **Match graphs to ready decoders.** Six and seven ready requests each need one graph replay. An [earlier paired test](BENCHMARKS.md#independent-decode-graphs) measured **46.0% and 34.9%** higher common decode respectively. Separate launches showed substantial variability.
- **Switch from MTP to batched decode.** Interleave prompt tiles with decode. Cap speculative depth at two for multiple active jobs and use a target-only graph with three to eight ready decoders. The [live width sweep](BENCHMARKS.md#when-does-mtp-switch-off) reached **655.6 tokens/s** at eight clients.
- **Batch a pair of ready decoders.** The optional [two-client graph](BENCHMARKS.md#copying-and-two-client-batching) trades speculation for shared reads. It helped code and prose but slowed predictable inventory generation.
- **Recover capacity under pressure.** Pause an admitted history, keep its token and sampler state, then reconstruct it when space returns. An [eight-client capacity test](BENCHMARKS.md#shared-context-under-load) finished all requests at 1,048,544 aggregate input tokens with one pause and 139,264 replayed tokens.

## Profile switches

For a new installation, [automatic serving](CLI.md#automatic-serving)
chooses a profile using the actual checkpoint, [memory limits](DEPLOYMENT.md#automatic-memory-sizing)
and peer connections. With combined BF16 weights it favors CPU
compression and prompt staging. On the measured NVLink pair, the live
service used 27,136 MiB for the host cache, Tensor Core prefill with
prepared matrices, sharded draft embeddings, grouped verification and
the three mixer and index switches below. CPU unpacking supplies GPU
staging buffers. The service allocated no persistent hot GPU rows.
Disk prefetch stays idle once the compressed table is resident.
A 32 MiB staging window per device reduced the spare short-context
capacity from 186 to 154 MiB.

Compare the [starter TOML](../example.toml), [warm BF16 setup](DEPLOYMENT.md#warm-bf16-profile)
and [earlier FP8 setup](DEPLOYMENT.md#measured-fp8-profile). The starter
is a small manual configuration. Running the executable without
arguments uses automatic sizing instead.

| Control | Starter | Headline BF16 | Earlier FP8 |
|---|---|---|---|
| Engram source | BF16 | Original BF16 | Bundled FP8 |
| Host cache budget | 256 MiB | 27,136 MiB | 27,136 MiB |
| Startup | Optional warmup | Warm, lossless CPU compression | Warm, packed FP8 |
| Prompt staging | Off | On | Off |
| `hot_mib` | 0 | 0 | `"device"` |
| `pool_only` | Off | Off | On |
| `prepare_prefill`, `shard_draft`, `group_verify` | Off | On | On |
| `stripe_mix`, `scan_index`, `batch_select` | Off | On | On |
| `group_decode`, `presence_top` | On | On | Off |
| `draft_vocab` | Adaptive | Adaptive | Full |
| `batch_pair`, request `history_copy` | Off | Off | Off |
| `direct_top` | Off | Off | Off |
| Vision and long KV | Off | On | On |
| Default chat reasoning | Off | xhigh | xhigh |

All three use eight configured slots, Tensor Core prefill and
`shard_hot = false`. The last switch applies to fixed budgets. Device
lookup can still shard a GPU cache. The two benchmark configurations
bypass prefix reuse on timed requests. A setting alone does not
establish that a kernel ran. Check [runtime fields](DEPLOYMENT.md#warm-bf16-profile)
after warmup and see [execution settings](SERVING.md#optional-execution-settings)
for prerequisites and fallbacks.

Three additional [execution options](../src/resident.hpp) belong to
the [offline profiler](RELEASE_CHECKS.md#context-and-verification-profiling).
`profile` enables event timing. `share_mix` and `share_index` exercise
earlier alternatives for reusing reads. They are absent from the
server configuration.

## Loading and communication

- **Weight layout.** The [loader](../src/gpu.cu) transposes tiles, packs
  scales and zero points, and rearranges INT4 and INT5 expert weights
  once. Kernels unpack the required groups as they use them. The
  [expert formats](../src/model.cpp) choose distinct paths for INT4
  groups of 64 or 128 and INT5 groups of 128.
- **Lossless BF16 reads.** The vocabulary head and selected attention
  projections split BF16 tiles into bit planes. When a tile flag permits,
  a warp skips the fourth read. The side data stays allocated. See the
  [bit-pattern checks and cost](RESEARCH.md#lossless-layout-and-speculative-execution)
  and [plane kernels](../src/kernels.cuh).
- **Two GPU ranks.** Attention heads and the vocabulary projection split
  across devices. The peer Tensor Core path assigns alternating whole
  routed experts to each rank. Direct peer writes exchange partial
  results. The scalar fallback can alternate pinned host staging buffers
  when peer transfers are unavailable. See [rank execution](../src/gpu.cu).
- **CUDA Graphs.** [Replay](../src/graph.cuh) captures work on both
  streams. Event dependencies fork and join the streams inside a launch.
  The host avoids a barrier at each layer. Stable pinned inputs serve
  repeated launches. Scalar prefill, draft, verification, independent
  batches and compact or full outputs use specialized graphs.
  [Wide prefill](../src/tensor/plan.cuh) captures each required width
  on first use. Tier changes rebuild the affected plans.

## Input processing

- [Tokenization](../src/tokenizer.cpp) looks up whole pieces first.
  A priority queue orders remaining adjacent merges by rank and offset.
  Neighbor links let a merge update the affected pairs.
- [Vision](../src/vision.cu) keeps weights and workspace on one GPU. The manual default is GPU 0. The automatic planner can choose GPU 1.
  It batches patch projections with cuBLAS, combines QKV projection,
  applies bias with activation or residual addition, and merges groups
  of four patches before transferring features through mapped pinned
  memory. Encoder calls share a mutex. Image requests use target-only
  decode. See [image limits](SERVING.md#images).

## Engram placement

The row cache serves embeddings for individual tokens. It operates
independently of the conversation cache. A reported prompt hit count
of zero says nothing about row residency.

| Path | Work saved and constraints |
|---|---|
| [Disk and RAM](../src/model.cpp) | Eight-way sets with compact tags and LRU ranks. Batched requests coalesce duplicates, share positional reads across up to 12 threads including the caller and commit in token order. Warmup reads contiguous rows. FP8 retains packed bytes and expands through a 256-entry BF16 lookup table. |
| [BF16 I/O](SERVING.md#bf16-prefill-io) | Optional whole-prompt hashing and per-graph grouping, buffered or direct io_uring, and separate warmup hints and frequency protection. Smaller initial graphs can change numerical results. |
| [Continuous reads and early prefetch](ARCHITECTURE.md#continuous-reads-and-early-prefetch) | Refill finished direct-read slots and optionally start the first uncached tile at admission. Cache insertion order and GPU graph widths stay fixed. |
| [Lossless BF16 cache](SERVING.md#lossless-bf16-host-cache) | Store the complete BF16 table in RAM by default for eligible full-budget warm runs. Restore exact exponent bits at lookup, with a bounded raw exception array. |
| [Prompt staging](ARCHITECTURE.md#rolling-prompt-staging) | Optionally overlap the first transformer layer with the initial gather. Upload tiles into a rolling VRAM window and retain repeated rows in bounded host scratch. Independent queue depth tuning. See [paired trials](BENCHMARKS.md#rolling-prompt-staging). |
| [Host lookahead](../src/tensor/plan.cuh) | Without GPU rows, fetch the next wide chunk while the GPU executes the current graph. Reuse requires the same slot, position and complete dependency span including two preceding tokens. |
| [Fixed GPU rows](SERVING.md#fixed-gpu-row-budgets) | Mirror hot rows or opt into exclusive NVLink ownership. The [transfer plan](../src/hot.cuh) batches misses and fills. Scalar prefetch alternates two windows per lane. Wide graphs can receive embeddings directly in their input buffers. |
| [Automatic placement](SERVING.md#automatic-gpu-row-cache) | Promote RAM hits, mix row IDs to distribute collisions and try the peer on overflow. Extra VRAM can shrink under pressure. Growth waits for idle time and a cooldown. CPU-managed GPU rows compete with host lookahead. |
| [Mapped FP8](SERVING.md#gpu-lookup-for-a-full-fp8-table) | A warp hashes predecessor IDs, probes the GPU directory and reads a packed row from mapped RAM on a miss or contention. The owner publishes expanded data to both GPUs. Requires a complete, validated, pinned table and peer support. Long KV falls back to host lookup. |

See [BF16 read timings](BENCHMARKS.md#bf16-prefill-read-experiments),
[reconstruction error](BENCHMARKS.md#bundled-fp8-engram-reconstruction),
[automatic promotion](BENCHMARKS.md#automatic-gpu-row-cache) and
[device lookup measurements](BENCHMARKS.md#gpu-lookup-with-the-full-fp8-table).
A full mapped cache keeps its entire RAM backing even when most requests
hit in VRAM. The [lossless BF16 GPU experiment](RESEARCH.md#moving-bf16-unpack-to-the-gpu)
compares staged uploads and direct reads in a separate offline target.

## Prefill

1. **Choose a graph width.** Use the largest fitting power of two from
   64 through 8,192 rows in short KV or 1,024 in long KV. An aligned
   [32-row tail](RESEARCH.md#keeping-a-32-token-tail-on-tensor-cores)
   can follow a wide graph. Smaller tails reuse scalar and causal
   verification graphs. Known prompt rows need no draft sampling.
   Only the terminal prompt position needs the output head.
2. **Reuse matrix layouts and scratch.** Dense projections consume
   checkpoint-order activation rows. Restore or unpack weight columns
   on demand, or retain assembled matrices per tier. Aliasing temporary
   buffers saves 384 MiB per GPU in short KV, of which 370 MiB pays for
   prepared projections. The optional 484 MiB above is additional.
   See [storage accounting](ARCHITECTURE.md#what-is-resident).
3. **Divide residual mixing.** From layer 2, the two ranks each handle
   half the token rows for hyper-connections. Interior layers combine
   the prior injection with normalization. [Packed mixer tiles](../src/tensor/mix.cuh)
   and [peer publication](../src/tensor/prefill.cuh) reduce repeated
   projection work and intermediate copies.
4. **Pipeline the 30 recurrent layers.** Group convolution history and
   prepare normalized query and key vectors. The [recurrent kernel](../src/tensor/warp.cuh)
   keeps state columns in registers, issues later loads early and
   delays the output reduction while preserving FP32 update order.
   Each warp handles four columns. Seven warps share a block.
5. **Group expert routes.** The [prefill dispatcher](../src/tensor/rank.cuh)
   classifies top-eight routes on each owner and plans work tiles on
   the GPU. [Gate and up](../src/tensor/gate32.cuh) and
   [down](../src/tensor/down32.cuh) kernels reuse unpacked weights
   across BF16 Tensor Core fragments with FP32 accumulation. At widths
   of 1,024 and above each GPU handles half the shared-expert inputs.
   Both ranks independently sort paired rows by the number of odd
   expert IDs, breaking ties by row. One read supplies both the
   shared-expert input and the permutation for packed routed experts.
   The combined output retains the model's expert summation order.
6. **Preserve the target state.** Before draft preparation reuses the
   workspace, save the final target residual and, for serving, a group
   of four rows for terminal replay. See [checkpoint handling](ARCHITECTURE.md#queueing-and-reuse).

## Sparse attention

Each of the ten attention layers keeps a compressed BF16 key per
completed four-token block. When selection is needed, retain 512
blocks and include the unfinished causal tail. A longer history still
increases index work even though the value pass has bounded length.

- [Wide indexing](../src/tensor/prefill.cuh) shares compressed keys
  across queries. Each GPU ranks half the queries and publishes the
  ordered IDs to the peer. Bounded score buffers process queries in
  bands. Decode ranks locally. See the [paired tests](BENCHMARKS.md#splitting-sparse-prefill-over-nvlink).
- [Selection](../src/select.cuh) uses histogram refinement for large
  pools, resolves oversized ties by earliest position and sorts the
  winners. [Smaller cases](../src/sparse.cuh) have separate paths.
  See [cutoff and tie tests](BENCHMARKS.md#sparse-attention-selection).
- [Rotary embedding and KV writes](../src/tensor/kernels.cuh) combine
  query and key normalization, rotation and cache publication. The
  [rank dispatcher](../src/tensor/rank.cuh) specializes the cache
  element type for each tier.
- [Score and softmax](../src/tensor/score.cuh) keep eight heads on chip
  with a padded shared-memory stride. [Vectorized value reads](../src/tensor/valuevec.cuh)
  load four consecutive values per selected group and preserve token
  order. The last partial group reads only committed values.

## Decode kernels

[Scalar kernels](../src/kernels.cuh) combine router and shared-expert
work. [Small-batch expert kernels](../src/tensor/decode.cuh) use the
repacked gate, up and down layouts. The eight-row mixer reuses each
weight load across four independent accumulators.

For eight independent decoders, [grouped experts](../src/tensor/grouped.cuh)
collect 64 routes and evaluate up to four rows per job on the owner.
With `group_decode` the same grouping applies at widths four through
seven. The job list borrows gate/up scratch. Results return to the original
token and route slots. With `group_verify`, the same approach handles
two to five positions in one causal verification. See the
[isolated cost breakdown](DECODE_PROFILE.md#separating-the-changes).

The optional striped mixer, register-based index scan and batched
histogram reads target short verification batches. See the
[variant sweep](DECODE_PROFILE.md#parallel-mixers-and-sparse-indexing)
for the effect of each combination. The [HTTP results](BENCHMARKS.md#sampled-throughput-with-three-kernel-changes)
measure all three together.

## Speculation and sampling

- **Reuse static work.** With `shard_draft`, each peer stores half the
  original token embeddings and half the precomputed scalar draft
  projections. Startup borrows uninitialized recurrent storage for
  projection batches. The hidden term, attention and output head
  remain dynamic. See [draft storage](ARCHITECTURE.md#decode).
- **Adapt depth.** The [per-request window](../src/model.hpp) starts
  at depth four, reviews acceptance after 24 eligible rounds and then
  uses 128-round windows. The depth can range from one to four.
  Confidence stopping and [prompt lookup](SERVING.md#decode-scheduling)
  can avoid later draft launches. The target verifies each proposal.
- **Choose draft coverage.** Adaptive [draft heads](ARCHITECTURE.md#decode)
  reduce projection work on eligible proposals. A higher rejection rate
  can outweigh this saving. Measure by language and task and keep the
  full draft when comparing seeded outputs with earlier runs.
- **Transfer fewer scores.** Both ranks compute their full target vocabulary
  halves. Eligible steps use a block radix sort to return 32 candidates per
  1,024-entry tile. The [host merge](../src/model.cpp) consumes enough
  heads for the requested top-k. Across both GPUs this transfers
  62,464 bytes per position in place of 993,280 bytes of FP32 logits.
  Presence alone can run before sorting. Other penalties, larger
  sampled k, constrained steps and mixed batches
  can require full scores. The output vocabulary
  is unchanged. See [shortlist checks](BENCHMARKS.md#isolating-speculative-work).
- **Commit accepted work.** Verification evaluates the proposed chain
  and the next target position in one pass. Rejection sampling draws
  from the corrected residual distribution on a miss. The [scheduler](../src/scheduler.cpp)
  commits the accepted prefix, restores convolution and recurrent state
  on partial acceptance and retains the matching hidden state for the
  next draft. Later steps overwrite uncommitted KV. Shared rollback
  buffers keep the memory cost bounded.

## Context and reuse

- [Reservation and compaction](ARCHITECTURE.md#queueing-and-reuse)
  use four-token boundaries and limited growth margins. Reclaim idle
  spans and unused margins before compacting active KV. Overlapping
  copies borrow scalar workspace. Convolution and recurrent state stay
  with the lane.
- [KV tiers](SERVING.md#scheduling-kv-and-prompt-reuse) share one pool.
  Short mode uses 262,144 BF16 positions and lends spare storage to
  graphs, prepared weights and GPU rows. Long mode uses 1,048,576 E5M2
  positions. Switching clears snapshots and replays committed histories.
  The precision change can affect output.
- [Prefix checkpoints](../src/prefix.hpp) match token history, cache
  scope and compatible graph boundaries. Preserve a full-width boundary
  while rotating through shorter tails. The scheduler chooses the
  longest restorable span that fits. Exact terminal hits can rerun
  just the output head for the next token. An append may repair the
  last draft group while retaining the original matrix dimensions.
  See [growing prompts](RESEARCH.md#prefix-reuse-on-growing-prompts--2026-12-28)
  and [repeat costs](BENCHMARKS.md#exact-repeats-around-the-16k-boundary).

The [CLI batch path](CLI.md#chat-and-prompt-reuse) reuses the loaded
weights and graphs for sequential prompts. It can split an initial
graph to capture an interior checkpoint. HTTP keeps the same initial
graph partition whether prefix reuse is enabled or disabled.

## Scheduling

One scheduler owns both devices. It interleaves prefill chunks with
ready decoders. By default one or two ready streams run individually. With more
than one active job the speculative path uses at most two proposals.
Three through eight ready streams share a target-only graph of the
matching width. Joining a wider batch turns off speculation for the
rest of that stream. The [live width sweep](BENCHMARKS.md#when-does-mtp-switch-off) checks both throughput and draft counts. Mixed batches use full logits if any row needs them.

With `batch_pair = true` the threshold drops to two ready streams.
See [copying and two-client batching](BENCHMARKS.md#copying-and-two-client-batching) for the workloads that benefit
and the cost of giving up speculation.

Under [capacity pressure](BENCHMARKS.md#shared-context-under-load),
the scheduler can pause a stream, release its span and rebuild it later
from token IDs. Continuations take priority over new admissions.
Large prefill chunks can still cause [streaming stalls](BENCHMARKS.md#interactive-stalls).
Compare total throughput with the rate and gaps each caller experiences.

## Trade-offs and discarded experiments

Several promising experiments remain outside normal serving. Their
results help explain the defaults.

- [GPU lossless decompression](BENCHMARKS.md#parallel-lookup-during-inference) tested serial and parallel kernels, grouped requests, an on-device cache and mapped host reads. CPU expansion stayed in the serving path.
- [Early microbatches and storage hints](BENCHMARKS.md#bf16-prefill-read-experiments) tested smaller first graphs, protected rows and warmup profiles. These depend on the workload and remain explicit choices.
- [Eight-way speculation](DECODE_PROFILE.md#eight-lanes-at-mtp-depths-two-and-three) and [expert grid tuning](DECODE_PROFILE.md#reducing-idle-expert-blocks-and-projection-work) measured forced acceptance separately from sampled performance.
- [Other SM86 trials](RESEARCH.md#kernel-experiments) include separate expert streams, alternative packing, wider tiles, attention lookahead and different recurrent pipelines. The full [experiment archive](RESEARCH.md) records controls and unsuccessful variants.

| Trial | Decision and evidence |
|---|---|
| More GPU row capacity | The [larger automatic cache](BENCHMARKS.md#automatic-gpu-row-cache) adds management and can displace useful overlap. The measured profile spends some of that space on prepared matrices. |
| Direct shortlist writes | Still selectable. The [fixed-history sweep](BENCHMARKS.md#isolating-speculative-work) measured 5.52% higher round latency. |
| Sharing reads across verification positions | The [first sweep](DECODE_PROFILE.md#sharing-reads-across-positions) tested alternate mixer and index kernels. The measured profile uses the later variants. |
| Wider speculative batches | The [eight-lane prototype](DECODE_PROFILE.md#why-the-native-mtp-prototype-stalls) paid for rejected work. Wide serving batches use target-only graphs. |
| Faster decode versus prefill | The [paired comparison](BENCHMARKS.md#sampled-throughput-with-three-kernel-changes) improved pooled decode at all five lengths. Median prefill fell at all five. Run order remains a confounder. |
| Other layouts and storage policies | See [direct I/O and NUMA placement](RESEARCH.md#numa-placement-and-direct-io-on-the-native-path), [earlier kernel trials](RESEARCH.md#hardware-measurements-and-kernel-trials) and [rejected alternatives](RESEARCH.md#research-leads-and-rejected-alternatives). |

This guide covers the major execution paths and the recorded experiments.
The [research log](RESEARCH.md) preserves earlier builds. Some entries
describe bundled changes with no separate timing for each edit. Use the
[verification guide](RELEASE_CHECKS.md) to test a change in isolation.
