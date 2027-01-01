# How a request runs

One C++ process owns two SM86 devices. The HTTP workers parse requests and
stream results. One scheduler thread owns language model execution across
the pair. It sequences graph launches on both GPUs. Multiple requests can
be in progress while sharing those weights. The server does not launch
eight independent copies of the model.

## Request path

1. The HTTP worker validates the request, renders the chat template
   and prepares any image inputs. The scheduler receives token IDs.
2. The scheduler reserves a span of the shared KV pool. A compatible
   cached prefix can also restore the matching recurrent state.
3. Prefill consumes the uncached suffix. Engram lookups are independent
   of prompt reuse. A request can hit the row cache with zero cached
   prompt tokens.
4. During single-stream speculation the draft proposes tokens and
   the target verifies a group. The scheduler commits the accepted
   prefix and advances the request. Other ready streams can join a
   batched decode step.
5. The HTTP worker translates the output into the requested protocol.
   The server reports usage counts and aggregate scheduler metrics.

See [cache scopes](SERVING.md#automatic-prefix-caching),
[warm BF16 settings](DEPLOYMENT.md#warm-bf16-profile)
and [kernel timings](DECODE_PROFILE.md#where-verification-time-goes).

For the optimizations at each stage, their activation conditions and
measured trade-offs, see the [performance guide](PERFORMANCE.md).

## Follow the code

| Stage | Source | Responsibility |
|---|---|---|
| Download | [hub.cpp](../src/hub.cpp), [manifest](../src/hub_manifest.hpp) | Resolve the pinned snapshot and fetch missing files for no-argument startup or `serve --hf` |
| Automatic placement | [automatic.cpp](../src/automatic.cpp), [main.cpp](../src/main.cpp) | Choose guarded host memory, vision placement and slot count for automatic serving |
| Startup | [main.cpp](../src/main.cpp), [model.cpp](../src/model.cpp) | Validate catalogs, build the model, allocate the row cache and optionally warm it |
| Transport | [server.cpp](../src/server.cpp), [api.cpp](../src/api.cpp) | HTTP parsing, authentication, protocol translation, admission and cancellation |
| Prompt | [tokenizer.cpp](../src/tokenizer.cpp), [chat.cpp](../src/chat.cpp), [media.cpp](../src/media.cpp), [vision.cu](../src/vision.cu) | Token IDs, template controls, image embeddings and multimodal positions |
| Scheduling | [scheduler.cpp](../src/scheduler.cpp), [prefix.hpp](../src/prefix.hpp) | KV reservations, checkpoint selection, decode batches and verification |
| Resident execution | [resident.cuh](../src/resident.cuh), [graph.cuh](../src/graph.cuh) | Switch KV layout, select a graph, save and restore recurrent state |
| GPU kernels | [gpu.cu](../src/gpu.cu), [kernels.cuh](../src/kernels.cuh), [tensor/plan.cuh](../src/tensor/plan.cuh) | Weight repacking, peer synchronization, wide prefill, scalar tails and decode |
| Sparse attention | [sparse.cuh](../src/sparse.cuh), [select.cuh](../src/select.cuh), [tensor/rank.cuh](../src/tensor/rank.cuh) | Rank four-token blocks, resolve ties by position and share selected indices during prefill |
| Hot rows | [hot.cuh](../src/hot.cuh), [resident.hpp](../src/resident.hpp) | Fixed mirrored or exclusive placement, automatic promotion and transfers |
| Output | [output.hpp](../src/output.hpp), [tools.cpp](../src/tools.cpp), [constraints.cpp](../src/constraints.cpp) | Streaming, channels, tool arguments, a JSON Schema subset and usage |

## What is resident

The main checkpoint supplies the tokenizer, dense and packed weights,
MTP and optional vision encoder. Expert matrices retain their INT4 or
INT5 data, zero points and scales. The loader rearranges the packed
data to match GPU access patterns. On the fast path the two cards own
alternating whole experts. Dense and expert prefill use BF16 operands
and FP32 accumulation. Dense cuBLAS projections consume activation rows
in checkpoint order directly from the prefill workspace. Plan setup
reorders the assembled attention output weights once per tier. The
short tier also prepares the two residual down projections and the
expert router in each layer. This uses 370 MiB per GPU. Sharing storage
between normalization and query rows, and between embedding scratch
and peer expert results, frees 384 MiB in that tier. The long tier
restores those weights on demand. The other projections restore columns
in scratch, folding the conversion into BF16 plane unpacking where
applicable. On split batches, one kernel copies the shared expert's
input and permutes the original row for the packed routed experts.
Scalar kernels keep their existing layout.

With [prepared prefill weights](SERVING.md#optional-execution-settings),
plan creation also packs the two mixer up projections in layers 2–39
for wide split graphs. Narrow graphs retain their original matrices.
All ten full attention layers restore their three input matrices once
into contiguous storage. The draft layer keeps using its original
layout. The plan deducts the copies from the available row budget
before constructing the GPU directory.

Convolution results round to BF16 before SiLU. The recurrent update
computes its prediction before subtracting it from the value vector.
The update strength, normalized output and learned scaling product have
BF16 boundaries. Recurrent state stays FP32. Attention rounds scores
before softmax and probabilities before the value product.

The router ranks BF16 projection scores, resolving ties by expert ID.
It normalizes the eight selected weights in FP32 and rounds them to
BF16. Weighted expert contributions accumulate in ascending expert ID
order with BF16 rounding on each product and addition. The vocabulary
head still emits FP32 scores. Floating-point order can change logits,
routing and entire continuations.

The default BF16 mode reads original n-gram embeddings. An explicit
`engrams` directory supplies them after a hash metadata check. With that
field absent, the model catalog itself must contain all 128 BF16 shards.
Both layouts use the same file access and cache logic for row reads.
Each token addresses eight bigram and eight trigram rows of 128 elements.
A miss reads the row from the checkpoint. Eight-way set-associative
The ordinary disk-backed RAM cache uses LRU replacement within each set. The row ID modulo
the set count identifies the set. The quotient plus one identifies its
row, with zero reserved for empty slots. When the largest tag fits in
five bits, it shares a byte with the three-bit LRU rank. Smaller caches
use a 32-bit entry. All 256 bytes of each BF16 row remain intact.
The OS can cache file pages in addition to these explicit rows. The
full BF16 table is about 38.15 GiB.

For [eligible warm BF16 runs](SERVING.md#lossless-bf16-host-cache),
the default is an immutable array of 176-byte slots indexed by row ID.
The [CPU codec](../src/engram_pack.hpp) stores rows that exceed the
slot budget in a bounded raw array. Prefill and decode both reconstruct
the original BF16 words before upload. This path skips LRU management
and disk prefetch. It does not change the prompt cache or KV precision.

With `engram_format = "fp8"`, the QAT checkpoint supplies both the
hash metadata and 128 E4M3FN shards. A single positive BF16
`ngram_embedding.weight_scale` defines a 256-entry conversion table.
Decode each finite byte, multiply by the scale in FP32, then round
to BF16 with ties to even. Reject nonfinite row values on expansion.
The host cache retains the original 128-byte rows. Batched reads keep
packed bytes until all coalesced references have committed, even if an
earlier insertion evicts a planned hit. GPU-only admissions expand
directly into the existing BF16 staging buffer. The device transfer
layout, hot rows and model kernels are identical in both modes.
The [serving guide](SERVING.md#engram-storage) covers hot GPU placement.

With [device lookup](SERVING.md#gpu-lookup-for-a-full-fp8-table) a full
warmup checks that slot order equals row ID and every packed value is
finite. Each set has exactly eight possible IDs for eight ways, so
subsequent hits can update ranks without moving the data. The embedding
kernel in [kernels.cuh](../src/kernels.cuh) uses two predecessor IDs
in the existing step record. One warp per head computes the signed
hash remainder, selects an owner and claims a local tag. A busy slot
falls back to reading the immutable mapped bytes. The owner releases
the tag after all lanes have read or published the packed data. Both
GPU workspaces receive the expanded row before the layer-zero join.
The descriptor address stays fixed during a short-context graph's
lifetime. The scheduler can change its bank pointers between replays
and recreates the directory when capacity changes.

### Planning BF16 row reads

Sixteen BF16 rows occupy 4,096 bytes. Their locations depend on the
token history. Two different trigrams ending in the same pair share
the eight bigram rows but can request different trigram rows. The
individual hash heads have different moduli, so sorting by one head
cannot bring all of the others into the same page for every history.
A materialized page for each observed triple would duplicate rows.

The optional [planner](../src/model.cpp) keeps one prompt's row IDs
and verifies the token span and both predecessors before recycling
any part of it. An interleaved or resumed span without a match hashes
only that span. For each host-fed prefill graph the planner probes the
cache, sorts misses by logical shard and row, coalesces duplicates and
groups neighboring offsets starting in the same 4 KiB page. A final
row can cross that boundary. The [reader](../src/engram_io.cpp) rounds
the covering range to 512-byte units. New single-directory exports
keep the table in separate shards with page-aligned payload starts.
Each BF16 row is naturally aligned within them. Earlier unaligned
exports are supported.

Only the scheduler commits cache entries, in the original token order.
This keeps hit counts and eviction order independent of completion
order. A hit displaced during commit is read again. No speculative
read can substitute the wrong row. The optional protected subset in
each set uses ordinary LRU within the protected and probationary groups.
On a fifth promotion, the least recently used protected row loses
protection. The next insertion considers only unprotected slots.

### Continuous reads and early prefetch

The optional streaming reader starts with a full queue or the available
work. It waits for up to 32 completions per refill, scatters the finished
blocks into their assigned positions and recycles just those slots.
Pending reads retain their buffers. A failed completion stops submission
and drains outstanding work before the ordinary reader retries the plan.

Early prefetch starts after the scheduler resolves a prefix and before
it restores the checkpoint. For initial uncached graphs of at least 256
positions the scheduler snapshots misses for up to 2,048 tokens. A
worker sorts, groups and reads them while the scheduler prepares the
lane, admits other requests and plans the prompt. Only the scheduler
inspects or changes the shared cache. The worker has its own read queue
and scratch space. The consumer verifies the position, span and both
hash predecessors before accepting the result. The ordinary gather
handles any additional misses, including intervening evictions.
The first tile must finish before its rows can be consumed.

### Rolling prompt staging

When `engram_stage` is enabled, a full prompt plan assigns repeated
addresses within each hash head a shared slot number. A bounded host
buffer retains up to 65,536 such rows. Reuse checks the full slot number
before copying the bytes, so recycled slots fall back to normal lookup.
Each occurrence still updates the shared RAM cache in token order. A
new history invalidates that plan. Resumed spans without a valid plan
can still upload their rows in tiles.

The [Tensor Core plan](../src/tensor/plan.cuh) splits graph capture just
before the second layer, where the model first projects the engrams.
The first layer starts before the initial host gather. As each tile of
up to 2,048 tokens becomes ready, the scheduler queues contiguous copies
from pinned memory on separate transfer streams. Each GPU has a window
for one graph, up to 8,192 embeddings in short KV or 1,024 in long KV.
The window has no tags or replacement policy. Transfers finish before
the scheduler reuses the pinned input. A local copy restores the same
workspace stride used by the existing projection kernels.

Each transfer stream waits for its local copy to finish before the next
gather overwrites that window. The remaining layers can execute while
the scheduler gathers and uploads the following graph. Reuse checks
the slot, position, extent, token span and both predecessor tokens.
The boundary preserves the original batch shapes, projection inputs,
recurrent state and draft preparation. The extra graph launch, copies
and prompt indexing can cost more than the overlap saves.

## Queueing and reuse

The HTTP scheduler assigns contiguous spans on four-token boundaries.
Each slot starts with a prompt and up to 1,024 positions of growth room.
A client ceiling bounds generation. It does not reserve that many
positions. The scheduler evicts idle spans, reclaims unused margins
and packs fragmented spans as needed. It can run up to eight independent
histories in either layout. The [width sweep](BENCHMARKS.md#when-does-mtp-switch-off)
measures the handoff from speculative to batched decode.

In the eight-slot peer configuration, each GPU reserves nine state
buffers per slot in the short tier. One holds live state, four support
speculative verification and four hold prefix checkpoints. At 31.016 MiB
per [state](../src/kernels.cuh), that is **279.14 MiB per slot per GPU**
before KV, graph workspaces and other allocations. The [allocator](../src/gpu.cu)
also leaves room for long-context scratch. Reducing the slot count can
save less VRAM than the short-tier figure suggests.

For moves within a tier, keep recurrent state and checkpoints in the
same lane. Copy keys, values and the BF16 compressed index in all eleven
attention layers including the draft layer. Move left in ascending
physical order and right in descending order. Overlapping copies use
rows 16 through 31 of the idle scalar workspace as scratch. Rows 8
through 15 retain the draft targets. The copy requires no extra VRAM.

Start with 262,144 shared BF16 positions. With long KV enabled, excess
demand selects a single 1,048,576-position E5M2 pool. Recapture graphs
between passes, clear cached prefixes and prefill from the committed
IDs. This includes any generated text needed to reconstruct the recurrent
state. The worker restores BF16 after the queue and active work drain.
The CLI retains its separate fixed-budget behavior.

For eight lanes the long Tensor Core layout uses eight independent live
states, four intermediate rollback states for the current verifier and
one saved prefix per lane. Speculative verification runs serially. On
partial acceptance copy the committed convolution and recurrent state
back to the lane before reusing the rollback area. Keep the sparse index
ring in place. Wide target-only decode uses independent live states.

When aggregate demand exceeds the available pool, the scheduler first
tries to pause one stream large enough to cover the shortage. It favors
the highest address to reduce moves. The paused stream retains token
IDs, RNG, penalties, parser state and its client connection. On resume,
replay the history and sample the next token once. Pressure can add a
full prefill to that stream's latency. See [client behavior](SERVING.md#queueing-and-cancellation)
and [measurements](BENCHMARKS.md#shared-context-under-load).

In each of ten sparse attention layers, a query keeps 512 completed
blocks of four tokens plus its unfinished tail. Shorter histories keep
all tokens. The two GPUs keep identical compressed index keys. Wide
prefill splits the queries evenly between them. Each rank writes its
ordered block IDs into the matching rows on the other GPU. Both streams
wait for those writes before reading the IDs for their own attention
heads. This exchange leaves the KV layout and prefix checkpoints intact.
See the [selector measurements](BENCHMARKS.md#sparse-attention-selection)
for the exact cutoff algorithm and the long-context benchmark.

The 40-layer model includes 30 recurrent layers. Restoring a prefix
needs both the KV span and the matching recurrent state. Each idle
slot retains up to four checkpoints. The server checks the graph
partition as well as the tokens to avoid mixing reduction orders.
The [cache setting](SERVING.md#automatic-prefix-caching) determines
which requests may share them. Enabling reuse does not change the
Tensor Core graph widths selected for a fresh prompt.

The scheduler checks each idle candidate on a copy of its checkpoint
metadata. It chooses the longest restorable prefix that fits before
the next active span. A shared header that ends before the first usable
checkpoint leaves the old branch available when a free span exists.
Growing a branch can evict adjacent idle spans. In the four-snapshot
layout the server keeps the end of the last full-width graph while
rotating through narrower tail graphs. This preserves a compatible
boundary when an append changes the tail partition.

A terminal tensor graph also saves the last four target hidden states
in BF16 before the draft pass overwrites them. With eight slots this
costs 576 KiB per GPU including staging. Exact replay restores the
recurrent state and runs the LM head again. When the first new token
becomes known, the draft KV at the previous final position and the
pooled index key for its group need updating. The repair preserves
the original matrix dimensions, pads unused rows and limits KV writes
to the final group of four. No additional KV pool is allocated.
When a prompt ends in a scalar tail, the server snapshots the state
before its final decode token. With Tensor Core prefill enabled, up to
seven remaining input rows before that token can run through existing
causal verification graphs in groups of up to four. This path commits
all input rows and discards the unused shortlists. It draws no proposals.

## Decode

Three [optional kernels](SERVING.md#optional-execution-settings)
target the single-stream path. The striped residual mixer assigns
a warp to each position reading the same weight row. The index scan
retains query values in registers and keeps four head reductions
independent. Batched selection fetches eight stripes of scores
before updating the histogram or collecting winners. The two GPUs
still compute the sparse index separately in decode. Wide prefill
can split index work across peers. See the [paired sweep](DECODE_PROFILE.md#parallel-mixers-and-sparse-indexing).

With `shard_draft`, each NVLink peer owns half the original embedding
table and half the projected table. The original half stays at its
upload address. During startup the other 485 MiB on each rank receives
the BF16 projection for its local tokens. The loader borrows recurrent
state for batches of 2,048 normalized rows and clears it before use.
The projection uses the scalar dot product and its BF16 rounding
boundary. Tensor Core draft preparation retains its own arithmetic.
Only the token embedding term is static. The hidden projection, draft
attention and output projection remain dynamic for learned proposals.

Eligible MTP requests default to adaptive selection among 70,144,
102,912 and 248,320 IDs. The smaller heads project the first 65,536
or 98,304 IDs and the final 2,304 IDs from each original shard. With
NVLink and spare VRAM, GPU 1 takes half the prefix using a shared copy
of rows 32,768 through 98,303 and their bit masks. Otherwise GPU 0
projects the entire prefix. Both GPUs always handle their own tails.
The local layout saves 256.25 MiB. Startup logs report
`draft_projection=balanced` or `draft_projection=local` when reduced
heads are enabled. Only the balanced path has been timed.

The [policy](../src/draft_policy.hpp)
initializes from the prompt and estimates how much filtered target mass
each draft would omit. Only committed verification positions contribute.
It updates the estimate with weight 1/24 and checks every eight positions.
It expands above 4% missing from the small head or 12% from the wider
head and shrinks at 1.5% and 5% respectively. Graph selection changes
between rounds. The verifier uses the actual normalized proposal,
including a point mass for a copy. The target always projects every ID.

For presence alone the scheduler can keep a bit per generated ID in
each slot. A pinned copy per graph row also includes that row's proposal
prefix. The tile sorter applies FP32 subtraction before selecting
candidates. A rejected suffix never changes the committed mask.

A single eligible text request can use adaptive speculative decoding.
With multiple active jobs, draft depth is capped at two. Three or more
ready decoders share a target-only graph. With `batch_pair` enabled,
two ready decoders also use that graph at their own width. Streams
stay target-only after joining. See the [two-client measurements](BENCHMARKS.md#copying-and-two-client-batching). Image and structured JSON requests use target-only
decode. Rejection sampling can consume random draws differently between
runs. To compare seeded outputs across batch widths use
`speculative_rejection=false` on synthetic inputs. The reported
throughput of a group is distinct from the rate seen by each caller.

Tool calls keep speculative decoding. Only an explicit `strict: true`
on a client function enables sampler guidance. Without an opt-in the
scheduler installs no tool grammar. In mixed lists it observes the
function tag without restricting the choice. Guidance starts after a
strict function's canonical tag. When all functions opt in, guidance
also covers function names. Each explicitly strict client definition
gets a Valijson validator for completed calls. All three APIs leave
other client schemas unchanged. When a best-effort call cannot be
represented safely as a tool delta, the API emits its markup as text.
Built-in search retains a separate query check.

The decoder tracks Qwen tool tags in committed answer tokens. Strict
functions allow any order of declared parameters. The two newlines
around an empty string may share a token. Draft proposals do not
advance the grammar. The target uses full
logits for constrained steps because a GPU shortlist can omit every
allowed continuation. A speculative round using shortlists ends when
the next step needs full logits. For parameters with an unambiguous
object or array type, the first non-whitespace token must begin the
appropriate JSON container. Its contents use normal sampling.

Each ready group of three through eight slots now uses one independent
target graph. Six and seven previously took two replays. Both KV
layouts support these widths. On the host,
each slot hashes its own token and two predecessors. The reader pool
handles the whole batch together and coalesces matching BF16 rows.
With sharded GPU rows the existing scatter path handles these lookups.
The eight-row hyper-connection projection reuses each weight load for
four tokens and keeps separate FP32 accumulators.

In the peer-connected graph for eight independent decode requests, the
[grouped expert kernels](../src/tensor/grouped.cuh) bucket the 64 router
selections by expert on its owning GPU. Each job evaluates up to four
rows. Integer atomics assign jobs to blocks. Their order can change,
but each output goes back to its original token and top-k slot. The
weighted sum retains its original order. The list fits inside the
existing gate/up scratch buffer. With `group_verify`, verification uses
the same kernel with only the live two to five positions. With
`group_decode`, four through seven independent rows use it too.
Prefill and host transport keep their previous paths. See the [profile and
numerical checks](DECODE_PROFILE.md#grouped-expert-results).

One prefill chunk can run before other jobs resume. A large prefill can
therefore delay streaming and cancellation. The HTTP worker count is
the slot count plus four. Excess arrivals may wait for a free worker
before entering the scheduler. Measure client wall time as well as
server-reported time to first token.
