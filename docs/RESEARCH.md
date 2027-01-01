# Optimization evidence

Use the [performance guide](PERFORMANCE.md) to choose settings and the
[benchmark report](BENCHMARKS.md) for whole-request timings. This
reference explains what each comparison isolates and where the
measurements disagree.

| Question | Evidence |
|---|---|
| Can I save VRAM or bandwidth without changing weights? | [Loader and bit planes](#weight-storage) · [Peer writes and rollback](#rollback-and-peer-writes) |
| How does cache size affect lookups? | [Partial cache](#partial-host-cache) · [Disk layout](#disk-layout) · [Lossless BF16](#lossless-bf16-rows) |
| What makes prefill fast? | [Expert and attention kernels](#kernel-experiments) · [Workspace reuse](#reusing-prefill-storage) · [Short tails](#keeping-a-32-token-tail-on-tensor-cores) |
| What can I reuse across turns? | [Prefix checkpoints](#prefix-reuse-on-growing-prompts) |
| How does drafting affect speed and answers? | [Draft coverage](#request-local-draft-vocabulary) · [GPU presence](#integrated-checks) · [Reasoning](#reasoning-and-token-selection) |
| Why can two engines disagree? | [Tool arguments](#tool-arguments-at-a-prefill-boundary) · [Arithmetic](#isolating-drift-across-all-40-decoder-layers) · [Checkpoint choice](#comparing-checkpoint-revisions-in-cordite) |
| Would moving BF16 unpacking to CUDA help? | [Offline GPU tests](#moving-bf16-unpack-to-the-gpu) |

## Weight storage

Reusing the loader’s upload arena avoids retaining a second copy
of checkpoint metadata, saving **462.75 MiB per GPU**. Recurrent
state storage can hold temporary data during upload because the engine
clears it before processing requests.

### Lossless BF16 weight layout

The CUDA loader reorders some BF16 matrices so a warp can often skip
one of four memory reads. Each tile holds 256 weights. Three words per
lane carry the sign, mantissa and four low bits of the biased exponent
after subtracting 109 modulo 256. The fourth word carries every remaining
bit. A tile flag selects the fourth read if **any** high bits are set.
This is a bandwidth optimization. The side data remains in VRAM, including
zeros, signed zeros, subnormal values and outliers. The device round trip
covered all 65,536 BF16 bit patterns, plus common and mixed tiles on both GPUs.
Both vocabulary heads use the same full weights. The attention input
projections use the same layout. Extending it to other dense projections
had inconsistent benefits, so they keep ordinary BF16 storage.

A synthetic 124,160 by 2,048 head on one GPU took 576 microseconds with
ordinary BF16 and 445 with the side data. A five-row case took 667 and
472 microseconds. The matrix content and exception masks were synthetic.

The checkpoint probe matched the ordinary layout byte for byte.
Metadata and layout changes raised MTP weight storage from
13,985,580,928 to 14,269,350,528 bytes per device, about 271 MiB
extra. This excludes state, graphs, workspace, KV and CUDA context.

### Rollback and peer writes

The down projection publishes FP32 expert partials to peer memory.
Other peer writes carry BF16 activations. Cross-device events order
producers and consumers. With short KV, convolution and DeltaNet read
the accepted prefix slot directly after a rejection, avoiding a copy of
about **31 MiB per rank**. [Long KV](ARCHITECTURE.md#queueing-and-reuse)
shares rollback storage and may need a copy.

These cumulative comparisons used warm 1,024-token writing and Python
generations, seed 42, temperature 1, top-p 0.95, top-k 20, staged drafts
and rejection sampling. Each configuration produced the same IDs on
both prompts. The small rollback timing difference alone gives little
evidence of a throughput gain.

| Cumulative change | Story tokens/s | Python tokens/s |
|---|---:|---:|
| Staged drafts and selective BF16 loads | 189.9 | 297.6 |
| Split attention value channels and tune expert launch sizes | 191.5 | 299.6 |
| Publish expert partials to peer memory in the down projection | 193.0 | 303.4 |
| Publish output channels to peer and use eight-lane mixing | 194.3 | 307.8 |
| Tune projection and hyper-connection blocks | 195.9 | 306.5 |
| Read accepted recurrent state directly | 196.7 | 306.7 |

## Partial host cache

When the table does not fit, Cordite keeps frequently used rows in
an eight-way cache and reads misses from the checkpoint. With enough
sets, the tag and LRU rank fit in one byte. Packing saves **384 MiB**
at 24 GiB of rows with the same capacity. A 100,000-access randomized
test compared hits and evictions against a reference LRU. A checkpoint
test matched 16,384 warmed and 4,096 requested BF16 rows.

| Host payload | Row capacity | Metadata | Table coverage by capacity |
|---|---:|---:|---:|
| Unpacked metadata, 24 GiB | 100,663,296 | 480 MiB | 62.91% |
| Packed metadata, 24 GiB | 100,663,296 | 96 MiB | 62.91% |
| Packed metadata, 26.5 GiB | 111,149,056 | 106 MiB | 69.47% |

With a warm 27,136 MiB budget and no GPU cache, BF16 compression
defaults on. Set `engram_compress = false` to measure a partial
cache at that budget. See [RAM and first-token latency](BENCHMARKS.md#host-ram-and-engram-speed).

### Mirrored or sharded GPU rows

[Sharding](SERVING.md#optional-nvlink-sharding) uses NVLink to put
one persistent copy on the owning GPU. This doubles the unique GPU
capacity relative to mirroring. The owner must publish inputs to both
ranks. Occupied slots stay assigned until the KV tier changes or the
process restarts, so sharding favors stable working sets.

We gave the server just 1 MiB of RAM payload and at most 1 MiB per
GPU, then repeated the same 576 synthetic tokens (9,216 row references)
four times with seed 871. The table gives medians of passes two through
four. The cards used NVLink. Prefix reuse was disabled.

| Mode | GPU hits | Host cache misses | Scalar prefill tokens/s |
|---|---:|---:|---:|
| GPU cache off | 0 | 9,177 | 788.3 |
| Mirrored | 1,006 | 7,967 | 796.0 |
| Exclusive shards | 7,943 | 9 | 801.1 |

Host misses fell sharply, but the 0.6% prefill difference between
sharding and mirroring is small enough to be noise. A host miss can
hit the filesystem cache. The test did not measure physical reads.

With 128 MiB of host rows and 3,341 MiB per GPU we replayed a
2,048-token synthetic prompt four times (seed 617). From pass two
onward even the host-only control had zero checkpoint misses. Warm
median prefill was 765.8 tokens/s with GPU caching off, 765.8 mirrored
and 763.3 sharded. The mirrored layout uploaded 67 of 32,768 row
references per warm pass. The sharded one uploaded zero. All 21
full-vocabulary buffers agreed byte for byte across the three settings.
The scheduler test matched isolated generation at widths 8, 2, 5, 3,
7 and 1, including 26 prefix hits, and recovered from cancellation.

For decode we used the first writing and Python fixtures from
[the streaming benchmark](../scripts/baseline.py) as nonstreaming
requests. Each server generated four 384-token completions per fixture
with seed 42. [The comparison](../tests/shards.py) checks every token ID
and reports the median server decode rate of the last three runs.
Both servers use the same 128 MiB host cache and 3,341 MiB per GPU.
Set `shard_hot = false` in the test config so only the candidate gets
the command-line switch. Repeat with `--reverse` to swap launch order.

| Launch order | Fixture | Mirrored tokens/s | Sharded tokens/s |
|---|---|---:|---:|
| Mirrored first | Writing | 247.50 | 246.81 |
| Mirrored first | Python | 324.84 | 324.52 |
| Sharded first | Writing | 246.92 | 247.07 |
| Sharded first | Python | 324.74 | 325.20 |

The faster layout changed with launch order. Each difference was below
0.3%. All generated IDs agreed within each comparison. These prompts
used only 11,904 distinct GPU rows combined. They show the cost of the extra
transfers on a small working set. The tests do not cover both GPU
shards full with frequent prompt changes.

### Disk layout

Sixteen BF16 rows of 128 elements each add up to exactly 4,096 bytes.
The catch is sharing. The first eight addresses depend on the current
and previous token. The next eight also depend on the older token.
Each head takes its own remainder. Two histories can need the same
first half of a page and different second halves. Since the page is
already full, a single permutation cannot put both lookups on one page.
A materialized history index would have to duplicate rows and handle
previously unseen histories.

We checked the first 24 selected 512-token blocks of WikiText, C4 and
Python per domain from the [distribution sample](RELEASE_CHECKS.md#reproducing-the-extended-distribution-sample).
Concatenate the raw IDs within each domain, reset history between
domains and apply the checkpoint hashes before any chat wrapping.
Across 36,864 positions there were 30,129 distinct 16-row combinations
and 22,528 distinct first halves. **2,852 first halves appeared with
multiple second halves.**

Assuming rows 0 through 44,040,191 were already warm, the remaining
321,705 distinct rows touched 327,442 file pages in the unaligned
combined export, counting both pages for a straddling row. Covering each
such row independently with 512-byte sectors would request 218,215,424
bytes before grouping. These are layout estimates. They omit eviction,
chat wrapping, file cache hits and storage scheduling.

The [exporter](../scripts/stitch_engrams.py) separates the engram
tensors from other weights and aligns each engram shard's payload to
4 KiB. The 256-byte rows then fit inside individual 512-byte sectors
and 4 KiB pages. Padding costs at most 4,095 bytes per engram file.
The [prefill trials](BENCHMARKS.md#bf16-prefill-read-experiments)
used the existing unaligned files. The reader handles boundary crossings
without a second copy of the weights or a dedicated filesystem.

## Lossless BF16 rows

The [CPU codec](../src/engram_pack.hpp) stores a sign bit and seven
fraction bits per element as 128 separate bytes. A 48-byte stream
encodes the 128 exponents. The three most common exponent fields in
the initial sample (124, 125 and 123) use two bits each. Ten more
use longer codes and all others have a literal escape. A 12-bit
lookup decodes up to six fields at once. The decoder only consumes
trusted records produced by the in-memory encoder.

Each slot occupies 176 bytes. Rows whose codes do not fit or whose
first two bytes collide with the exception marker use a separate
256-byte raw row. The slot holds the marker and raw index. The store
has a fixed exception limit and no per-row pointers. The loader builds
the full table in shard order before making it available. The model
uses the same logical row addresses in prefill and decode.

The [full scan](RELEASE_CHECKS.md#lossless-bf16-cache)
reconstructed all 160,003,584 original BF16 rows exactly. This checks
20,480,458,752 words, including signs and low fraction bits. The
213,000 raw exceptions added 54,528,000 bytes. Total payload was
28,215,158,784 bytes, down 31.12% from 40,960,917,504 bytes. That
leaves 227.93 MiB within a 27,136 MiB row budget. The allocated
exception array reserves this headroom. Process memory also includes
the model runtime, temporary buffers and filesystem cache.

The [CPU test](../tests/engram_compression.cpp) also checks every
possible 16-bit pattern, literal escapes, mixed rows and overflow
handling. Its timing sample covers four blocks of 512 rows from each
shard. Each pass shuffles the same 262,144 indices and writes a
contiguous BF16 destination. The raw and compressed paths alternate
order. Verification compares every output word outside the timed
region. Report the median of eleven passes after one warmup.

On a Threadripper 2920X with the release build, copying a shuffled
raw row took 68.9 ns and unpacking one took 283.8 ns. Encoding took
455.4 ns per row in one sequential pass. The sample had 366 raw
exceptions. The extra 214.9 ns per lookup scales to about 42.2 ms
for 12,288 tokens.

The working set is far smaller than the table. An extrapolation to
12,288 tokens assumes 16 lookups per token on one CPU thread with
no overlap. The [HTTP experiment](BENCHMARKS.md#lossless-bf16-cache)
measures the cost in the complete inference pipeline.

## Tensor Core prefill

Tensor Core prefill groups routes so several tokens can share a weight
read. Larger tiles amortize unpacking but can leave lanes idle or raise
register pressure. The [prefill dispatcher](../src/tensor/rank.cuh)
keeps each token’s route order when combining results. Tensor Core and
scalar reductions can still round differently.

### Kernel experiments

On the dual SM86 NVLink pair, combining wider expert tiles, grouped
value reads, packed residual mixing, INT5 unpacking, peer writes and
fused attention raised warm prefill **4.3%**. This CLI comparison uses
BF16 engrams and KV, mixed INT4/INT5 experts and FP32 accumulation.

| Configuration | Warm pass 1 | Warm pass 2 | Warm pass 3 | Median tokens/s |
|---|---:|---:|---:|---:|
| Starting Tensor Core build | 10,725 | 10,745 | 10,706 | 10,725 |
| Wider gate/up, grouped values, packed mixing, INT5 unpack and interleaved peer writes | 11,035 | 11,001 | 10,909 | 11,001 |
| Same changes with fused attention scores and softmax | 11,174 | 11,205 | 11,184 | 11,184 |

Each column pools the same three varied 16,384-token ID arrays with
staged speculative decoding, a 512 MiB host row cache, 16 outputs and
no prefix reuse. Each build ran first, second and third once. The
rate is 49,152 divided by the sum of the three prompt times. The timer
excludes upload and graph capture. The median excludes a separate
first pass. The last repeat's sampled IDs matched across all three
builds on each input. Five-second samples peaked at 57 and 66 °C.
Neither the high nor hard memory limit fired in the test scope.

All 23,838,720 FP32 logits matched the Tensor Core control across
three 32-token forced continuations after 2,113, 16,384 and 32,833
prompt tokens. This compares kernel variants within the same path.
See [paired quality results](#paired-quality-results) for scalar execution.

| Experiment | Result | What mattered |
|---|---|---|
| Increase the gate/up tile from 64 to 128 routed tokens | 4.67 vs 2.52 ms for INT4 group 64 on the first card | The larger tile lost despite amortizing unpacking. |
| Keep 64 tokens and double the output channels per warp from 16 to 32 | 2.00, 1.82 and 2.15 ms on the first card vs 2.50, 3.02 and 3.10 ms | Four warps per block with a single inner K step. Times in order for INT4 group 64, INT4 group 128 and INT5 group 128. |
| Down projection with actual peer writes | Original 1.37–1.38 ms, no consistent gain from 16 launch and tile combinations on either card | Retain original. Remote traffic limits the benefit from wider tiles. |
| Four contiguous value loads per selected sparse block | 5.99 vs 6.63 ms for 8,192 rows | Reuse the block address and stage 128 probabilities per head. Keep sequential FP32 addition and handle the final 1–3 values separately. |
| Shared expert and routed experts on separate CUDA streams | One 16K input fell to 10,617 vs 11,019 tokens/s on the wider build | Reject. Both builds gave identical forced logits on a 2,113-token input. |
| Fuse the 256-to-8,192 projection, sigmoid, residual mixing and peer write | 0.568 vs 0.578 ms and 0.581 vs 0.583 ms on opposite links | Marginal with the original operand layout. |
| Pack K fragments for vectorized reads in the fused kernel | 0.436 and 0.448 ms vs 0.566 and 0.571 ms | Excludes packing in the isolated test. Include packing in the full engine measurement. |
| Interleave the two halves of DeltaNet output and publish 16 bytes at once | 0.341 ms vs 0.442 ms in either direction | Overlap remote stores with local work. Keep each token's destination unchanged. |
| Prefetch INT5 low bits and duplicate the high byte 12 bits apart | 2.39 and 2.49 ms vs 2.46 and 2.55 ms with the wider tile | Integer bit extraction only. Each output still uses its original zero point and BF16 scale. |
| Fuse sparse attention scores with softmax | 24 warps with two fragments gave 5.90 and 5.94 ms, split control medians 6.38 and 6.67 ms | Requires 65,664 bytes of dynamic shared memory per block. An initial 1,024-thread variant exceeded its register budget. The comparison uses validated launches with explicit bounds. |
| Form the next recurrent dot product alongside the current output | Best medians 2.68 and 2.75 ms, versus 2.78 and 2.87 ms with the existing pipeline | Control medians also reached 2.31 and 2.39 ms, so this comparison cannot establish a stable gain. |

Synthetic per-kernel timings use CUDA events and device-side comparisons.
Clock and cache conditions vary across a sweep. Only end-to-end trials
include both peers working together, all graph dependencies, and host
engram reads. Never extrapolate the isolated percentages to the model.

#### Fused attention scores

The [score kernel](../src/tensor/score.cuh) assigns three fragments to
each of 24 warps and unrolls the inner K loop twice. Against a
two-fragment kernel with full unrolling, paired medians fell from
5.96 / 5.95 to **4.91 / 4.98 ms** on the two cards. Four fragments
gave mixed results at the same unroll factor (5.02 / 5.20 vs
4.93 / 5.24 ms for three). Three fragments fit the shared memory
budget and preserve the maximum, sequential FP32 denominator and division.

#### Balancing the shared expert

At widths of 1,024 or more the two ranks split shared-expert rows
evenly. Sorting pairs of 128-row blocks by expert ownership reduces
remote transfers while keeping the routed sum in order. Only the rank
combining a token’s results needs its shared-expert output.

With three varied 16K inputs, 16 output tokens, seed 42, a 512 MiB
host cache and no prefix reuse, computing that output once per token
raised warm median prefill **2.0%**, from 11,254 to 11,480 tok/s.
The control used the same score fragments and recurrent pipeline but
duplicated the shared work. Each rate pools 49,152 input tokens per
pass and takes the median of three passes. The builds produced the same
IDs on each input.

### Reusing prefill storage

Checkpoint-order activations let prefill restore plane-compressed
weights directly into the layout needed for projection. The plan
prepares attention output weights once and combines routed input
packing with the shared expert copy. In short KV, buffers with
disjoint lifetimes share space. This funds prepared mixer down
projections and router weights within the [workspace budget](ARCHITECTURE.md#what-is-resident).

The layout checks matched sampled residuals, expert selections and
logits on 68 cases for checkpoint order and 84 for the packing and
preparation changes. Loopback tests used eight slots, long context
and vision available, 512 MiB of host rows, no GPU rows and no prefix
reuse. Each rate is the median of nine requests after one warmup.
The greedy control repeats IDs 1000, 777, 7129 and 482 to fill 1,024
input positions. Decode excludes the first token.

| Median tokens/s | Control | Prepared | Change |
|---|---:|---:|---:|
| Prefill 1,024 | 9,864.5 | 9,902.0 | +0.4% |
| Prefill 2,048 | 10,914.6 | 10,852.1 | −0.6% |
| Prefill 8,192 | 11,259.6 | 11,479.8 | +2.0% |
| Greedy control prefill 1,024 | 10,786.4 | 10,682.8 | −1.0% |
| Greedy control decode | 364.94 | 365.09 | +0.04% |

The 192 control output IDs agreed. Sampled replies changed, so their
decode rates cannot isolate kernel speed. The control reached 11,456.8
tokens/s at 8K in a separate run, close to the prepared result.

### Keeping a 32-token tail on Tensor Cores

An aligned 32-row continuation can use Tensor Cores after at least
64 positions. Each GPU scores 16 index queries. The device check
compares both halves against a 32-query kernel including the causal
cutoff. Standalone short prompts keep the scalar path.

Applying that graph at position zero increased greedy disagreements
on 16 short controls from two to three against restored QAT and from
four to six against original BF16. On 16 longer tool prompts, using
it for the tail reduced mean total variation from 0.10945 to 0.06612
against QAT and from 0.25968 to 0.23091 against BF16. Greedy misses
held at one and three respectively. These fixtures informed the policy.

The timing comparison uses the loopback setup above with one greedy
output for prefill and the 192-token control for decode. All control IDs
matched. The repeat reverses launch order. Capture is outside the timer.

| Workload | Scalar tail | Tensor tail | Tensor repeat | Scalar repeat |
|---|---:|---:|---:|---:|
| 96 prefill | 1,149.4 | 1,896.8 | — | — |
| 864 prefill | 4,494.8 | 5,471.7 | — | — |
| 2,047 prefill | 5,422.7 | 5,706.1 | 5,692.4 | 5,383.0 |
| 2,048 prefill | 11,048.8 | 10,980.7 | 10,803.6 | 10,887.1 |
| 8,192 prefill | 11,454.9 | 11,271.0 | 11,147.1 | 11,129.0 |
| Greedy decode | 367.34 | 365.66 | 364.68 | 364.79 |

The 2,047-token gain repeated. The 2,048-token control measured
0.6–0.8% slower in both orders. The 8,192-token control measured
1.6% slower initially and 0.2% faster on repeat. Neither control
uses the 32-row graph. These timings cannot exclude a small regression.
The first capture of a new graph width is outside the timed runs.

### Paired quality results

All four paths ranked the same tokenized questions with thinking disabled.
The two demonstrations and exact datasets are in the
[reproduction instructions](RELEASE_CHECKS.md#paired-difficult-question-subsets).
Prompts were 319 to 960 tokens with median 435. Each row scores the
highest-probability valid answer letter. The final column measures mean
negative log probability of the correct letter after renormalizing over
the valid choices. Lower is better.

| Execution | MMLU-Pro, 200 | BBH seven-object logic, 100 | Combined, 300 | Choice NLL |
|---|---:|---:|---:|---:|
| Transformers, original BF16 checkpoint | 115 | 60 | 175 (58.3%) | 2.322 |
| SGLang, QAT | 125 | 64 | 189 (63.0%) | 1.931 |
| Native scalar, QAT | 122 | 62 | 184 (61.3%) | 2.067 |
| Native Tensor Core, QAT | 126 | 63 | 189 (63.0%) | 2.013 |

The next table tracks changes when switching from each reference to
native Tensor Core execution. Changed choices include wrong-to-wrong
changes. Intervals are paired percentile bootstrap estimates over
10,000 resamples of these 300 items in percentage points.

| Reference | Changed choice | Gained correct | Lost correct | Accuracy delta | 95% interval |
|---|---:|---:|---:|---:|---:|
| Original BF16 | 51 | 23 | 9 | +4.67 | +1.00 to +8.33 |
| SGLang | 33 | 9 | 9 | 0.00 | −2.67 to +2.67 |
| Native scalar | 33 | 10 | 5 | +1.67 | −0.67 to +4.33 |

Tensor Core prefill tied SGLang on accuracy but gave the correct answers
less probability on average by log score. Its choice NLL rose by 0.082
nats. The native scalar comparison holds the weights and scheduler
fixed and also changes how experts are distributed. The BF16 comparison
changes both checkpoint and implementation. It cannot isolate the effect
of quantization. The intervals describe sampling variability for this
question mix. These are custom subsets with direct ranking. They do not
measure free-form reasoning, writing quality, coding pass rates, long
agent runs or repetition. Neither the win on this mix over the original
checkpoint nor the tie with SGLang establishes general equivalence.

## Prefix reuse on growing prompts

The [scheduler](ARCHITECTURE.md#queueing-and-reuse) selects a branch
by the longest restorable snapshot. On two alternating 8,223-token
prompts differing at offset 30, selecting by common header gave zero
hits on return. Selecting by usable snapshot restored 8,222 tokens
on both returns in an eight-slot CPU test.

With four snapshots, protecting one full graph boundary prevents short
tails from displacing it. The control rotates all four. These CPU tests
simulate one append with a fixed salt, identical leading IDs and maximum
width 8,192. Starting lengths span 8,192 through 65,535 in steps of 17,
giving 3,374 cases per row. The final columns count cases where protecting
the boundary changes how many tokens can be reused.

| Added tokens | Rotating misses | Protected misses | More reused | Fewer reused |
|---:|---:|---:|---:|---:|
| 1 | 14 | 0 | 14 | 12 |
| 16 | 211 | 0 | 211 | 204 |
| 256 | 1,379 | 0 | 1,379 | 891 |
| 2,048 | 2,637 | 0 | 2,637 | 202 |
| 8,192 | 2,839 | 0 | 2,839 | 0 |

Keeping one full-width snapshot costs a recent tail snapshot in some
cases. For 256-token appends the mean number of original tokens needing
replay fell from 15,251 to 2,957. These are planner results. They exclude
concurrent traffic, evictions, changes to the first graph width, output
quality and GPU timing. See the [replay check](RELEASE_CHECKS.md#terminal-checkpoint-verification)
for the seeded GPU comparison.

## Request-local draft vocabulary

A smaller draft vocabulary saves projection work but can miss likely
tokens and force more rejections. The [per-request policy](../src/draft_policy.hpp)
adapts to the generated text. On two NVLink-connected RTX 3090s with
a fully warmed lossless BF16 cache, it raised pooled decode **5.5%**
over full drafts. Only 19 of 48 output hashes matched with rejection
sampling enabled.

The [llamAmpere draft vocabulary map](https://github.com/JakeATX/llamAmpere/blob/3f583aa49d5732d8f2e59a181ef56a57169da31a/src/llama-mtp-vocab.h)
and [copy controller](https://github.com/JakeATX/llamAmpere/blob/3f583aa49d5732d8f2e59a181ef56a57169da31a/common/speculative-copy-ctl.h)
inspired two experiments. Cordite uses contiguous ranges of its own
output weights for learned proposals and a separate, optional
[history lookup](BENCHMARKS.md#copying-and-two-client-batching).
The experiment adapted the idea of
[SGLang's step controller](https://github.com/sgl-project/sglang/blob/c34c9b0ad152aaefb70412ef7394f8d7a11c7c26/python/sglang/srt/speculative/adaptive_spec_params.py)
to proposal coverage. See [architecture](ARCHITECTURE.md#decode) for
the retained IDs and [serving options](SERVING.md#decode-scheduling)
for eligibility. Target projection and rejection correction stay intact.

For each policy we ran the same eight synthetic tasks in direct and
xhigh modes with seeds 73, 97 and 139. Each run generated 384 tokens
with EOS ignored. Prompts had 1,024 tokens except for an 866-token
edit. A warmup preceded each task and mode, and policy order varied
within each seed. Direct runs already applied presence on the GPU.
The instrumented scheduler measured pooled tokens per second after
the first token. The workload included Python code, an edit, math, an
inventory, English, Chinese and Japanese stories, and a language switch.

| Draft policy | Direct | xhigh | Pooled | Same ID hash as full |
|---|---:|---:|---:|---:|
| Full | 231.6 | 254.5 | 242.5 | 48/48 |
| 70K | 222.7 | 268.8 | 243.6 | 12/48 |
| 103K | 238.2 | 272.0 | 254.0 | 27/48 |
| Prompt only | 233.7 | 272.1 | 251.5 | 22/48 |
| Adaptive | 241.9 | 271.6 | 255.9 | 19/48 |

Adaptive won 43/48 pairs against full. Its 0.7% pooled lead over 103K
is too small to recommend it for every workload. For direct English
instructions asking for English, Chinese and code in sequence, the
one-time decision reached 176.7 tokens/s and adaptive reached 217.8.
Direct Chinese alone reached 169.3 with full, 141.1 with 70K and 169.5
with adaptive. These are individual prompts and include forced output
after any stop tokens.

In a separate server trial (seed 77), a 66-token mixed-language
prompt produced 512 direct output tokens. The scheduler used the
70K, 103K and full heads for 94, 118 and 349 projections respectively.
Adaptive reached 225.2 tok/s, full 220.6 and fixed 70K 168.6.
This illustrates switching within one request. The size of the
advantage over full needs more repetitions.

**Why omitted IDs can still win.** At a fixed history let `p` be the
target distribution after the requested sampling filters and `q` the
actual filtered draft distribution. For a proposal `x`, accepting
with probability `min(1, p(x)/q(x))` gives it unconditional mass
`min(p(x), q(x))`. On rejection the sampler draws from the normalized
positive part of `p − q`. That supplies the remaining target mass,
including tokens with `q(x) = 0`. The same reasoning applies when
the proposal puts all its mass on one copied token. This argument
assumes the same target scores and sampling settings at that history.

Changing the draft can consume different random draws. With
`speculative_rejection=false` on both sides, all 36 paired hashes
matched full across six tasks, two modes, three alternative heads
or policies and 512 forced outputs per run (seed 127). In that control
adaptive pooled 258.9 versus 243.6 for full. This tests fixed target
draws, a separate question from answer quality under rejection sampling.

### Longer prompts and replies

We ran each case with seeds 211 and 271, warm prefixes and rejection
sampling. The language tasks used 1,024 input and 1,024 forced output
tokens. Python and writing used 100,352 input and 384 forced output
tokens. Each cell pools decode after the first token in tokens/s.

| Task | Mode | Full | 70K | 103K | Adaptive |
|---|---|---:|---:|---:|---:|
| Language switch | Direct | 240.6 | 195.3 | 236.3 | 257.1 |
| Language switch | xhigh | 277.5 | 257.4 | 263.8 | 272.0 |
| Chinese | Direct | 174.4 | 140.6 | 165.6 | 175.5 |
| Chinese | xhigh | 193.4 | 171.6 | 195.7 | 200.7 |
| Python at 100K | Direct | 269.9 | 279.6 | 300.5 | 287.7 |
| Python at 100K | xhigh | 215.1 | 241.4 | 229.4 | 243.2 |
| Story at 100K | Direct | 169.4 | 180.2 | 179.1 | 179.0 |
| Story at 100K | xhigh | 194.2 | 216.5 | 204.8 | 212.7 |

Adaptive beat full on 14 of 16 pairs and raised pooled decode from
212.0 to 220.5 tokens/s. Full won on the mixed-language xhigh task.
At 100K input, moving from full to adaptive saved about 88 ms on
383 direct Python decode tokens. Reading the prompt from scratch took
over ten seconds. Prefix reuse and answer length matter more to the
user here than a small change in decode rate.

### Integrated checks

A presence penalty changes the ranking of previously generated IDs.
Applying it on the GPU before selection lets eligible direct requests
transfer 62,464 bytes per position instead of 993,280. The xhigh
preset has zero presence penalty, so it provides a useful control.
See [compact sampling](PERFORMANCE.md#speculation-and-sampling) for
fallbacks. All rates are pooled decode tokens/s.

The control uses full drafts and CPU presence penalties. The GPU
variants expose all three draft heads. Each cell pools three Chat Completions requests using
seeds 53–55, 1,024 input tokens, 384 generated tokens and normal stop
handling. We disabled prefix reuse and warmed the full BF16 engram
cache. The two builds ran in separate windows on the same system.
Small differences can reflect timing noise.

| Task | Mode | CPU presence, full draft (tok/s) | GPU presence with full draft | GPU presence with adaptive draft |
|---|---|---:|---:|---:|
| Python LRU | Direct | 225.7 | 302.6 | 327.0 |
| English story | Direct | 152.4 | 186.8 | 198.1 |
| Python LRU | xhigh | 248.1 | 248.1 | 260.0 |
| English story | xhigh | 225.7 | 223.6 | 241.6 |

With full drafts all 21 serial cases matched their original normalized
message hashes, including sampling overrides and a client tool call.
All 12 adaptive hashes in the table changed with rejection enabled.
In two eight-way bursts using fixed target draws, all 16 messages
matched isolated runs.

The local projection layout supports systems without NVLink or room
for extra weights. Tests used a 128 MiB BF16 host cache. The balanced and
forced local projections both matched CPU masking of full projection
scores, including candidate IDs and cumulative probabilities. Across
both KV layouts, 630 independent target vectors matched serial output
byte for byte at widths two through eight. An eight-slot API test
checked default selection, per-request overrides and full-score
fallbacks. A two-slot server started with reduced heads disabled
kept full drafts. In a three-prompt CLI batch all 384 output IDs
matched between adaptive and full drafts with fixed target draws.
The local projection layout has no separate throughput measurement.

The [aggregate data](3090-nvlink.json) under `draft_trials_2026_12_31`
include per-seed decode durations and which policy hashes matched
full in the three scheduler trials, plus per-request rates for the
integrated comparison. The `small` and `wide` keys mean 70K and 103K.

The [warm BF16 benchmark](BENCHMARKS.md#live-bf16-throughput) measures
the adaptive profile on the published context, answer and concurrency
workloads. The [copying and batching trials](BENCHMARKS.md#copying-and-two-client-batching)
explain why those options are separate. Compare the same workloads
when evaluating a change. The 384-token Python example here uses a
different prompt and output budget from the README context sweep.

## Reasoning and token selection

We tested the combined QAT checkpoint with BF16 engrams
on two RTX 3090s with NVLink and 32 GiB of host RAM. Six synthetic coding
histories included a completed client read and a new user turn. For
both high and xhigh, the 12 prompts matched the original checkpoint
encoder token for token. In six xhigh cases from 3,972 to 62,983 input
tokens, the raw output matched both a cold and a cached Chat stream
through the 2,048-token cap. Three cases were still reasoning at that
point. All three produced answers with an 8,192-token allowance.

The [depth replay](RELEASE_CHECKS.md#accuracy-checks-on-a-running-service)
uses seed 131 and the Python queue case. The xhigh request had 62,975
input tokens, 2,788 reasoning tokens and 62,974 cached tokens on replay.
High had 62,974, 153 and 62,973 respectively. Both closed thinking and
produced an answer. The test does not grade the code.

### Isolating the draft model

The offline diagnostic used the serving kernels with layer capture,
BF16 KV and an on-demand 512 MiB BF16 engram cache. With
`speculative_rejection=false`, the scheduler still proposes draft
tokens but uses the target random draws. We compared that path with
full-vocabulary target-only decoding, using the same RNG stream and
sampling parameters. Two runs matched exactly across 5,485 tokens on a
3,983-token writing prompt and 1,024 tokens on the queue prompt.
A 204-token sequence appeared twice in the writing run on both paths.
It listed 35 distinct job IDs from the input. Both runs finished normally.
Recomputing top-k, top-p and token selection independently matched
153 sampled reasoning positions from the target-only run.

With default speculative rejection the writing case ended reasoning
after 1,524 tokens, compared with 4,863 using direct target draws.
The two policies consume different random numbers, so this difference
cannot establish a change in the sampling distribution. These checks
do not measure how often repetitive reasoning occurs.

## Tool arguments at a prefill boundary

Raw generation can select an array where the tool requires an object.
For an unambiguous object or array parameter, [tool handling](SERVING.md#tools-and-structured-output)
can restrict the opening delimiter. Validate the full arguments in the
client. The diagnostic below isolates how graph partitioning can affect
raw output.

The [`tool_numerics` check](../tests/workloads.py) holds a 900-token
history fixed. It tokenizes the synthetic 848-token prompt and a
52-token continuation, then varies how many tokens run through
prefill. At length 896 the graph partition changes from 512 + 256 +
64 plus a scalar tail to 512 + 256 + 128. Tensor and scalar operations
can round differently even with identical token IDs.

In the arithmetic control, the first label began with `[` for prefill
lengths 892–895 and `{` for 896–900. With checkpoint column order,
BF16 rounding at model boundaries and the adjusted recurrent update,
all nine splits chose the object. The test also checks a fresh generated
history because the model can reach the label at a different position.

The following SM86 comparison measures each variant against the
same restored QAT reference with an 8,192-token padded batch limit.
BF16 boundaries cover convolution, gating, attention, routing and
expert products. The recurrent path forms the prediction before
subtraction, separates query normalization and scaling, and rounds
the FP32 outer product before adding it to state.

| Arithmetic | First-layer expert sets changed | Greedy changes outside label splits / 58 | Greedy changes on splits / 10 | Mean total variation / 68 |
|---|---:|---:|---:|---:|
| Control | 24 | 11 | 5 | 0.1935 |
| BF16 boundaries | 3 | 10 | 5 | 0.2047 |
| With column order | 4 | 11 | 0 | 0.1250 |
| With recurrence changes | 4 | 12 | 0 | 0.1594 |
| With both | 4 | 11 | 0 | 0.1144 |

All five fewer greedy disagreements with the combined settings came
from splits of one history. The other 58 cases still had 11 differences.
At 8K, median prefill fell from 11,456.8 to 11,029.5 tok/s in a
five-request comparison with a 512 MiB host cache and no prefix reuse.
Restoring column order added copies in that test. [Workspace reuse](#reusing-prefill-storage)
lets the engine write activations in checkpoint order directly.

### Numerical agreement with Transformers

We used the [original model](https://huggingface.co/Qwen/Qwen4-35B-A3B)
and the [full model test](RELEASE_CHECKS.md#per-layer-inference-comparison)
with Transformers 5.27.1, PyTorch 2.14.1+cu130 and safetensors 0.8.0.
The model class was `Qwen4MoeForConditionalGeneration`. Text inference
used eager attention, eager experts, PyTorch convolution and gated
delta, no KV cache and right-padded batches capped at 32,768 tokens.
The test read BF16 embedding rows on demand and loaded one decoder
layer at a time. This executes the model forward, including its masks
and position handling. It does not reproduce a running SGLang, vLLM
or TokenSpeed server.

The native engine used its existing QAT weights and BF16 engrams.
Both Transformers passes ran the same model code, once with the
original BF16 weights and once with restored QAT weights. The second
pass measures how closely the engine implements its own checkpoint.

On the [boundary and tail fixtures](RELEASE_CHECKS.md#per-layer-inference-comparison),
the engine differed from restored QAT on **14 of 116 greedy predictions**
across 99 histories, and from original BF16 on 25. Multiple prefill
splits of the same history count separately here. Against restored QAT,
mean total variation across splits was 0.10404. All ten splits of the
900-token history chose the object with the prepared layout, while the
original BF16 model chose a different token. For the fixed history, the object-minus-array logit gap was
−3.375 with original BF16 and +10.375 with restored QAT in the batched
reference. The distinction persisted with a batch of one (−5.000 and
+2.250). A schema check and a model-agreement check serve different
purposes.

Every same-weight residual sample already differed at layer 0. Across
116 cases the mean relative L2 error was 0.00418 there and 0.22318 at
layer 39. The selected
expert sets differed in 8 and 65 cases at those layers respectively.
One of the 14 greedy differences was a tie in the reference. Rounding
the final native logits to BF16 offline left all 14 differences in place.
No complete logit row matched. The full parity check still fails.

### Isolating drift across all 40 decoder layers

We captured a 512-token synthetic fixture twice with the installed
QAT weights, once as a single Tensor Core prefill and once as 512
scalar steps. The fixture concatenated the first and last 128 tokens
of the writing prompt and 256 tokens from its generated continuation.
The diagnostic captured intermediate activations in a separate build.
No serving request data was used.

For each layer in Transformers we supplied the native input residual,
then replaced the post-attention residual, the mixture-of-experts
input and the feed-forward output in turn with the corresponding
native values. This measures each block with matching inputs. Values
are mean relative L2 over 20,480 layer and position pairs per path,
using the native tensor norm as denominator.

| Block | Prefill | Scalar decode |
|---|---:|---:|
| Attention, including its input mixer and residual update | 0.0011792 | 0.0012016 |
| Feed-forward input mixer | 0.0001974 | 0.0002087 |
| Feed-forward output including routing | 0.0003828 | 0.0004180 |
| Feed-forward output with native expert IDs and weights supplied | 0.0003123 | 0.0003251 |

With identical mixer outputs, Transformers selected a different set of
eight experts at 5 positions in prefill and 10 in scalar decode. Eight
of those 15 cases had a tie at the cutoff in the reference scores.
Supplying native IDs and weights to Transformers reduced the maximum
relative feed-forward difference from 0.337 to 0.00663 in prefill and
from 0.343 to 0.00343 in decode. Routing can amplify small differences
on individual rows. Nothing here establishes how often that changes
a completed answer. This test covered a single short sequence and did
not exercise sparse selection at long context.

We then recomputed every router dot product on CPU in FP64, rounded
once to BF16 and broke ties by lowest expert ID, as Cordite does.
This control agreed with Cordite on all 15 rows where the engines
disagreed. It also agreed on all 20,480 scalar rows. On nine other
prefill rows **both** GPU implementations picked a different expert
set from the control. In all nine, at least one disputed score was
within 0.0000054 of a BF16 rounding midpoint. This is consistent with
small accumulation differences changing which experts run. The CPU
calculation is a diagnostic with an explicit tie rule, not a claim
that one engine's output is more correct.

A separate capture reset the inputs to each attention core and its
output projection independently. We compared the GPU results to
Transformers on the same 512 tokens, with the same relative L2 metric.

| Component | Prefill | Scalar decode |
|---|---:|---:|
| Linear attention before output projection | 0.0000596 | 0.0004907 |
| Full attention before output projection | 0.0002970 | 0.0006610 |
| Linear attention output projection | 0.0000060 | 0.0001323 |
| Full attention output projection | 0 | 0.0001354 |

Replacing the reference chunked DeltaNet operation with its recurrent
version changed the first row to 0.0000474 and 0.0004898. The scalar
gap remained. For zero-based layers 2 through 39 we also recomputed
the post-attention residual on CPU with the captured block output,
FP32 normalization, FP64 gate dot products and BF16 rounding at the
model boundaries. Mean relative errors were 0.00000070 and 0.00000033.
The first two layers use the initial embeddings and engram injection,
respectively, so this last check excluded them.

## Choosing model weights

### Comparing checkpoint revisions in Cordite

We tested three checkpoints on two RTX 3090s with
NVLink, using the same BF16 engram source, a 512 MiB host cache,
BF16 KV, eight slots and a single active request. The offline driver
used the serving scheduler and CUDA libraries. It joined separately
stored expert tensors in numeric order, preserved all packed values,
and used each release's own MTP weights. The raw AWQ repository
requires a conversion and was tested with a private adapter.

- The fused Cyankiwi QAT-HAWQ revision was `dce1f6df`.
- [Cyankiwi QAT](https://huggingface.co/cyankiwi/Qwen4-35B-A3B-QAT/tree/e11e2e06fdaf60fa7384c17bf24e22ae94f829cd)
  changed 1,066 of 1,498 compared tensor payloads after joining split
  experts. Vision and MTP matched the fused revision.
- [Ar4ikov AWQ](https://huggingface.co/Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16/tree/aa7f894d9af58db35e1a9ca69ffc715ebbce4ac2)
  used asymmetric INT4 experts in groups of 128. All 31 MTP tensors
  differed from the fused QAT model. The model allocation per GPU
  decreased from 14,269,350,528 to 13,300,466,304 bytes.

The pilot sampled eight histories per domain from the
[extended corpus](BENCHMARKS.md#extended-distribution-results).
For each domain we kept histories of at most 544 tokens including
targets and used Python `random.Random(1231).sample` in corpus order.
The 40 histories yielded 8,160 fixed next-token predictions. We
used Transformers 5.27.1 with the original BF16 weights for forward
KL in nats. No sampling or MTP was used in this part.

| Pilot model | Perplexity | KL from BF16 | Correct next tokens |
|---|---:|---:|---:|
| Transformers BF16 | 4.18338 | 0 | 5,684 |
| Transformers with fused QAT weights | 4.11219 | 0.058989 | 5,689 |
| Cordite fused QAT | 4.11383 | 0.059843 | 5,679 |
| Cordite split QAT | 4.16616 | 0.044862 | 5,700 |
| Cordite AWQ | 4.23996 | 0.067810 | 5,661 |

The same-weight KL from Transformers QAT to Cordite was 0.012788.
The two picked different top tokens at 325 of 8,160 positions.

For throughput we used the synthetic writing prompt and two shortened
versions of the queue history with the last 60 tokens preserved.
Each cell gives median prefill / decode tokens per second. We ran one
warmup per length followed by seeds 42, 113, 131 and 7 with a 384-token
cap, xhigh thinking, default speculative rejection and no prefix hits.
Prefill divides prompt length by time to first token. Decode excludes
the first token and its latency. Sampled lengths and acceptance vary.

| Cordite model | 3,983 tokens | 8,192 tokens | 16,384 tokens |
|---|---:|---:|---:|
| Fused QAT | 7,506 / 224 | 10,803 / 245 | 10,659 / 247 |
| Split QAT | 7,465 / 256 | 11,293 / 233 | 11,094 / 246 |
| AWQ | 7,900 / 205 | 11,561 / 215 | 11,390 / 215 |

Timing variation exceeds some of the prefill gaps. For example, an
independent 8K run measured 11,421 / 248 for fused QAT and 11,097 / 214
for AWQ. Each matched all 94 recorded outputs on repeat, including 12
sampled sequences, two trajectory score arrays and 80 per-history
metric arrays.

Each checkpoint matched all 130 cold versus cached full-vocabulary
score rows at ten prompt lengths from 8,191 to 62,975. With the same
target random draws, six draft-assisted generations per checkpoint
matched target-only output through EOS or a 1,024-token cap. The
[resident regression](RELEASE_CHECKS.md) also passed on fused QAT
across 13 boundary lengths, 169 score vectors and 1,664 draws.
In 36 default-sampling generations across the three models, two
synthetic prompts and six seeds, all closed reasoning within 8,192
tokens. None repeated a 64-token reasoning span. Shorter paraphrased
loops can evade this check. These trials do not grade answer quality
or measure agent success.

### QAT revisions on the extended sample

We compared both QAT releases in Cordite on all 635 histories of the
[extended sample](BENCHMARKS.md#extended-distribution-protocol).
Each domain contributes 20,480 targets. We recomputed Transformers
5.27.1 eager BF16 scores with a padded batch budget of 24,576 tokens
and checked the full 248,320-token vocabulary against each native run.
We forced the continuation one token at a time, without prefix hits or
drafts. AWQ only ran on the pilot.

| Model | PPL | Mean KL from BF16 | Mean TV | Top-token differences vs BF16 | Correct next tokens |
|---|---:|---:|---:|---:|---:|
| Transformers original BF16 | 3.41820 | 0 | 0 | 0 | 75,917 |
| Cordite fused QAT | 3.37364 | 0.052705 | 0.05870 | 6,586 | 75,922 |
| Cordite split QAT | 3.43642 | 0.040788 | 0.05091 | 5,718 | 75,815 |

| Domain | Fused PPL | Split PPL | Fused KL | Split KL |
|---|---:|---:|---:|---:|
| Wiki | 7.31684 | 7.46413 | 0.071691 | 0.054762 |
| C4 | 12.17361 | 12.31911 | 0.047367 | 0.036317 |
| Python | 1.89498 | 1.93435 | 0.103700 | 0.072848 |
| Tool calls | 1.05907 | 1.06781 | 0.005086 | 0.005564 |
| GSM8K solutions | 2.44467 | 2.52316 | 0.035681 | 0.034450 |

Split QAT tracked BF16 more closely on average. It assigned less
probability to the supplied text on average in each domain. Tool-call
KL rose slightly, while correct tool tokens increased from 20,206 to
20,217. These are fixed next-token tests. We did not run an agent
benchmark or establish a change in reasoning-loop frequency.

We resampled whole histories with replacement within each domain,
using the same draws for both models, 10,000 replicates and NumPy
`default_rng(1231)`. The paired 95% percentile intervals for split
relative to fused QAT were +1.53% to +2.21% for PPL,
−0.01368 to −0.01021 nats for mean KL and −0.2124 to +0.0010 percentage
points for next-token accuracy. The accuracy interval includes zero.
These intervals reflect variation across the sampled histories only.

## Offline GPU lookup tests

Serving uses CPU expansion for the complete lossless BF16 table.
Faster isolated unpacking produced little benefit in [two-GPU
inference](BENCHMARKS.md#parallel-lookup-during-inference). In particular,
avoiding more host reads with duplicate grouping took fresh median
first-token time from 1.276 to 1.278 seconds. The variants below are
test targets. [Mapped FP8](SERVING.md#gpu-lookup-for-a-full-fp8-table)
is a separate serving option.

### Moving BF16 unpack to the GPU

The [offline comparison](RELEASE_CHECKS.md#gpu-lookup-of-lossless-rows)
uses the same lossless CPU encoder for all four paths. The three GPU
paths copy the 52 MiB exception list and exponent lookup table to
each GPU. The [kernel](../src/pack_gpu.cuh) assigns a warp to a row.
One lane walks the variable-length exponent stream. All 32 lanes
then rebuild four BF16 words each using their sign and fraction bytes.
An exception takes its original bytes directly from GPU memory.

- CPU gather batches 176-byte slots in token order. For wide prefill
  it uploads tiles of up to 2,048 tokens to both GPUs. Each GPU
  reconstructs all 16 rows per token.
- Mapped lookup splits the 16 hash heads evenly. Each GPU computes
  its row IDs from the current and preceding tokens, reads pinned
  slots over PCIe, and writes expanded rows locally and to its peer
  over NVLink. This removes CPU gather and the two bulk uploads.
- The VRAM variant adds 411,200 direct-mapped slots per GPU. A warp
  acquires a tag before reading or filling its row. Contenders read
  the immutable backing slot without waiting or publishing. They
  count as misses. Hits avoid both PCIe reads and decoding. Tag
  operations, counters and peer writes still run.

The [test runtime](../src/pack_runtime.cuh) borrows space from the
short-context pool. It retains the complete host table in all modes.
The [timings](BENCHMARKS.md#gpu-lookup-of-lossless-rows) include
the costs of the different staging schedules. They cannot isolate the
cost of PCIe reads or the exponent decoder. These are experimental
paths compiled only into `check_pack_gpu`.

### Parallel lossless CUDA decoding

On one RTX 3090, unpacking 131,072 compressed rows already in VRAM
took **104.448 µs**, down from **648.176 µs** with the serial decoder
(6.21×). Reading the same number of rows from mapped RAM took
1,820 µs, down from 2,013 µs (1.11×). For single-token mapped lookup
with hashing, changing the decoder and using precomputed reciprocals
reduced 10.880 µs to 3.115 µs (3.49×).

These are isolated CUDA operations. The [two-GPU inference
comparison](BENCHMARKS.md#parallel-lookup-during-inference) tests the
same [CUDA kernels](../src/warp_kernels.cuh) with full-domain lookups,
peer writes, real model layers and speculative decoding.

The [test encoder](../tests/warp_unpack.cu) keeps the same 176-byte slot
and raw exception decisions as the CPU codec. It separates the two-bit
exponent tags from the remaining variable-length bits. Each warp reads
the slot in 22 adjacent eight-byte pieces. A lane uses ballots and bit
counts to locate the suffixes for its four BF16 values. It reconstructs
their original bits without walking the preceding codes serially.

The 32 bytes of tags leave 128 bits for suffixes. Each original
literal uses 18 of those bits, so at most seven literals fit. The
parallel format adds one delimiter per literal. A side byte per row
covers all seven possible extra bits and is read only on spill. The
real sample needed it for 10 of 131,072 rows. Including 213,000 raw
exceptions, the parallel payload occupies **28,375,162,368 bytes (26.43 GiB)** with 75.34 MiB left
in 26.5 GiB. CUDA registration, model state and process memory need additional
space beyond this figure.

#### Kernel timing

All cells are microseconds. Within each group, compare the same token
count. Contiguous cases process all 16 heads per token. Hashed cases
process eight heads with a second local output in place of a peer
write. They use the checkpoint multipliers and smaller hash domains
that fit the sample. The reciprocal path computes the same signed
remainder using a high multiply and at most one correction. Upload
times include the pinned copy and subsequent kernel where needed.
The BF16 copy reads uncompressed rows.

| Source and lookup | Decoder | 1 token | 5 tokens | 2,048 tokens | 8,192 tokens |
|---|---|---:|---:|---:|---:|
| VRAM | Serial | 9.235 | 9.728 | 167.936 | 648.176 |
| VRAM | Parallel | 1.877 | 2.048 | 30.720 | 104.448 |
| VRAM | BF16 copy | 1.231 | 1.280 | 24.576 | 84.480 |
| Mapped RAM | Serial | 9.947 | 11.431 | 511.056 | 2,012.835 |
| Mapped RAM | Parallel | 2.731 | 3.520 | 461.312 | 1,820.160 |
| Mapped RAM | BF16 copy | 2.176 | 3.371 | 643.072 | 2,552.815 |
| Upload then unpack | Serial | 18.815 | 18.923 | 615.872 | 2,343.890 |
| Upload then unpack | Parallel | 10.280 | 10.174 | 477.856 | 1,857.455 |
| Upload then unpack | BF16 copy | 2.311 | 3.495 | 647.104 | 2,556.385 |
| Mapped RAM with hash | Serial | 10.880 | 11.392 | 282.656 | 1,096.700 |
| Mapped RAM with hash | Parallel | 3.370 | 3.968 | 266.240 | 1,034.690 |
| Mapped RAM with hash | Parallel + reciprocal | 3.115 | 3.712 | 266.208 | 1,034.705 |
| Mapped RAM with hash | BF16 copy + reciprocal | 2.495 | 3.157 | 324.608 | 1,277.950 |

#### Cache replay

The [trace test](../tests/warp_trace.cuh) uses the original checkpoint
hash domains and full row IDs for cache tags. For payloads, it maps
each ID modulo 131,072 into the BF16 sample. This preserves the row
reuse and collision patterns of the input histories. It does not model
the full table's address translation costs. Each rank runs separately
on the same GPU. Pairs below give **two-token heads / three-token
heads**. The first column of times covers the first 12,096 tokens in
one bulk lookup. The last covers each of the remaining 192 positions
in sequence, using known tokens. No model generation takes place.

| VRAM policy | Fresh hit % | Fresh bulk µs | Repeat hit % | Repeat bulk µs | Fresh single µs |
|---|---:|---:|---:|---:|---:|
| Bypass | 0.0 / 0.0 | 1,503 / 1,519 | 0.0 / 0.0 | 1,502 / 1,518 | 3.189 / 3.269 |
| Expanded | 23.7 / 9.9 | 1,155 / 1,365 | 42.9 / 25.7 | 866 / 1,122 | 3.445 / 3.888 |
| Packed | 24.4 / 10.4 | 1,142 / 1,355 | 50.9 / 36.3 | 725 / 959 | 3.563 / 3.851 |
| Packed 32-way | 24.2 / 10.8 | 1,149 / 1,369 | 78.4 / 72.2 | 282 / 395 | 3.712 / 4.021 |
| 32-way bulk only | 24.1 / 10.8 | 1,152 / 1,368 | 78.5 / 73.4 | 282 / 374 | 2.981 / 3.056 |
| 32-way bulk only, 64 MiB | 23.4 / 9.6 | 1,153 / 1,368 | 60.8 / 35.2 | 627 / 995 | 2.981 / 3.056 |

Expanded and packed direct mapping fit 411,200 and 593,920 rows
respectively in the same 106,912,000 bytes per rank including tags.
The 32-way version probes a set in parallel, takes a matching or empty
slot when available and reads the immutable backing row on contention.
The bulk-only variants bypass the GPU cache for single-token lookups
and use one warp per block instead of eight. Both changes contribute
to the single-token comparison.

**The most promising policy here was 32-way caching during bulk lookup
with direct mapped reads for individual tokens.** On repeats the slower
rank fell from 1,518 to 374 µs. On fresh text the saving on that rank
was only 151 µs. Checking and updating the cache on every single-token
step cost more than it saved. The smaller 64 MiB budget kept most of
the fresh benefit and lost much of the repeat benefit.

The [reproduction procedure](RELEASE_CHECKS.md#parallel-cuda-row-test)
covers synthetic stress, sample selection, cold and repeated histories
and the timing protocol. All three runs passed the word comparisons,
including both local destinations in all 1,944 replay cases. See
`warp_unpack_2026_12_30` in the [aggregate data](3090-nvlink.json).

A boundary sweep passed **33,554,432 synthetic rows** across
256 seeds. Half the rows exercised GPU encoding and round-trip checks,
a quarter mapped decoding and a quarter device decoding. The cases
included 4,966,621 suffix spills and 15,760,563 raw exceptions. These
deliberately difficult inputs test bit preservation. They do not
measure model quality or the frequency of exceptions in the checkpoint.

#### Grouping duplicate histories before host reads

Many tokens in a bulk lookup need exactly the same eight rows on one
rank. A cache miss can race with another warp still filling the entry.
In this experiment a short GPU pass chooses one representative for
each matching token history before any row loads. A match requires
the actual token IDs to agree after applying the model's history reset
rule. After six unsuccessful probes a token does its own lookup.
A final kernel copies the representative's results to both outputs.

| Cache per rank | Group duplicates | Fresh reads avoided % | Fresh µs | Repeat reads avoided % | Repeat µs |
|---|---|---:|---:|---:|---:|
| None | Yes | 35.8 / 16.7 | 1,049.6 / 1,344.5 | 35.8 / 16.7 | 1,049.6 / 1,344.5 |
| 64 MiB | Yes | 45.4 / 20.5 | 884.7 / 1,256.3 | 81.5 / 45.7 | 302.1 / 836.6 |
| 102 MiB | No | 24.1 / 10.8 | 1,151.0 / 1,369.1 | 78.5 / 73.5 | 275.5 / 372.7 |
| 102 MiB | Yes | 46.0 / 21.5 | 884.7 / 1,256.5 | 99.0 / 82.0 | 134.1 / 262.1 |
| 160 MiB | No | 24.1 / 11.0 | 1,151.0 / 1,369.1 | 79.3 / 89.9 | 264.2 / 146.4 |
| 160 MiB | Yes | 46.1 / 21.8 | 884.7 / 1,255.4 | 99.9 / 99.3 | 133.1 / 148.5 |

Pairs give two-token / three-token heads. The 102 MiB label rounds
106,912,000 bytes. Grouping uses another 179,456 bytes of device
scratch per rank. Times cover 12,096 tokens including table reset,
grouping, lookup and copying where applicable. The persistent cache
survives between histories. The percentage counts rows served by the
cache or copied from a representative, each counted once. A rare raw
row or overflow byte can still require additional memory access.

At 102 MiB, grouping saved 23% / 8% of fresh lookup time and
51% / 30% on repeats. The 160 MiB cache gave little extra benefit
on fresh text. For repeated three-token histories, grouping at that
capacity was slightly slower than the cache alone. These ranks ran
separately. Adding their savings would overstate the benefit on a
parallel system.

All 1,944 comparisons passed, checking full row IDs and both outputs
against sampled BF16 rows. The single-GPU replay limits above apply.

#### Creating the parallel format on the GPU

The [experimental encoder](../src/warp_kernels.cuh) assigns one warp
to each input row. A prefix sum gives each lane its own suffix and
literal positions. Rows that need a raw exception get a unique index
from a device counter. Their physical order can differ from the CPU
order. Decoded values must still match the original 256 bytes.

Three launches encoded the same 131,072 sampled BF16 rows from pinned
host memory to pinned host slots. The raw exception array stayed on
the GPU. Copying the whole input to VRAM, packing it and copying the
slots back took a median **4.428 ms**. Overlapping these operations
in tiles of 16,384 rows took **3.039 ms**. At 4,096 rows it took
**2.914 ms**. Writing directly into mapped RAM varied from 3.067 to
4.542 ms across launches. The experiment did not bind memory to a
specific NUMA node.

Every round decoded the result and checked the original BF16 words.
The first round also checked the side bytes and non-exception slots
against the CPU encoder. These measurements exclude loading the
checkpoint, pinning memory, verifying output and assembling a complete
table. Direct loading from the checkpoint into this GPU encoder
remains unmeasured.

The [two-GPU test](RELEASE_CHECKS.md#full-table-parallel-lookup)
instead converts an existing CPU-compressed table in place. One GPU
decodes the serial slots into a temporary BF16 tile, encodes it in
parallel, restores the original raw indices and decodes the new slots
to check every BF16 word. The tile and side bytes then go back to host
RAM. This took 5.52 seconds for the entire table after loading and
registering the original. It adds to the CPU warmup cost. Conversion
is one way in this test, so all serial controls run first. The
experimental runtime restricts these modes to the short context pool.
