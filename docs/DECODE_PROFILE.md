# Decode profiling

Start with [single-stream](BENCHMARKS.md#live-bf16-throughput) and [eight-stream](BENCHMARKS.md#eight-clients-on-the-live-bf16-service) compressed BF16 results
for the current measurements, or the [FP8 sweep](BENCHMARKS.md#context-and-speculative-decode)
for the server settings used in the December 29 kernel comparisons. The profiles below isolate work inside the
engine. Fixed proposals control what gets verified on each pass.
They cannot predict how many proposals a sampled request will accept.
These profiles predate adaptive vocabulary selection, GPU presence
penalties and grouped expert reads at widths four through seven.
For those changes see the [draft comparison](RESEARCH.md#request-local-draft-vocabulary)
and [multi-client trials](BENCHMARKS.md#copying-and-two-client-batching).

- [Verification costs](#where-verification-time-goes) and [kernel comparisons](#parallel-mixers-and-sparse-indexing)
- [Eight-way decode](#eight-way-decode) and [concurrent HTTP streams](#eight-concurrent-http-streams)
- [Earlier target-only traces](#target-only-traces-before-grouping) and [trace reproduction](#reproduce-the-native-target-trace)

## Single-stream verification · 2026-12-29

The [single-stream comparison](BENCHMARKS.md#single-stream-decode-and-prepared-weights)
uses four fixed proposals and a five-position verification per round.
The event pass has the new execution optimizations disabled. It covers
32 measured rounds per length. The wall times below exclude host
sampling, stashing, and HTTP overhead. The projection timer measures
only GPU 0. The two GPUs overlap.

| History | Four drafts | Verification | All five vocabulary projections | Host time outside graphs |
|---:|---:|---:|---:|---:|
| 1,024 | 3.047 ms | 10.300 ms | 2.287 ms | 71 µs |
| 8,192 | 3.181 ms | 10.744 ms | 2.284 ms | 75 µs |
| 16,384 | 3.207 ms | 10.850 ms | 2.286 ms | 83 µs |

Verification accounts for about 77% of replay wall time. The head
and host columns overlap the first two columns in this accounting.
The host residual includes preparation, launch and synchronization.
The [reproduction steps](RELEASE_CHECKS.md#single-stream-execution-check)
also cover the wider accuracy checks and HTTP comparison.

### Where verification time goes

We traced the execution settings selected above with grouped experts,
sharded draft embeddings and prepared prefill weights. These fixed-ID
experiments use a 512 MiB FP8 host cache, no GPU engram lookup and a
single stream on eight configured slots. A proposer makes one to four
calls. The target then scores two to five positions in one call.
The continuation always accepts the supplied IDs. The [HTTP measurements](BENCHMARKS.md#context-and-speculative-decode)
also include real sampling and rejected drafts.

The table gives **untraced target milliseconds**. Each cell averages
two controls bracketing three candidate runs with 16 timed rounds per
control after four settling rounds. The E5M2 row uses the long KV
allocation at the indicated length.

| History | Width 2 | Width 3 | Width 4 | Width 5 |
|---|---:|---:|---:|---:|
| 1,024 | 7.206 | 8.012 | 8.849 | 9.845 |
| 8,192 | 7.541 | 8.323 | 9.209 | 10.549 |
| 16,384 | 7.637 | 8.437 | 9.345 | 10.802 |
| 65,536 | 8.023 | 8.925 | 9.964 | 11.753 |
| 261,120 | 9.742 | 10.942 | 12.493 | 14.276 |
| 65,536 E5M2 | 8.115 | 9.046 | 10.098 | 12.036 |

A separate Nsight Systems capture covered 150 draft calls and 60
verification calls. At each BF16 length there were 30 single-position
drafts and three verifications at each width. These figures include
trace overhead. The span runs from the first device activity to the
last across both GPUs, including gaps. Each busy column counts the
union of kernels, copies and memset intervals on that GPU. The final
columns show how much of the span had activity on only one GPU or
neither. Dependencies, launch delays and workload imbalance can all
leave gaps. An idle interval alone cannot establish how much time a
GPU spent waiting for its peer.

| Five-position verification | Span ms | GPU 0 busy | GPU 1 busy | Only one busy | Neither busy |
|---|---:|---:|---:|---:|---:|
| 1,024 | 9.915 | 8.889 | 9.176 | 1.389 | 0.188 |
| 8,192 | 10.397 | 9.235 | 9.691 | 1.487 | 0.190 |
| 16,384 | 10.449 | 9.350 | 9.763 | 1.399 | 0.193 |
| 65,536 | 11.133 | 9.907 | 10.443 | 1.533 | 0.191 |
| 261,120 | 13.864 | 12.545 | 13.103 | 1.682 | 0.199 |

Mean kernel milliseconds per GPU for a five-position verification
follow. The two ranks execute concurrently. Individual kernel times
can overlap, and the table omits small operations.

| Operation | 1,024 | 261,120 |
|---|---:|---:|
| Residual mixers, normalization and injection | 2.437 | 2.398 |
| Attention input and output projections | 1.884 | 1.897 |
| Routed experts, grouping and combination | 1.757 | 1.823 |
| Recurrent updates, convolution and gated norm | 0.846 | 0.833 |
| RoPE, key scoring and attention over visible values | 0.633 | 0.811 |
| Router and shared expert | 0.608 | 0.596 |
| Vocabulary matrix | 0.485 | 0.492 |
| Sparse index including projection and selection | 0.153 | 3.752 |
| Draft KV repair after target scoring | 0.104 | 0.103 |

The index accounts for 3.60 ms of additional per-GPU work. At 261,120
tokens the scan alone took 2.373 ms and exact selection took 1.247 ms.
The model scores the full compressed history before attending to the
winners. Attention over the selected tokens is comparatively flat.
The vocabulary matrix took 0.441 ms of a 0.763 ms traced **draft**
span at 1,024 tokens, repeated once per proposal.

### Sharing reads across positions

The first sweep kept the original floating-point reduction order.
One variant loaded each 8,192-element mixer weight row once per warp
and accumulated several positions. The other reused a compressed key
across queries with independent causal bounds. Both variants and their
combination reproduced the control's scores. Reducing the number of
loads also reduced available parallelism in the mixer.

| History | Mixer only | Index only | Both |
|---|---:|---:|---:|
| 1,024 | +2.11% | +0.14% | +2.17% |
| 8,192 | +2.09% | −0.11% | +2.03% |
| 16,384 | +1.73% | <0.01% | +1.78% |
| 65,536 | +1.63% | −0.73% | +0.66% |
| 261,120 | +1.36% | −3.31% | −2.04% |
| 65,536 E5M2 | +1.69% | −0.55% | +0.73% |

Entries are the mean of four relative changes in verification latency
against the paired controls. Negative is faster. The index variant
saved only 0.33% at the median of the 24 length and width combinations.
These two experiments remain in the offline harness only.

### Parallel mixers and sparse indexing

The second sweep tested three changes. The mixer assigns a warp to
each position in one block, giving all warps the same weight row.
The index scan keeps a query in registers, interleaves four independent
head reductions and schedules adjacent blocks on the same key range.
Each GPU still scores its own index. The selector loads eight stripes
of scores before histogram updates and winner collection. It keeps
the exact cutoff, tie order and fallback for tied buckets.

This time the comparison includes **the complete set of draft calls
plus verification**. The table reports mean changes in round latency
over the four depths, relative to the controls before and after the
sweep. Columns one through three each use just the named change.
Negative is faster.

| History | Parallel mixer | Register scan | Batched selector | All three |
|---|---:|---:|---:|---:|
| 1,024 | −2.24% | −0.07% | +0.02% | −1.45% |
| 8,192 | −2.49% | −0.25% | +0.03% | −2.60% |
| 16,384 | −1.98% | −0.60% | +0.47% | −2.61% |
| 65,536 | −1.16% | −1.19% | −0.36% | −4.18% |
| 261,120 | −1.00% | −6.06% | −2.48% | −10.09% |
| 65,536 E5M2 | −1.44% | −1.50% | −0.39% | −3.92% |

The combination reduced round latency in 23 of 24 cells. At 1,024
tokens and three drafts the measured time rose from 11.031 to 11.071 ms.
At 261,120 tokens and three drafts it fell from 15.261 to 13.384 ms.
At four drafts and that length it fell from 18.156 to 16.739 ms.

We selected the lowest mean relative round time among configurations
that improved the median by over 1% or the longest history by over 5%.
The filter also required under 1% regression in each length and depth
average and under 4% in every individual cell. The combination reduced
median latency by 3.53%. All seven combinations and the repeated control
matched the baseline on 144 full FP32 score vectors and 144 compact
shortlists each, including the E5M2 fixture. This checks consistency
with the existing engine, without establishing parity to an independent
BF16 implementation. The device tests also cover the full index extent,
a nonzero KV offset, skipped and future keys, tied scores, mixer gates
and the terminal mixer without injection.

Use the [reproduction commands](RELEASE_CHECKS.md#context-and-verification-profiling)
and [server settings](SERVING.md#optional-execution-settings) to
compare on another system. The [aggregate data](3090-nvlink.json)
contains the two sweeps, device spans and sampled workloads under
`context_decode_2026_12_29`. The second sweep uses the numeric bit
combinations documented in the release checks. Each fixed-round array
is ordered by draft depth, with draft and target milliseconds in each pair.

## Eight-way decode

Measured 2026-12-27 and 2026-12-28 on two RTX 3090s with NVLink. This investigation
uses the QAT-HAWQ checkpoint, the original BF16 engram rows and BF16
short-context KV. Both servers ran on the same machine, one at a time.
Only the native engine and the local SGLang fork ran on the cards.
The [source comparisons](#implementation-comparisons) identify ideas
for experiments. They do not rank third-party binaries by speed.

## Projection sweep · 2026-12-28

A six-round Nsight Systems trace of the 32-row private verifier
measured 6.07 ms of routed expert work, 4.47 ms for attention input
projections, 1.96 ms for attention output projections and 3.83 ms
for vocabulary projections per GPU per round. The vocabulary time
includes three draft heads. These are summed kernel times.

We varied channel count per warp, input tile width, register use,
the reduction schedule and weight layout. Computing several output
channels per warp shares activation loads and BF16 conversions. The
eight-position implementation assigns the last three reduction steps
to separate lanes for each position while keeping the same addition
tree. We kept the lossless packed BF16 weight planes. A separate
eight-position draft repair pass reduced register pressure on wide
verification. All these trials used the original weight precision.

| Isolated kernel on synthetic inputs | Before | Candidate |
|---|---:|---:|
| 6,176 outputs, 32 positions | 113 µs | 84 µs |
| 124,160 outputs, 32 positions | 1.92 ms | 1.44 ms |
| 124,160 outputs, 24 positions | 1.54 ms | 1.10 ms |
| 124,160 outputs, 8 positions | 0.65 ms | 0.51 ms |

Each measurement is the best of three CUDA event batches, five repeats
for vocabulary size and 50 for the smaller matrix. All variants matched
the baseline FP32 output arrays byte for byte. Input activations and
weights are synthetic. The 6,176-output test uses a single projection.
Real layers have separate matrices and output buffers.

In the expert sweep we tried sharing the dequantized weights explicitly,
using an entire warp for one down-projection output and limiting
registers to allow eight blocks per SM. With the new input projections
and heads the 32-row control measured 31.90 and 31.94 ms. The alternatives
took 32.04, 33.86 and 32.03 ms. None provided a reliable improvement.
Keep the existing expert implementation.

The 24-row verifier benefits from processing two output channels per
warp in the dense attention output projection. At 32 rows this increased
round time from 31.90 to 35.12 ms, so the 32-row candidate keeps the
previous output projection. A separate confirmation alternated baseline
and optimized replays. Each entry averages two passes, each with 10
settling and 32 timed rounds. Both candidates matched 504 full logit
vectors in the serial versus grouped rollback checks.

| Private verifier | Before | After | Speedup |
|---|---:|---:|---:|
| MTP=2, 24 target rows | 26.35 ms | 25.35 ms | 3.9% |
| MTP=3, 32 target rows | 33.75 ms | 31.97 ms | 5.6% |

We then repeated the [eight-stream procedure](#eight-lanes-at-mtp-depths-two-and-three)
on the private server with the selected kernels. One launch per depth,
three bursts per workload, same settings, depth three first. Each cell
shows aggregate common decode / end-to-end tokens per second. Baselines
are the earlier two launches at each depth. The [aggregate data](3090-nvlink.json)
also records reads and pressure for each measured pair of bursts.

| Eight requests | Previous common MTP=2 | New MTP=2 | Previous common MTP=3 | New MTP=3 |
|---|---:|---:|---:|---:|
| Writing | 576–577 | 609 / 536 | 451–465 | 498 / 444 |
| Sampled code | 765–772 | 820 / 637 | 735–744 | 775 / 635 |
| Greedy code | 789–791 | 840 / 670 | 751–780 | 826 / 650 |

On sampled code the MTP=2 scheduler took 26.60 ms per round with
2.76 emitted tokens per lane. MTP=3 took 35.10 ms with 3.48. Hitting
1,000 tokens/s at those acceptance lengths requires about 22.1 and
27.8 ms per round respectively, including overhead. The faster depth
in common decode led by only two tokens/s end to end on sampled code.
File access and scheduling varied. The depth-three sampled code bursts
incurred 35.88 MiB of reads versus 1.99 MiB at depth two. These trials
do not justify changing the default policy for mixed traffic.

The regular eight-request target-only graph got no clear benefit from
four-channel reuse. Its median warm forced replay measured 720 tokens/s
versus 722 before. In separate four-step traces, vocabulary time fell
from 616 to 589 µs, while summed attention input projection time rose
from 1.33 to 1.47 ms. Keep the previous regular kernels. The
[device tests](../tests/device.cu) now check each of the eight positions
against a serial reference for both FP32 logits and BF16 projections.
The faster 24- and 32-row verifier variants remain private experiments.

## Grouped expert results

The native eight-way target graph now groups up to four rows per expert
on peer-connected GPUs. Both the gate/up and down kernels reuse packed
weights while preserving each token's accumulation order. See the
[grouping code](../src/tensor/grouped.cuh) and [dispatch](../src/gpu.cu).
Eight-way MTP, split hyper-connections and new Tensor Core decode
kernels were private tests. The existing Tensor Core prefill stays on.

The native implementation assigns whole experts to cards by
parity. The SGLang fork instead ran Marlin INT4 and Humming INT5 with
tensor parallelism. Its Marlin path sorts token slots and pads work
to tiles before the GEMMs. Marlin and Humming use BF16 Tensor Core
instructions with FP32 accumulation on these boards. The captured
graph also showed separate activation and reduction kernels. A fast GEMM alone cannot explain the entire serving
gap. The important scaling difference is how much extra time the
verifier needs for 24 rows versus 8.

### Serving results and profile

The [HTTP procedure below](#eight-concurrent-http-streams) used 512 MiB
of unfilled host row storage. Rates are common decode / wall tokens/s
summed across eight streams. The first two rows are consecutive launches
of the regular server. MTP trials used the private scheduler which
falls back to different graph widths as requests finish. The SGLang
rows are the same controls as below.

| Variant | Greedy IDs | Writing | Code |
|---|---:|---:|---:|
| Native control | 632 / 563 | 632 / 576 | 627 / 562 |
| Native grouped, target only | 645 / 573 | 641 / 584 | 650 / 581 |
| Private grouped, MTP=1 | 692 / 562 | 523 / 468 | 684 / 583 |
| Private grouped, MTP=2 | 688 / 540 | 464 / 424 | 683 / 556 |
| Private grouped, MTP=2 with split mixer | 694 / 538 | 421 / 387 | 661 / 537 |
| SGLang target only | 709 / 673 | 428 / 419 | 455 / 444 |
| SGLang MTP=2 | 999 / 746 | 647 / 603 | 953 / 866 |

Grouping raised common code throughput by 3.7% and writing by 1.3%
in the serving pair. Variation between launches can exceed these
changes. A separate target-only run of the private binary reached
667 code and 678 writing. The SGLang comparison shows why we keep
testing speculation. With these prompts the native target beats
SGLang's target-only code rate, yet trails its MTP=2 code rate.
At eight streams, a small common-decode gain from the private MTP
scheduler can disappear over the full request. This matters for short
completions and for workloads where some clients finish early. Despite
a shorter forced round, the split mixer showed no HTTP gain over the
unsplit version in this test.

On the same four-step node trace procedure as the original target
measurement, the grouped build averaged 10.34 ms per step. Expert
gate/up fell from 1.75 to 1.22 ms and down from 0.99 to 0.91 ms.
Collection added 0.07 ms, bringing the total to 2.20 ms, about 19%
below the original native expert pair. A separate baseline capture
measured 1.79 and 1.02 ms respectively. SGLang spent 2.08 ms on
the projections alone. Fusion boundaries and extra operations differ.

The [device checks](../tests/device.cu) cover empty ranks, 64 distinct
local jobs and every shared row count from zero through eight. The
[resident test](../tests/resident.cpp) compared 63 complete target
vectors for permuted slots at widths 6–8 against serial execution.
All matched byte for byte. Tests also covered cache reuse, cancellation
and a tier transition. These finite fixtures cannot guarantee equality
for every possible input.

### Separating the changes

We ran the same eight fixed histories with the same weights in one
process. The 24-row tests force acceptance to isolate compute. Each
pass includes 10 settling rounds followed by 32 measured rounds. A
separate full-vocabulary check occurs during settling. The original
64-thread hyper-connection kernel from the private MTP prototype is
the control here. Timings are means including both draft calls,
verification and state selection, excluding sampling and HTTP.

| Private eight-lane MTP=2 experiment | ms per round |
|---|---:|
| Control, warm | 32.60 |
| Compact expert jobs, one row each | 32.48 |
| Up to two rows per expert job | 30.38 |
| Up to four rows per expert job | 29.06 |
| Four-row gate/up only, original down kernel | 29.93 |
| Original experts, retiled hyper-connections only | 30.86 |
| Four-row jobs and retiled hyper-connections | 27.25 |
| Control repeated at the end | 33.81 |

The retiled mixer uses 256-thread down blocks and splits the 24-row
up projection into three independent groups of eight. The original
24-row up kernel used 168 registers per thread. The regular server
already had 256-thread down blocks at eight rows. Only the new expert
kernels were needed for that path.

A second run measured 27.25–27.51 ms with both changes. Dividing the
mixer rows equally between GPUs, exchanging the BF16 results over
NVLink and synchronizing before their next use brought it to 26.50 ms.
The split hurts at eight rows. Target-only replay measured 710–711
tokens/s for grouped experts, 698 with the additional split and
656–660 for the ungrouped control. These were fixed histories with
three full-vocabulary checks per lane, excluding sampling. Even with
perfect acceptance, 26.50 ms caps the 24-row replay near 906 tokens/s.

### Reducing idle expert blocks and projection work

A further private experiment let each CUDA block handle additional jobs
by stepping through the expert queue at the grid stride. The number
of job slots in the launch formerly equaled eight times the row count,
even though many returned immediately. A three-row specialization also
avoided a fourth accumulator on that tail. Each output still has a single
writer. The down kernel synchronizes before recycling its shared tile.

We tried five smaller grids. All used the same 24 verifier rows,
eight lanes, two drafts and forced acceptance. Each row below averages
two passes in reverse order, each with 32 timed rounds. The full-size
control also used the three-row specialization in this sweep.

| Scheduled job slots per projection | Round ms |
|---|---:|
| Eight times the row count | 26.71 |
| 8 | 26.53 |
| 16 | 26.28 |
| 32 | 26.22 |
| One per row | 26.13 |
| Two per row | 26.18 |

In a separate sweep, splitting the attention output projection into
eight-row tiles gave 26.53 and 26.47 ms. The corresponding full-width
control measured 29.87 ms first and 26.81 ms last. Splitting the input
projection as well took 27.04–27.80 ms. The change in the control is
larger than the small differences among these schedules. We tested the
one-slot-per-row grid with the tiled output and original input in the
private server. Its 26.50 ms mean implies **906 tokens/s** even with
all 24 tokens emitted each round at this compute cost. It matched
272 full score vectors including mixed acceptance and rollback.
These timings do not justify enabling eight-way speculation by default.

### Eight-stream retest after sparse attention changes

The earlier table and this retest use 512 MiB of initially empty host
row cache, zero GPU row cache, fresh prefix salts and 256 output tokens
per stream. Each cell is aggregate common decode / wall tokens per
second across the two measured repetitions. The private build includes
the verifier experiments and uses its own earlier scheduler and kernels.
The two regular builds differ in sparse attention. The final two rows
ran consecutively after the earlier two workloads had accessed the files.

| Build in launch order | Greedy IDs | Writing | Code |
|---|---:|---:|---:|
| New sparse attention, first run | 636 / 566 | 555 / 512 | 547 / 499 |
| Private queued experts, tiled output, MTP=2 | 683 / 535 | 362 / 339 | 606 / 496 |
| Previous regular binary, rerun | 645 / 572 | 675 / 611 | 655 / 586 |
| New sparse attention, rerun | 636 / 565 | 673 / 609 | 654 / 585 |

The last pair differs by less than 0.4% on writing and code. The first
and last rows are the same binary. The kernel changes alone cannot
explain the spread. The system reported significant I/O stalls during
the MTP run. OS file cache contents were uncontrolled and no cache
was dropped. Avoid using these mixed-cache runs to predict speed for
a particular conversation.

#### Repeating identical sampling seeds

We relaunched each server, sent the three varied 16K inputs from the
[first-pass retest](BENCHMARKS.md#shorter-requests-after-the-sparse-changes)
and replayed writing and code three times with seeds 52–59. Each request
still had a unique cache salt and zero prefix hits. Repeated engram
access was allowed. The table pools the last two passes. Linux charged
each process at most 1.73 MiB of reads per measured eight-stream burst.

| Fixed seeds, common decode / wall tokens per second | Writing | Code |
|---|---:|---:|
| Previous regular build | 676 / 613 | 657 / 588 |
| New regular build | 674 / 610 | 653 / 583 |
| Private queued experts, tiled output, MTP=2 | 575 / 508 | 757 / 600 |

On this code fixture the speculative server gained 15.9% in common
decode but only 2.9% in wall throughput versus the new regular build.
Writing lost 14.7% and 16.8% respectively. Fixed seeds do not guarantee
identical samples between speculative and ordinary execution. This
comparison changes the sampling schedule as well as the kernels.
It does not isolate the impact of queue sizing. There is no fixed-seed
SGLang control for this extra trial.

### Why single-stream code ranges from 266 to 324 tokens/s

The earlier 324-token/s result used the short Python fixture from
[the streaming benchmark](../scripts/baseline.py). The 261-token/s
result used that instruction at the end of a 16,384-token input. We
replayed both on the same new binary, with the same BF16 KV, MTP,
512 MiB of host row cache, zero GPU row cache, eight available slots,
vision and a fresh prefix salt per request. We forced 384 tokens with
seed 42, temperature 1, top-p 0.95, top-k 20 and speculative rejection.
The longer inputs prepend the seed-1 varied IDs from
[the prefill test](../tests/prefill.py). This changes both the history
and the output. It is a synthetic context sweep.

| Fixture | Input tokens | Warm decode tokens/s | Rounds | Emitted per round | ms per round |
|---|---:|---:|---:|---:|---:|
| Python | 28 | 324.28 | 96 | 3.97 | 12.23 |
| Python | 2,048 | 291.55 | 103 | 3.70 | 12.70 |
| Python | 4,096 | 271.82 | 114 | 3.33 | 12.21 |
| Python | 8,192 | 306.95 | 95 | 4.02 | 13.10 |
| Python | 16,384 | 265.95 | 115 | 3.30 | 12.37 |
| Writing | 27 | 245.47 | 170 | 2.24 | 9.13 |
| Writing | 16,384 | 203.57 | 188 | 2.03 | 9.97 |

Rates are the median of the last three of four requests. Round counters
come from a separate instrumented replay of the same scheduler and
kernels with matching output digests. They include the target token
in each speculative round and exclude the initial token and ordinary
tail steps. The short Python case accepted 285 of 348 proposed tokens.
At 16K it accepted 265 of 356. Round cost increased about 1%, while
the number of rounds increased 20%. Most of the speed difference on
these two inputs comes from fewer tokens emitted per round. At 8K
the model accepted enough proposals to get back above 300 tokens/s.
The previous and current builds also agreed on the 16K test output
in the [paired run](BENCHMARKS.md#shorter-requests-after-the-sparse-changes).

### Eight lanes at MTP depths two and three

This private test expands the verifier to 32 rows, one current token
and three proposals for each of eight requests. It moves saved hidden
states to eight dedicated workspace rows, extends queued routing to
256 possible destinations and gives the verifier its own graph index.
We still use the original BF16 draft head, packed target experts and
the scalar verifier reduction order. The 32-row test matched serial
execution on 232 full score vectors, including mixed acceptance and
rollback. Depths one and two contributed another 272 passing vectors.
This code remains outside the regular binary and source archive.

With all proposals forced to succeed, the two-draft replay measured
27.09 and 26.43 ms per round. The same kernel settings with three
drafts took 35.30 and 34.16 ms. The best of four tested schedules
averaged 33.98 ms across two passes of 32 measured rounds, after ten
settling rounds each. At 32 emitted tokens per round that is about
942 tokens/s before HTTP and sampling. These synthetic histories
isolate compute. Different expert routing can change this rate.

The HTTP comparison ran the same private binary at both depths in
opposite orders, first 3 then 2 and later 2 then 3. The settings match
the [fixed-seed retest](#repeating-identical-sampling-seeds), with an
additional temperature-zero pass on the eight code prompts. We measured
two repetitions per launch after a warmup, 256 outputs per request.
The numbers are common decode / end-to-end tokens per second for the
whole group. Both columns use the same projection tiling and queue.
Per-launch measurements are in [the JSON report](3090-nvlink.json)
under `speculation_depth`. The first pair is `http3` and `http2`.
The second is `again2` and `again3`.

| Workload | MTP=2 first | MTP=3 first | MTP=2 second | MTP=3 second |
|---|---:|---:|---:|---:|
| Sampled writing | 576.5 / 512.1 | 450.5 / 406.5 | 575.7 / 512.4 | 465.1 / 413.7 |
| Sampled code | 771.9 / 613.0 | 743.8 / 594.1 | 765.1 / 612.0 | 734.6 / 597.5 |
| Greedy code | 790.9 / 640.0 | 779.7 / 612.0 | 788.9 / 630.1 | 751.1 / 596.0 |

In the second pair sampled code rose from 2.76 to 3.48
emitted tokens per lane per speculative round. Time in the scheduler
per eight-way round rose from 28.59 to 37.41 ms. To sustain 1,000 tokens/s
at the observed MTP=3 acceptance, the round would need to complete in
about 27.8 ms including all overhead. Even perfect acceptance requires
32 ms or less. Reducing the verification cost matters more here than
adding another draft. The regular scheduler keeps the target-only
path at three or more concurrent requests.

File access was uneven. The first MTP=3 sampled writing pair incurred
102 MiB of process reads versus 33.66 MiB on its second launch.
Fixed seeds and salts do not control filesystem cache contents or
the exact time when each lane joins the batch. The SGLang results
elsewhere in this document use a different seed schedule.

### What still costs time compared with SGLang

A fresh 12-round trace of the split prototype used the same forced IDs
and profiling boundaries as the [original verifier](#why-the-native-mtp-prototype-stalls).
The following are summed native kernel durations per GPU during the
verification pass only. The drafts, copies, host processing and inter-kernel
gaps are excluded.

| Family in ms | Original | Grouped and split |
|---|---:|---:|
| Expert projections and job construction | 8.41 | 5.92 |
| Mixer down, up and peer publication | 6.92 | 3.00 |
| Attention input projection | 3.14 | 3.08 |
| Dense projections | 2.04 | 1.99 |
| Vocabulary projection | 1.52 | 1.70 |
| Delta update | 1.37 | 1.35 |
| All verification kernels | 26.95 | 20.48 |

The entire traced round fell from 32.59 to 25.75 ms, versus 18.18 ms
for SGLang. The native GPUs still show little overlap, about 0.014 ms
per round versus 1.11 ms. The exchange kernel accounted for 0.27 ms
of the new mixer time. This excludes any waits for the other GPU.
The SGLang expert projections took 3.48 ms, and its alignment,
activation and expert sum add roughly 0.30 ms. Even matching that
cost would close only part of the round-time gap. The attention input
projection and the vocabulary head are other large consumers.

A useful decision rule is to divide speculative round time by one
target-only step at the same batch width. With 26.5 and 11.25 ms in
the unprofiled replays, the verifier needs about **2.36 emitted tokens
per lane per round** just to break even before sampling and serving
overhead. Count the target token too. At 2.76 emitted tokens per lane,
1,000 tokens/s needs 22.08 ms. A future controller should measure
elapsed time and emitted tokens over multiple rounds, account for
the cost of switching graphs and handle shrinking batches. An
acceptance percentage by itself cannot express these costs.

### Numerical checks

The grouped MTP prototype matched all 272 full-vocabulary score
vectors in the mixed-acceptance and rollback fixture. A second probe
fed eight disjoint slices of CUDA source through 42 rounds, measuring
all 248,320 scores per position on rounds 1, 4, 7 and 10. The table
reports mean full-softmax KL divergence from the original prototype
in nats and the number of changed greedy top tokens on 96 positions.
Only the grouped rows without the NVLink split were used as the base
for the three alternative Tensor Core kernels.

| Forced CUDA source | ms per round | Mean KL | Changed top tokens |
|---|---:|---:|---:|
| Original prototype | 33.30 | 0 | 0 |
| Grouped experts and retiled mixer | 27.43 | 0 | 0 |
| Plus split mixer over NVLink | 26.41 | 0 | 0 |
| Grouped with Tensor Core mixer | 27.95 | 0.00872 | 3 |
| Grouped with Tensor Core attention output | 26.81 | 0.00729 | 3 |
| Grouped with Tensor Core attention input | 25.12 | 0.00667 | 4 |
| Grouped with all three Tensor Core changes | 25.46 | 0.00572 | 1 |
| Original repeated | 33.07 | 0 | 0 |

All three alternative projections used BF16 operands and FP32
accumulators. The input kernel unpacked the model's lossless BF16
planes directly into MMA fragments. The other two used cuBLAS with
reduced-precision reduction disabled. Changes in addition order can
propagate through routing and recurrence. Greedy disagreements on
forced input establish a numerical difference. They do not measure
quality or the probability of a user-visible error.

### Tensor Core expert tiles

A separate private trial used an eight-row BF16 Tensor Core tile for
both expert projections. It unpacked INT4 and INT5 directly with the
original scales and zero points, accumulated in FP32 and varied gate
and down block widths between 64 and 128 channels. This tests the
scheduling idea on our own layout. It does not reproduce Marlin or
Humming's entire pipeline.

On the same forced source fixture, the three shapes took 29.60–29.82 ms
per speculative round versus 28.47 for the four-row grouped control in
that process. Each changed 2 of 96 greedy choices with mean KL 0.00707.
Splitting the mixer on top took 29.36 ms, versus 27.84 with the split
and ordinary grouped experts. Adding the Tensor Core attention input
kernel reached 27.31 ms with two changed choices and mean KL 0.00840.
Many selected experts have only one or two rows. Future tests should
separate sparse jobs from full tiles and measure the extra dispatch cost.
We retained the original decode arithmetic.

## Eight concurrent HTTP streams

This first set of measurements predates the grouped expert change.

**The main obstacle to 1,000 tokens/s is the cost of verifying 24 rows
together.** SGLang can amortize that work across three positions per
request. In the native MTP prototype even perfect draft acceptance would
leave the measured GPU and host calls above the time budget.

Each cell gives aggregate tokens/s during common decode / whole request
wall time. Higher is better. These are short-context runs with 512 MiB
of host row payload, no startup fill and no dedicated GPU engram cache.
They isolate a small-cache workload. See the [larger-cache results](BENCHMARKS.md#eight-streams-compared-with-sglang)
for other conditions.

| Server | Repeated greedy IDs | Writing | Code |
|---|---:|---:|---:|
| Native target, first launch | 646 / 574 | 535 / 495 | 581 / 528 |
| Native target, second launch | 617 / 550 | 621 / 566 | 618 / 557 |
| Native overlap and gate trial, first launch | 628 / 560 | 464 / 434 | 549 / 499 |
| Native overlap and gate trial, second launch | 615 / 548 | 455 / 426 | 539 / 493 |
| SGLang target | 709 / 673 | 428 / 419 | 455 / 444 |
| SGLang MTP=2 | 999 / 746 | 647 / 603 | 953 / 866 |

Eight clients started together against loopback `/generate` and each
streamed 256 new tokens with EOS ignored. The order was IDs, writing,
code, then reversed, then forward. Each cell pools the final two bursts
by total tokens divided by total time. Common decode counts token
deltas from the last client's first event through the first client's
finish. Wall time starts at the first send and ends at the last token.
See the [interval calculation](../tests/concurrency.py). Each request
used a fresh cache salt and reported no prefix reuse. Repeated greedy
generations can still reuse engram rows and file pages.

The greedy prompts use positions 0–80 of the [replay](../tests/decode_profile.cpp).
Writing and code use the first eight [fixture prompts](../scripts/baseline.py)
of each kind with temperature 1, top-k 20 and top-p 0.95. Seeds start
at 42 plus the zero-based client index and increase by ten per burst.
The two engines can generate different continuations. The SGLang MTP
run used the full 1,048,576-token window with a 262,144-token short
BF16 policy and FP8 E5M2 long KV. The SGLang target control used BF16
throughout a smaller window. This compares the serving configurations,
not an isolated estimate of MTP speedup. File cache, clocks, acceptance
and routing were uncontrolled. There were two native launches per
variant in opposite orders and one SGLang launch per configuration.

## Why the native MTP prototype stalls

The private [batched verifier](RESEARCH.md#target-batching-and-eight-lane-speculative-verification--2026-12-27)
used the earlier 64-thread projection build. It is absent from the
serving binary. In an **unprofiled** warm replay of 50 rounds after
10 settling rounds, the two eight-row draft calls took 1.29 and
1.27 ms. Verifying 24 rows and saving each last state took **30.14 ms**.
The driver forced all three positions to advance every round using
known successor IDs. It skipped rejection sampling, HTTP and real
rollback costs. At 32.70 ms per round this fixture would deliver
734 tokens/s even with all drafts accepted. The budget at 1,000 tokens/s
is 24 ms for perfect acceptance or 22.08 ms at the previously observed
2.76 tokens per lane on code. The latter would require saving at least
10.62 ms before serving overhead. Even making both draft calls free
would leave verification over budget.

In a separate 12-round graph trace, the native verification kernels
alone summed to 26.95 ms per GPU. The shortlist kernels delimit the
three passes. Times below exclude both drafts, copies and graph gaps.

| Native verification work | ms per round | Share of kernel time |
|---|---:|---:|
| Routed expert gate/up and down | 8.41 | 31% |
| Hyper-connection up and down | 6.92 | 26% |
| Attention input projection | 3.14 | 12% |
| Generic dense | 2.04 | 8% |
| Vocabulary projection | 1.52 | 6% |
| Delta update | 1.37 | 5% |

Both traces cover 12 rounds at eight requests. The native full round
spanned 32.59 ms on average. SGLang's Torch trace spanned 18.18 ms,
including draft and target activity, with 1.11 ms of overlap. The
SGLang trace contained 624 Marlin and 336 Humming launches per GPU,
totalling **3.48 ms per round** in those expert projections. Its
routing, activation and MoE sum are separate. Native expert time
grew to about three times the eight-row target measurement. SGLang's
grew to about 1.7 times. This is a comparison across different builds,
profilers and generated histories. It identifies where to experiment,
without establishing a transferable 4.93 ms saving.

## How many rows share expert weights?

A separate instrumented verifier counted assignments after routing
on rank zero. Each layer selects eight experts per row, giving 192
assignments for three positions in each of eight lanes. The table
averages 40 layers and 60 rounds, replayed twice. For the file inputs,
each lane consumes the initial contiguous tokens of a different
512-token slice starting at token 0, 512, …, 3,584. The same eight
first positions alone have 64 assignments. These are forced histories,
so this measures reuse potential independently of draft quality.

| Input | Distinct experts, first position per lane | Distinct experts, all rows | Groups of up to four rows | Groups of up to eight rows |
|---|---:|---:|---:|---:|
| Synthetic token IDs | 30.1 | 50.8 | 75.4 | 59.2 |
| [CUDA source](../src/gpu.cu) | 38.2 | 65.1 | 83.8 | 70.1 |
| [Research notes](RESEARCH.md) | 42.6 | 74.4 | 88.5 | 77.5 |

Group counts sum the ceiling of each expert's row count divided by
the group size. On source code, about 30 experts per layer had only
one row. A kernel could leave those on the single-row path and share
loads for the rest. Groups of up to four would reduce 192 independent
weight traversals to about 84. This is a count of logical traversals.
Actual DRAM traffic depends on L2 reuse, and grouping costs time.

**Follow-up.** The [grouped trials](#grouped-expert-results) tested
these weight-sharing and mixer changes. SGLang's persistent mixer is limited to 16 rows in this
fork, so its eight-row timing cannot be extrapolated to 24. A Tensor
Core version of the verifier would need separate numerical tests
because changes to addition order can change routing and acceptance.

## Target-only traces before grouping

The native graph spends the most time on the routed expert pair.
SGLang does more work concurrently. Adding up kernel durations alone
would make the slower baseline look faster.

| Time per step in ms, averaged over the cards | Native baseline | Native experiment | SGLang |
|---|---:|---:|---:|
| First activity to last, divided by step count | 10.93 | 10.70 | 10.18 |
| Sum of GPU activity durations | 9.72 | 10.79 | 10.25 |
| Union of busy intervals | 9.70 | 9.72 | 9.24 |
| Overlap, sum minus union | 0.02 | 1.07 | 1.02 |
| Gaps within the measured span | 1.23 | 0.98 | 0.94 |

Times include trace overhead. The measurements use each GPU's own
timeline and include copies. A gap can reflect a cross-device dependency,
CPU work or instrumentation. Peer loads and stores issued inside kernels
are included in kernel durations. Copy-engine time alone cannot establish
whether NVLink is saturated.

| Selected kernel families, summed ms per step | Native baseline | SGLang |
|---|---:|---:|
| Routed expert projections | 2.736 | 2.079 |
| Hyper-connection projections | 1.857 | 1.448 |
| Recurrent delta update | 0.590 | 0.582 |
| Vocabulary projection | 0.629 | 0.589 |
| Short-context attention scores and values | 0.230 | 0.176 |

The families have different fusion boundaries. The short attention row
excludes SGLang's separate split-K reductions. Native gate/up includes
the activation. SGLang also has separate activation, token alignment and
reduction kernels. Native computes the injection gates in the down
projection. The SGLang persistent mixer includes a grid barrier and
partial dot-product reductions. The vocabulary row excludes shortlist
selection and SGLang's all-gather. These rows cannot be added up to
predict a speedup. Native attention input projections took another
1.300 ms and generic dense projections took 0.891 ms.

Native used Nsight Systems CUDA graph node tracing at positions 80–83
after one warm pass. SGLang used the Torch profiler over 12 decode
steps after an eight-request batch of 81-token prompts. The synthetic
input histories start with the same token formula. Native consumes
fixed successor IDs, while SGLang generates successors greedily.
Routing, clocks, graph instrumentation and context lengths can differ.
The SGLang target-only control used a 262,144-token BF16 window.
The native server retained the full long allocation. SGLang's trace
showed 52 Marlin and 28 Humming projections per step per GPU, accounting
for 26 INT4 layers and 14 INT5 layers respectively. The short attention
kernel was PyTorch FlashAttention split-KV. A configured backend name
alone would have been misleading.

## Experiments

SGLang's trace showed separate streams for the shared and routed
experts. The baseline native graph ran them in series. The experiment
forked a nonblocking device stream after the common input was ready,
ran a separate router and top-k on the main stream, and joined both
paths before combining the experts. The shared and routed outputs have
distinct addresses. No floating-point atomics or new reductions were
needed. Some kernels took longer when they ran concurrently. Just
0.23 ms of the extra 1.05 ms overlap appeared as a shorter step.

A second experiment varied 64–512 threads per block, loop unrolling
and L1 caching in the expert gate kernel. A microbenchmark rotated
four groups of eight synthetic inputs and expert choices. The
128-thread, four-iteration unroll with L2-only loads for the INT4
low plane and ordinary INT5 loads took 49.5, 60.7 and 47.7 µs for
INT4/group 64, INT5/group 128 and INT4/group 128. The original took
54.1, 67.5 and 51.5 µs. These were medians of three warm sweeps.
The microbenchmark omits downstream work and contention from the other
stream. It does not establish an end-to-end improvement.

We also varied the two changes independently inside one process,
resetting state and replaying the same eight 155-token histories. Three
full-vocabulary checks per lane per pass (positions 0, 45 and 153)
matched the control byte for byte. We excluded those calls and the
first 32 positions from timing. In the final alternating runs, control
means were 12.48, 12.49 and 12.52 ms and the combined trial took
12.11 and 12.22 ms. Earlier passes showed a similar gain from overlap
alone. Gate tuning alone saved less than 1% in the first pair of
passes. Neither HTTP comparison established a gain for the combined
version. Both changes remain outside the serving build.

## Implementation comparisons

| Source inspected | Relevant scheduling choice | Implication for this model |
|---|---|---|
| [Strata MoE](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/q4lite/q4_moe.cu#L383) | A persistent work queue orders gate/up tiles ahead of down tiles. Per-expert readiness counters allow early consumption. | Try removing idle blocks on the rank that does not own an expert. A persistent queue needs a forward-progress test and the existing per-slot sum order. |
| [Strata dual-3090](https://github.com/q8atnight/strata-dual-3090/blob/17553ca1c582a196e21a489c3643f4027eea3d15/dual3090/README.md#L12) | The second GPU supplies extra expert storage and participates in prefill. The documented server serializes conversations. | These are different uses of NVLink. Here both devices already compute resident experts at each layer. |
| [Basalt peer tiles](https://github.com/jesdga95/basalt/blob/4e57c772e424f94009e649a212983e82265665af/src/models/qwen4exp/kernels/dec_moe_tile.cuh#L10) | The peer path groups up to eight entries for one expert in a two-stage tile. | The measured reuse supports testing four-row groups first. Its NVFP4 tile cannot be used unchanged for INT4/5 on SM86. |
| [NInfer hyper-connections](https://github.com/ashalliants/ninfer-3090/blob/c084b6b89aea3ec91a2c66cace8c7f05b466ee35/src/ops/hyper_connection/hyper_connection_mix_fused.cu#L7) | It sizes the fused mixer for the 3090's 82 SMs. Its implementation explicitly changes a sum order. | Compare block shapes with identical per-token FMA chains before changing arithmetic. |
| [QEngine gate/up](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/moe.cuh#L49) and [mixer](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/src/models/qfn/kernels/hc.cuh#L415) | Expert job lists, multiple warps per job and grouped projection partials reuse weights. | Compare load scheduling separately from changes to dot-product reduction order. See [QEngine notes](QENGINE.md) for the checkpoint and drafter differences. |
| [Marlin](https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/marlin_template.h) and [Humming](https://github.com/vllm-project/humming) | Staged loads and Tensor Core tiles amortize unpacking across rows. Both families actually appear in the local SGLang graph. | The target-only trace puts their joint kernel cost at 2.08 ms. At 24 rows the time gap widens substantially. |
| [FlashInfer decode](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/decode.cuh) | Pipeline KV reads and attention reductions. | Revisit on longer contexts. Even eliminating all the measured native short score and value work could recover only about 0.23 ms. |
| [vLLM dual-3090 recipe](https://github.com/lulakien/qwen4-35b-a3b-2x3090) | The default recipe changes expert groups, dense weights and engram storage. | Its reported rate includes different precision and memory traffic. |

## Reproduce the native target trace

Use an authorized idle window with both GPUs free. The target probe uses
512 MiB of host row payload, no GPU row cache, eight slots and compact
shortlists. Each pass resets the recurrent states and uses 160 positions.
On the restored build, the first pass counted 20,479 misses. All three
repeat passes had zero misses and averaged 12.02–12.08 ms per call,
or 662–666 target tokens/s. A separate fresh trace averaged 11.02 ms
per step in the four-position capture, close to the baseline above.
The timing summary drops the first 32 positions. Miss counts cover the
entire pass. Timings include the synchronous lookup and graph call and
exclude host sampling, network streaming and speculative decoding.

~~~sh
cmake --build --preset sm86 --target decode_profile
scripts/guarded.sh build/sm86/decode_profile local.toml
scripts/guarded.sh nsys profile -t cuda --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --output=build/decode build/sm86/decode_profile local.toml --profile
nsys export --type=sqlite --output=build/decode.sqlite build/decode.nsys-rep
python3 scripts/decode_stats.py build/decode.sqlite
~~~

For a per-step kernel contribution divide the summed durations over
both GPUs by eight (four steps times two devices). To calculate overlap,
merge the timestamp intervals on each device separately. Keep unprofiled
throughput runs separate from profiler spans. Never publish raw profiler
traces from real client traffic.
