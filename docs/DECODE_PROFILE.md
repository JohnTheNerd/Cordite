# Decode profiling

A speculative round pays for draft calls and target verification.
Only the accepted prefix and the next target token advance the request.
Measure both **time per round** and **tokens emitted per round**.
At higher concurrency, compare aggregate decode with end-to-end
throughput, including time spent waiting for the other streams.

| Symptom | What to measure | Finding on two RTX 3090s with NVLink |
|---|---|---|
| Slow single-stream decode | [Verification by width](#where-verification-time-goes) and [acceptance](#draft-acceptance) | Python at 16K needed 20% more rounds than the short prompt even though each round cost only about 1% more. |
| Long-context slowdown | [Mixer, scan and selector](#parallel-mixers-and-sparse-indexing) | Scanning and selecting from the full compressed history adds 3.60 ms of work per GPU between 1K and 261K in a five-position verification. |
| Low aggregate throughput | [Grouped experts](#grouped-expert-results) | Four-row jobs cut traced expert time by about 19%. The HTTP gain depends on routing and other costs. |
| Good forced throughput but slow replies | [Eight-stream sampling](#serving-results-and-profile) | Rejected proposals waste verification work. Serving uses target-only graphs at three or more ready streams. |

The profiles isolate full-vocabulary drafts. For adaptive drafts, GPU
presence penalties and grouping at widths four through seven, see the
[draft tests](RESEARCH.md#request-local-draft-vocabulary) and
[multi-client results](BENCHMARKS.md#copying-and-two-client-batching).
For end-to-end timings use the [warm BF16 benchmark](BENCHMARKS.md#live-bf16-throughput).

## Single-stream verification

The [single-stream comparison](BENCHMARKS.md#single-stream-decode-and-prepared-weights)
uses four fixed proposals and a five-position verification per round.
The event pass uses the control settings. It covers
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

The verification trace uses grouped experts,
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

### Parallel mixers and sparse indexing

The three serving switches are `stripe_mix`, `scan_index` and
`batch_select`. The mixer assigns a warp to
each position in one block, giving all warps the same weight row.
The index scan keeps a query in registers, interleaves four independent
head reductions and schedules adjacent blocks on the same key range.
Each GPU still scores its own index. The selector loads eight stripes
of scores before histogram updates and winner collection. It keeps
the exact cutoff, tie order and fallback for tied buckets.

The comparison includes **the complete set of draft calls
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
`context_decode_2026_12_29`. The combined sweep uses the numeric bit
combinations documented in the release checks. Each fixed-round array
is ordered by draft depth, with draft and target milliseconds in each pair.

### Sharing reads across positions

The offline comparison kept the original floating-point reduction order.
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

### Draft acceptance

The [streaming fixtures](../scripts/baseline.py) use the same Python
instruction with different amounts of preceding text. This comparison
uses BF16 KV, MTP, 512 MiB of host rows, no GPU cache, eight slots,
vision and a fresh prefix salt per request. Each run forces 384 tokens
with seed 42, temperature 1, top-p 0.95, top-k 20 and rejection sampling.
Longer inputs prepend varied IDs from the [prefill test](../tests/prefill.py)
with seed 1. Both history and output can change.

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

## Grouped expert results

On peer-connected GPUs the target-only graph for eight streams groups
up to four rows per expert. Gate/up and down kernels share packed
weight reads and return each result to its original token and route.
The accumulation order stays fixed. See [grouping](../src/tensor/grouped.cuh)
and [dispatch](../src/gpu.cu). These measurements use QAT-HAWQ weights
with original BF16 engrams and short BF16 KV.

In a four-step node trace, the grouped build averaged 10.34 ms per step. Expert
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

With fixed histories and three full-vocabulary checks per lane,
target-only replay delivered **656–660 tok/s** ungrouped and
**710–711 tok/s** grouped. Splitting the mixer across NVLink as well
reduced that to **698 tok/s**. These rates exclude sampling.

The next table isolates reuse at a different width. The experimental
eight-lane MTP verifier scores 24 rows at depth two and forces acceptance.
It is unavailable in serving. The control uses a 64-thread mixer.
Times include draft calls, verification and state selection over 32
measured rounds after ten settling rounds, excluding sampling and HTTP.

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

The retiled mixer uses 256-thread down blocks and three groups of
eight for the up projection. The serving graph already uses 256-thread
down blocks at eight rows. The grouping effect in that graph is best
estimated from the target-only replay above.

### Serving results and profile

The small-cache comparison uses 512 MiB of initially empty host row
storage and no GPU row cache. Entries are **common decode / end-to-end
tokens per second** summed over eight streams. The native control and
grouped target-only rows are consecutive server launches. The private
MTP scheduler falls back to different widths as streams finish.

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
changes. At depth two, speculation raised common code throughput from
650 to 683 tok/s but lowered end-to-end throughput from 581 to 556.
Writing dropped from 584 to 424 end to end. A faster forced round with
a split mixer also failed to improve sampled performance. For larger
host caches see the [24 GiB comparison](BENCHMARKS.md#eight-streams-compared-with-sglang).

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
throughout a smaller window. File cache, clocks, acceptance and routing varied
between launches.

### Sparse attention under load

The same binary measured 555 and 673 common writing tok/s in two
launches with uncontrolled filesystem cache state. To reduce disk
effects the fixed-seed comparison warms the cache with three varied
16K inputs and pools the final two of three bursts using seeds 52–59.
Each request uses a fresh salt. Linux charged at most 1.73 MiB of
reads per measured burst.

| Fixed seeds, common decode / wall tokens per second | Writing | Code |
|---|---:|---:|
| Control attention | 676 / 613 | 657 / 588 |
| Optimized sparse attention | 674 / 610 | 653 / 583 |
| Private queued experts, tiled output, MTP=2 | 575 / 508 | 757 / 600 |

On this code fixture the speculative server gained 15.9% in common
decode but only 2.9% in wall throughput versus optimized sparse attention.
Writing lost 14.7% and 16.8% respectively. Fixed seeds do not guarantee
identical samples between speculative and ordinary execution. This
comparison changes the sampling schedule as well as the kernels.
It does not isolate the impact of queue sizing. There is no fixed-seed
SGLang control for this extra trial.

## Limits of eight-way speculation

At eight requests with two proposals per lane, a verifier scores 24
positions even when a proposal fails early. The 64-thread experimental
verifier took 30.14 ms to score and save state in a warm 50-round
replay. The two draft calls took 1.29 and 1.27 ms. Even perfect
acceptance yields only 734 tok/s at 32.70 ms per round, excluding
HTTP, sampling and rollback.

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

### Numerical cost of alternate projections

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

## Reproduce the native target trace

Use an authorized idle window with both GPUs free. The target probe uses
512 MiB of host row payload, no GPU row cache, eight slots and compact
shortlists. Each pass resets the recurrent states and uses 160 positions.
In the control, the first pass counted 20,479 misses. All three
repeat passes had zero misses and averaged 12.02–12.08 ms per call,
or 662–666 target tokens/s. A separate fresh trace averaged 11.02 ms
per step in the four-position capture, using the control settings.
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
