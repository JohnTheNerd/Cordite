# Cordite benchmarks

The main test rig had two 24 GiB RTX 3090s with NVLink and 32 GiB of
host RAM. CPU-only checks, single-GPU microbenchmarks and external
baselines are labeled separately. Results span December 27–31, 2026. Cache size, engram precision, workload
and timing boundaries matter when comparing them.

The headline results use **adaptive draft vocabulary, GPU presence
penalties and grouped expert reads at widths four through seven**.
Both history copying and two-client batching stayed off. For the
earlier December 31 runs, set `draft_vocab = "full"`,
`presence_top = false` and `group_decode = false` in `[server]`.
The [draft trials](RESEARCH.md#request-local-draft-vocabulary) vary
coverage independently of the presence optimization.

To reproduce the Cordite QAT-HAWQ runs with BF16 engrams, use the
[combined checkpoint on Hugging Face](https://huggingface.co/johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams).
It pairs the fused Cyankiwi revision `dce1f6df` with the original Qwen
BF16 table. Runs labeled FP8 require the separate checkpoint with its
bundled FP8 table. See [checkpoint setup](../README.md#checkpoints).

| Question | Evidence |
|---|---|
| How fast is the warm BF16 service? | [Live prefill, decode and answer timing](#live-bf16-throughput) · [Kernel timings](DECODE_PROFILE.md#parallel-mixers-and-sparse-indexing) |
| How did the defaults affect speed? | [Before and after](#what-changed-with-the-new-defaults) · [Actual draft coverage](#which-draft-heads-ran) · [Sustained writing and code](#sustained-single-stream-decode) |
| Which optimizations ran and why? | [Execution paths and switches](PERFORMANCE.md) · [Trade-offs](PERFORMANCE.md#trade-offs-and-discarded-experiments) |
| Did the optimization change answers? | [Live regression checks](#live-accuracy-checks) · [Fixed score vectors](DECODE_PROFILE.md#parallel-mixers-and-sparse-indexing) |
| What happens with multiple callers? | [Live throughput by client count](#eight-clients-on-the-live-bf16-service) · [Earlier comparison](#eight-streams-compared-with-sglang) · [Queue stalls](#interactive-stalls) · [Shared KV](#shared-context-under-load) |
| How does host RAM affect latency? | [Whole-workload RAM limits and fresh text](#host-ram-and-engram-speed) · [BF16 read paths](#bf16-prefill-read-experiments) |
| Does a second NVMe help? | [BF16 table on a second drive](#bf16-table-on-a-second-drive) |
| Does preloading the next graph help? | [Rolling prompt staging](#rolling-prompt-staging) |
| How much fits? | [Full-window retrieval](#full-window-retrieval) · [Weight sizes and timing](#three-engines-on-two-rtx-3090s) |
| How does it compare with other engines? | [Quality and agent results](#quality-and-agent-results) · [Matched tasks](#extended-matched-bfcl-results) |
| What changes with FP8? | [Quality](#what-changes-with-the-engram-table) · [Row reconstruction](#bundled-fp8-engram-reconstruction) · [Host cache](#full-fp8-cache-check) · [GPU lookup](#gpu-lookup-with-the-full-fp8-table) |
| How do I verify a result? | [Aggregate JSON](3090-nvlink.json) · [Reproduction guide](RELEASE_CHECKS.md) · [Experiment log](RESEARCH.md) |

**Timing conventions.** HTTP prefill divides uncached input tokens by
time from admission to first token. Decode measures tokens after the
first through the end of generation. End-to-end and simultaneous
multi-client measurements use the timing windows stated in each
section. GPU activity on the two devices overlaps.

## Live BF16 throughput

On December 31, 2026 we ran the [live speed client](RELEASE_CHECKS.md#live-speed-checks)
against one already-warm, source-built Cordite service. The [README](../README.md#how-fast)
reports the peaks, length medians, pooled rates and longer answers.
The [full numeric record](3090-nvlink.json) is under `adaptive_bf16_2026_12_31`.
The top-level `date` in that archive refers to the original December 27
data. Later runs use dated keys.

- **Hardware and settings.** Two 24 GiB RTX 3090s with NVLink, 32 GiB
  host RAM and a 29 GiB worker limit with no swap. The [warm BF16
  profile](DEPLOYMENT.md#warm-bf16-profile) used fused QAT-HAWQ experts,
  the original BF16 engrams from an aligned copy, CPU unpack, prompt
  staging and 8,192-row Tensor Core prefill. Vision and eight slots
  were available. Requests were text-only and serial. Every length fit
  BF16 KV, including the 261,120-token input and its output allowance.
- **Workload.** Three passes in increasing length order, with writing,
  Python and a client-defined bin lookup at each length. We used seed 42,
  xhigh, the normal thinking preset, MTP and a 192-token cap. No prompt
  hits, external lookups or tool execution. Each tool output was checked
  for one call to `lookup_bin` with the integer 42. All repetitions of
  each case matched on normalized message digest, output length and MTP
  counters. Fixed-seed repeats measure timing variation on one trajectory.
- **Timing.** Prefill uses the server admission-to-first-token interval.
  TTFT starts at creation of the model job. HTTP time below is median
  client wall time, including request serialization, tokenization,
  generation and buffered response parsing. Decode counts generated
  tokens after the first over the remaining model time. MTP acceptance
  divides accepted proposals by proposed tokens. Throughput includes
  reasoning and tool markup. It excludes download and startup.
- **Traffic check.** The client checked the queue and admission deltas.
  Aggregate scheduler counters covering all three tests matched **57
  completions, 3,182,592 prefilled tokens, 38,022 decoded tokens after
  the first and 57 prefix bypasses**. No detected overlaps, cached
  tokens, cancellations, errors or restarts. Peak reported active count
  was one with zero waiting or paused. The check used no request bodies.

### Per-task timing ranges

| Input tokens | Task | Output tokens | Reasoning tokens | MTP accepted | Decode min / median / max (tok/s) | HTTP time (s) |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | writing | 192 | 192 | 68.9% | 281.9 / 282.3 / 289.6 | 0.789 |
| 1,024 | code | 192 | 192 | 63.7% | 275.3 / 276.8 / 281.9 | 0.799 |
| 1,024 | tools | 44 | 15 | 82.5% | 372.4 / 373.5 / 376.1 | 0.225 |
| 8,192 | writing | 192 | 192 | 55.9% | 228.5 / 230.1 / 235.3 | 1.536 |
| 8,192 | code | 192 | 192 | 61.9% | 238.9 / 239.7 / 244.2 | 1.503 |
| 8,192 | tools | 44 | 15 | 82.5% | 338.4 / 351.4 / 358.5 | 0.828 |
| 16,384 | writing | 192 | 192 | 64.2% | 247.6 / 248.4 / 252.5 | 2.247 |
| 16,384 | code | 192 | 192 | 56.7% | 237.0 / 237.6 / 242.7 | 2.286 |
| 16,384 | tools | 50 | 21 | 77.1% | 327.3 / 329.6 / 330.8 | 1.619 |
| 65,536 | writing | 192 | 192 | 61.5% | 238.9 / 238.9 / 242.7 | 7.164 |
| 65,536 | code | 192 | 192 | 62.9% | 249.4 / 250.1 / 252.4 | 7.143 |
| 65,536 | tools | 50 | 21 | 77.1% | 312.6 / 313.0 / 318.4 | 6.554 |
| 261,120 | writing | 192 | 192 | 51.3% | 186.0 / 186.2 / 186.6 | 29.619 |
| 261,120 | code | 192 | 192 | 64.0% | 220.4 / 220.4 / 221.1 | 29.866 |
| 261,120 | tools | 158 | 129 | 74.0% | 265.7 / 265.8 / 266.0 | 29.833 |

The **376.1 tok/s** peak covers 43 tokens after the first on a short
function call. Peak prefill of **12,147 tok/s** came from a separate
8,192-token tool request. The first 1K writing request after warmup
prefilled at 2,951 tok/s. We included it in the results.
At 261,120 tokens, median first-token latency reached 28.988 seconds
despite pooled decode of 217.2 tok/s. The repetitive inventory is
useful for fixing lengths. See [fresh documents](#lossless-bf16-cache)
for a different distribution and [multiple callers](#interactive-stalls)
for scheduling costs.

### Longer reply checks

After the sweep we reran writing and code at 1,024 input tokens with a
4,096-token cap. We ran three repetitions of each with xhigh and three
with thinking explicitly off. Each mode used its own sampling defaults.
The [answer table](../README.md#how-long-does-an-answer-take) counts
normal stops with visible text. Direct mode returned all six answers.
In xhigh mode the story finished three times with 1,006 reasoning
tokens and 1,899 total tokens. The code replies exhausted all 4,096
tokens during reasoning. These repeated responses cover two prompts.
They cannot establish an answer completion rate across tasks.

All four long-answer cases changed message digest from the earlier
build. The direct coding reply shrank from 3,613 to 3,412 tokens
and median HTTP time fell from 15.578 to 9.854 seconds. With xhigh
the writing rate fell, yet the reply finished in 8.429 seconds.
The earlier run hit the cap during reasoning after 15.920 seconds.
The changed mix of reasoning and answer text affects decode speed.

These results describe the configured source build. The [automatic
launch test](#automatic-launch-on-the-combined-checkpoint) separately
verified the combined checkpoint. Neither run benchmarks a GitHub
release artifact. The earlier FP8 results differ in model inputs,
execution settings, generated sequences and measurement session.
Their differences cannot isolate the effect of compression.

### What changed with the new defaults?

These are pooled rates from the same benchmark clients on two builds
with the same checkpoint, GPUs, warmed BF16 table and request budgets.
The archive retains the original `live_bf16_2026_12_31` and
`live_concurrency_2026_12_31` records. All rows use decode after the
first token or simultaneous decode except the last, which includes
prefill. Percentages use unrounded rates.

| Workload | Earlier tok/s | Current tok/s | Change |
|---|---:|---:|---:|
| Direct writing, 4,096 cap | 157.4 | 197.9 | +25.7% |
| Direct code, 4,096 cap | 233.2 | 349.4 | +49.8% |
| xhigh writing, 4,096 cap | 258.8 | 227.7 | -12.0% |
| xhigh code, 4,096 cap | 271.1 | 274.5 | +1.2% |
| xhigh mix, 1,024 input | 248.4 | 288.5 | +16.1% |
| xhigh mix, 8,192 input | 225.2 | 244.0 | +8.3% |
| xhigh mix, 16,384 input | 240.3 | 251.6 | +4.7% |
| xhigh mix, 65,536 input | 234.0 | 251.6 | +7.5% |
| xhigh mix, 261,120 input | 202.1 | 217.2 | +7.5% |
| Eight clients, common decode | 671.3 | 637.6 | -5.0% |
| Eight clients, end to end | 625.9 | 596.1 | -4.8% |

The context mix gives each task three requests. A longer response
contributes more tokens. At seed 42, 9 of 15 distinct context cases
matched the earlier message digest. Rejection sampling can change
the token sequence, acceptance and length. The eight-client workload
uses no fixed seed. These are separate runs of the whole system.
For a controlled change to coverage alone see the [draft sweep](RESEARCH.md#request-local-draft-vocabulary).

### Which draft heads ran?

These [counter deltas](SERVING.md#decode-scheduling) count learned
projections. A round can propose up to four tokens. Every run recorded
zero history copies. The eight-client row includes 16 serial warmups.
The timed bursts appear separately below.

| Run | Requests | MTP rounds | 70K projections | 103K projections | Full projections |
|---|---:|---:|---:|---:|---:|
| Context sweep | 45 | 2,454 | 4,236 | 2,424 | 0 |
| Long xhigh | 6 | 7,182 | 7,548 | 8,442 | 0 |
| Long direct | 6 | 4,293 | 7,656 | 4,395 | 0 |
| Eight clients with warmup | 88 | 565 | 1,139 | 700 | 0 |
| Width sweep | 108 | 770 | 1,381 | 387 | 0 |
| Sustained with warmup | 49 | 36,444 | 51,038 | 36,103 | 563 |

The 57 serial chat requests used only reduced projections. This
synthetic mix contains English, code and a simple tool definition.
The sustained workload used the full head 563 times. In a separate
512-token [language-switch trial](RESEARCH.md#request-local-draft-vocabulary)
a single request used all three heads, with 94, 118 and 349 projections
respectively. Counts track proposals, including ones that the target
later rejected.

## Eight clients on the live BF16 service

**27,648 output tokens in 46.38 seconds** of HTTP request time.
On December 31 we sent nine bursts of eight streams to the same
[warm BF16 service](#live-bf16-throughput). The fastest writing burst
delivered **655.4 output tokens/s** during simultaneous decode.
Across all nine bursts the service delivered **596.1 output tokens/s**
including prefill. Inputs are excluded from the token count.

We used the native `/generate` endpoint and the [historical eight-stream
workload](#eight-streams-compared-with-sglang). Each burst used eight
short prompts with 384 forced output tokens each, no prefix reuse and
no fixed seed. We primed the 16 prompts first. The mixed group used
four code and four writing prompts. Each group ran three times. These
raw continuations measure throughput without chat formatting or client
tools. They do not measure time to a finished answer.

| Workload | Peak decode | Median decode | Pooled decode | Pooled end to end | MTP rounds |
|---|---:|---:|---:|---:|---:|
| Writing | 655.4 | 654.6 | 653.9 | 612.7 | 0 |
| Mixed | 628.1 | 625.6 | 626.0 | 586.9 | 3 |
| Code | 635.6 | 632.4 | 633.4 | 589.3 | 0 |
| All | 655.4 | 632.4 | 637.6 | 596.1 | 3 |

All rates are **aggregate output tokens/s**. Shared decode starts when
the last stream delivers its first token update and ends when the
first stream delivers its final token update. We sum token increments
inside that interval. End-to-end timing starts at the first send and
ends at the last token update. Peak and median use per-burst rates.
Pooled rates divide total tokens by total time for the relevant window.
Idle checks and warmups are excluded. The all-workload median uses
nine bursts. The fastest result is a burst average.

The earlier nine bursts pooled 671.3 tok/s in simultaneous decode
and 625.9 end to end. This rerun was 5.0% and 4.8% slower respectively.
Only three speculative rounds ran during timed bursts. The width-eight
graph already grouped expert reads, and the new grouping switch applies
at widths four to seven. These measurements do not identify the cause
of the regression. They give no evidence of a speedup at eight clients.

### When does MTP switch off?

The [scheduler](PERFORMANCE.md#scheduling) decides by **ready decoders**.
One eligible stream can speculate adaptively. With multiple active jobs,
one or two ready streams can each speculate at depth two. Three to eight
ready streams share a target-only graph. After joining that graph a
stream stays target-only for the rest of its decode. The three MTP rounds
in the mixed bursts were counted over whole requests. Different prompt
lengths can leave only one or two decoders ready while others prefill.

We repeated one 28-token code prompt at every width, with a different
seed per lane and 256 forced output tokens per stream. All 18 bursts
with three or more clients recorded zero MTP rounds. The rates below
pool three bursts per width, in aggregate output tokens/s.

| Clients | Pooled decode | Pooled end to end | MTP rounds by trial |
|---:|---:|---:|---:|
| 1 | 347.6 | 328.7 | 69 / 69 / 69 |
| 2 | 315.0 | 298.1 | 187 / 188 / 188 |
| 3 | 375.6 | 352.5 | 0 / 0 / 0 |
| 4 | 448.6 | 417.7 | 0 / 0 / 0 |
| 5 | 505.9 | 467.6 | 0 / 0 / 0 |
| 6 | 549.8 | 504.4 | 0 / 0 / 0 |
| 7 | 590.0 | 537.9 | 0 / 0 / 0 |
| 8 | 655.6 | 591.5 | 0 / 0 / 0 |

Two clients delivered less total throughput than one here. Changing
client count also changes scheduling, token paths and acceptance. This
sweep does not isolate MTP cost or establish a compute bottleneck.
An [earlier comparison with experimental eight-way MTP](DECODE_PROFILE.md#serving-results-and-profile)
found 584 end-to-end writing tokens/s with target-only decode and 424
at MTP depth two. On code the same comparison was 581 and 556.
Those runs used a different scheduler and host cache.

**Traffic checks.** The client reconciled admissions, completions,
uncached tokens and errors around each burst. Aggregate service logs
matched all 88 requests including priming in the first run and all
108 in the width sweep. There were no observed extra requests, prefix
hits, cancellations, errors, pauses or restarts. The first run logged
eight active clients. The width sweep logged activity only after each
burst drained, so its concurrency comes from overlapping client streams.
See [reproduction commands](RELEASE_CHECKS.md#live-concurrent-throughput)
and `adaptive_concurrency_2026_12_31` in the [aggregate data](3090-nvlink.json).

### Copying and two-client batching

History copying and two-client batching are off by default. Grouping
expert reads from four to seven clients is on. These exploratory trials used
separate builds and workloads. The figures are decode tokens/s. They
do not enter the headline tables.

| Workload | Change | Off | On |
|---|---|---:|---:|
| Near-verbatim Python edit, direct, adaptive draft | `history_copy` | 421.5 | 469.4 |
| Two clients, thinking, code and writing | `batch_pair` | 234.7 | 268.9 |
| Two clients, predictable inventory, partial cache | `batch_pair` | 299.7 | 272.0 |
| Six clients, direct with GPU presence | `group_decode` | 503.1 | 537.0 |
| Six clients, thinking | `group_decode` | 506.1 | 538.5 |

**Try copying on edits.** One request asked for a rename in an
866-token Python fixture (seed 77, 384 output tokens). Copying saved
learned proposals over 64 rounds. A separate full-draft trial (seed
107, 384 forced tokens) accepted 241 copied tokens in 64 rounds and
rose from 378.1 to 451.1. New code, prose and inventory generation
produced no copy attempts in that trial. An earlier thinking repetition
test slowed down. Building the index and searching recent history add
work, and the target still has to check a poor guess. Enable
[`history_copy` on the request](SERVING.md#decode-scheduling) when
long exact matches are likely.

**Test batching with your own pair of clients.** Once both streams
join the target-only graph they give up further speculative rounds.
Sharing reads helped when drafts were hard to predict. On regular
output, MTP could advance several tokens per round and won instead.
The [server switch](SERVING.md#optional-execution-settings) affects
all pairs. Grouping expert reads is independent of that threshold.

The code and writing trials used 256 forced tokens per stream and
seeds starting at 42. They timed decode from the last first token
until the last completion, which can count work done during startup.
Prefix hits varied. The two-client thinking result including prefill
was 254.8 tokens/s with batching. Use the stricter simultaneous window
above for the headline throughput. These short comparisons identify
workloads worth testing and have limited repeat coverage.

**Why can the answer change under load?** A stream may take one more
speculative step before the other streams become ready. With rejection
sampling, that can change which random draws reach the target. In a
repeat trial the eight-client story changed after one extra MTP round
with both penalty implementations. In a [fixed-draw control](RESEARCH.md#integrated-checks)
all 16 concurrent replies matched serial runs. This checks one source
of variation. It cannot establish equal task accuracy, especially if
aggregate context pressure also changes the KV tier.

## Quality and agent results

Both Cordite rows use QAT-HAWQ experts. The BF16 engram row reports
the earlier comparison. The FP8 row adds the December 30 runs. The
[measured FP8 profile](DEPLOYMENT.md#measured-fp8-profile) applies to
the new BFCL run. Choice and distribution tests use offline scorers.

| Configuration | MMLU-Pro | BBH deduction | BFCL matched | BFCL full | PPL | KL from BF16 |
|---|---:|---:|---:|---:|---:|---:|
| Transformers BF16 | 58.29% | 63.6% | — | — | 3.4182 | 0 |
| Cordite QAT, BF16 engrams | 59.18% | 60.0% | 94/200 | 338/800 | 3.3736 | 0.05270 |
| Cordite QAT, FP8 engrams | 59.24% | 57.6% | 79/200 | 322/800 | 3.3778 | 0.05401 |
| llama.cpp Unsloth | 57.50% | 66.0% | 89/200 | — | 3.4204 | 0.03624 |
| Strata Balanced v3 | 57.90% | 59.2% | 79/200 | — | 3.3651 | 0.03706 |

- **MMLU-Pro** covers [12,032 test questions](#complete-mmlu-pro-test-split).
  **BBH** covers [250 seven-object deduction questions](#seven-object-logical-deduction).
  Both use two demonstrations, thinking off and ranking over valid answer letters.
- **BFCL** measures execution across multiple turns with xhigh thinking.
  The [matched subset](#extended-matched-bfcl-results) contains 50 cases
  from each of four categories. Only Cordite completed the
  [full 800-episode Multi-Turn split](#multi-turn-tool-execution).
  The subset overlaps the full run. A dash means unmeasured.
- **PPL** and **KL** use [102,400 fixed next-token predictions](#extended-distribution-results)
  over 635 histories. Lower is better. KL is forward divergence from
  Transformers BF16 in nats per prediction. Each model saw the same
  histories. A lower perplexity on those continuations can coexist
  with more disagreement with the reference.

Cordite with FP8 engrams had the highest MMLU-Pro score. The earlier
BF16 engram run passed the most matched BFCL cases. llama.cpp led on
deduction and had the lowest KL among the three serving engines. Strata had the lowest pooled perplexity.
The [weight comparison](#three-engines-on-two-rtx-3090s) accounts for
the much larger BF16 engram table. The engines used different
checkpoints, interfaces and drafting methods.

Run `python3 scripts/benchmark_summary.py --check` from the source root
with Python 3.11 or newer. It recalculates the [README rates](../README.md#how-fast),
this comparison, domain results, RAM profiles, paired speeds and diagnostics
from the saved aggregates. It also checks both serving examples against the
recorded execution settings. This command requires no model or GPU.

### What changes with the engram table

On December 30 we ran the same choice and next-token scorers twice.
Only the engram source changed. Both runs used the same QAT experts,
input IDs, scorer binaries and 512 MiB host cache. These tests have
no sampled reasoning, speculative tokens or prefix hits. The table
reports FP8 minus BF16. A flip can also change one wrong answer to
another. Intervals are paired 95% bootstrap intervals.

| Task | BF16 correct | FP8 correct | Changed letters | Gained | Lost | Difference in percentage points |
|---|---:|---:|---:|---:|---:|---:|
| MMLU-Pro, 12,032 | 7,121 | 7,128 | 1,525 | 367 | 360 | +0.058 [-0.399, +0.499] |
| BBH, 250 | 150 | 144 | 26 | 6 | 12 | -2.400 [-5.600, +0.800] |

The two aggregate accuracy differences were small relative to their
intervals. On MMLU-Pro, 12.7% of answer letters changed despite the
seven-question difference in the total.

Both candidates saw the same forced continuations. The reference
used the original BF16 model in Transformers. The five domains each
contribute 20,480 predictions. The pooled PPL exponentiates the
mean token loss across domains.

| Domain | BF16 engram PPL | FP8 engram PPL | BF16 engram KL | FP8 engram KL |
|---|---:|---:|---:|---:|
| WikiText | 7.3168 | 7.2987 | 0.07169 | 0.07237 |
| C4 | 12.1736 | 12.1944 | 0.04737 | 0.04817 |
| Python | 1.8950 | 1.9032 | 0.10370 | 0.10763 |
| Tool calls | 1.0591 | 1.0607 | 0.00509 | 0.00543 |
| GSM8K | 2.4447 | 2.4472 | 0.03568 | 0.03645 |
| Pooled | 3.3736 | 3.3778 | 0.05270 | 0.05401 |

FP8 changed pooled forward KL by **+0.00131 [+0.00070, +0.00192]** nats per prediction
and PPL by **+0.00412 [-0.00109, +0.00932]**. The top token differed from the original
model at 6,586 positions with BF16 engrams and
6,641 with FP8. The BF16 table better preserved the reference
distribution on this sample. Neither setting reproduced the full model.
The BF16 engram control matched all eight saved per-position statistics
from the earlier comparison across all 102,400 positions. That checks
the recorded metrics, without establishing bitwise equality of logits.

### Sampled agent runs by engram format

The two full xhigh BFCL runs used the same grading protocol, four
workers and 8,192 tokens per reply. The earlier BF16 run and the new
FP8 run also differed in build, cache settings and sampling draws.
A paired comparison by case cannot attribute the difference to engram
precision alone.

| Category | Earlier BF16 / 200 | FP8 / 200 | Earlier BF16 matched / 50 | FP8 matched / 50 |
|---|---:|---:|---:|---:|
| Base | 108 | 111 | 24 | 27 |
| Missing function | 53 | 49 | 17 | 13 |
| Missing parameter | 80 | 71 | 23 | 17 |
| Long context | 97 | 91 | 30 | 22 |
| **Total** | **338/800** | **322/800** | **94/200** | **79/200** |

Both runs passed 248 of the same episodes. BF16 alone passed 90 and
FP8 alone passed 74. The difference was **−2.00 percentage points**
[−5.25, +1.125] over 800 cases. On the matched 200 it was −7.5 points
[−14.0, −1.5]. These intervals capture resampling of cases within
categories. Repeating generation could add more variation. llama.cpp
and Strata results come from the earlier matched subset.

The FP8 run made 11,296 requests with 130,769,185 input tokens and
4,825,226 output tokens. It recorded 472 grader failures, six turn-count
mismatches and zero request errors. Of 36 episodes containing at least
one of 47 length stops, one passed. We retained 200, 580 and 20 unique
episodes across three sessions, replaying two interrupted batches in
full. We omit combined timing. See the [reproduction notes](RELEASE_CHECKS.md#paired-engram-checks).

## Live accuracy checks

On December 29 the tuned FP8 server stayed online for serial checks.
Each request used xhigh, the normal sampling defaults and a fixed seed.
The client waited for empty queues before sending each generation.
No overlapping client admissions were detected during the measured
requests. This run does not establish latency under concurrent traffic.
The [replay procedure](RELEASE_CHECKS.md#accuracy-checks-on-a-running-service)
uses the published digests of the synthetic responses.

| Check | Result | What was verified |
|---|---:|---|
| Pre-change response replay | 9/9 | Message digests, input and output lengths and all three MTP counters at 1K, 8K and 16K |
| Vision | 6/6 | Left and right colors in both orders, PNG, JPEG and WebP |
| Client function streams | 9/9 | 16 calls including parallel URLs, typed arguments and progress labels |
| Mock tool follow-ups | 2/2 | Answers used the supplied result. No live search or URL fetching |
| Prefix reuse | 921/922 tokens | The two responses matched |
| Retrieval | 9/9 | One code at each of 10%, 50% and 90% of the filler at 8,202, 16,396 and 32,767 tokens |

We also ran two **small diagnostic samples**. The first ARC run
scored 51 exact answers. Inspection of benchmark-only responses
revealed that the model sometimes wrapped a single letter in Markdown
bold. The repeat below reports both rules. The second score includes
the first. Both reject extra explanations, ambiguous answers and
incomplete replies.

| Sample | Correct bare answer | Correct allowing bold | Wrong letter or number | Other output |
|---|---:|---:|---:|---:|
| ARC-Challenge, first 100 | 51 | 88 | 3 | 9 |
| GSM8K, first 25 | 18 | 22 | 0 | 3 |

These are generated answers with caps of 1,536 and 2,048 tokens
respectively. They cannot substitute for full-split scores or a
logit comparison. See the [live procedure](RELEASE_CHECKS.md#accuracy-checks-on-a-running-service)
and `live_accuracy_2026_12_29` in the [aggregate file](3090-nvlink.json).

### December 31 follow-up with lossless BF16 engrams

These checks preceded the adaptive defaults. For the new build see
[fixed-draw and target-score checks](RESEARCH.md#integrated-checks).

We repeated the [live checks](RELEASE_CHECKS.md#accuracy-checks-on-a-running-service)
with the combined QAT checkpoint, CPU compression, 32 GiB of RAM and
two RTX 3090s with NVLink. The xhigh requests used fixed seeds and
client-defined functions without strict decoding. No external tools ran.

| Check | Result | Observation |
|---|---:|---|
| Raw generation vs streamed Chat Completions | 7/7 | Reasoning text, reasoning token count and answer agreed on synthetic follow-ups with tools enabled |
| Client function streams | 6/9 | Three requests produced invalid progress labels |
| Mock tool follow-ups | 1/2 | The search case failed before the client could supply its mock result |
| Vision and retrieval | 6/6 and 9/9 | Same formats and positions as above |
| Prefix reuse | 921/922 tokens | Responses matched |
| Replay against uncompressed BF16 engrams | 27/27 | Normalized message digests, token counts and MTP counters matched. In 24 cases the 192-token cap cut off reasoning before an answer |

On raw replay, all four failing requests began the `__labels__` value
with `[` where the schema required an object. The search follow-up
also lacked the closing `>` on the opening parameter tag. These errors
were visible before Chat parsing. The earlier FP8 run passed these
fixtures, but the build and engram precision both changed. This
comparison cannot isolate the cause.

We separately checked one greedy next token at the first scored position
of the first 80 examples per domain in the five-domain perplexity set.
All 400 correct/incorrect decisions matched the earlier Cordite BF16
engram run. Two incorrect predictions can select different tokens.
Cordite matched the target 190 times and the saved full BF16 Transformers
reference matched 188 times, with 34 different decisions. On 20 other
histories selected for known disagreements with Transformers, the live
server repeated the earlier Cordite token in every case. These checks
cannot establish numerical parity or estimate a general disagreement rate.

## Host RAM and engram speed

**More RAM helped most on new documents.** With BF16 engrams, shrinking
the workload budget from the 32 GiB profile to the 16 GiB scenario
raised median time to first token from **1.87 to 3.49 seconds** on
fresh text. Median end-to-end time went from 2.70 to 4.33 seconds.
Once those rows were in cache, both BF16 setups returned a first token
in about 1.2–1.3 seconds. Prefix reuse was disabled on every request.

On December 30 we ran the same executable, GPUs, NVLink connection
and local NVMe storage for all three profiles. The container stayed at
32 GiB. We simulated a smaller allocation with a tighter cgroup around
the entire benchmark, including the server, client and filesystem cache.
We reserved the same 3 GiB outside each hard limit. This measures a
smaller serving budget without reproducing every effect of resizing a
container or competing workloads on the host.

| Profile | Reclaim / hard limit | Host table rows | Peak anonymous memory | Ready after |
|---|---:|---:|---:|---:|
| FP8 32 GiB | 28 / 29 GiB | 160,003,584 | 20,530 MiB | 116.9 s |
| BF16 32 GiB | 28 / 29 GiB | 111,149,056 | 28,127 MiB | 95.6 s |
| BF16 16 GiB scenario | 12 / 13 GiB | 44,040,192 | 11,682 MiB | 69.6 s |

Both BF16 profiles used the [combined checkpoint](../README.md#build-a-single-bf16-engram-checkpoint)
and a disk-backed host cache with GPU row caching off. We warmed
26.5 GiB and 10.5 GiB of rows respectively. The [FP8 profile](DEPLOYMENT.md#measured-fp8-profile)
held its entire 19.07 GiB table in RAM and used mapped GPU lookup
with 186 MiB per GPU. FP8 changes both the row values and lookup path.
All three processes reached their memory pressure threshold. No run
hit the hard limit, used swap or had an OOM event. These single-stream
runs do not establish memory headroom under concurrent vision traffic.

### Throughput by working set

Each cell gives **median prefill / pooled decode** in tokens per
second across nine requests. Decode includes MTP. The first two rows
use nine different 12,328–12,331-token prompts from WikiText, C4 and
Python, then the same nine again. The remaining rows use the
[synthetic inventory tasks](#context-and-speculative-decode) at exact
token counts, three tasks repeated three times. All 189 requests used
xhigh, seed 42 and a 192-token cap. Client tools could stop sooner.

| Workload | FP8 32 GiB | BF16 32 GiB | BF16 16 GiB scenario |
|---|---:|---:|---:|
| Fresh text | 10,827 / 248.5 | 6,606 / 249.4 | 3,542 / 239.4 |
| Repeated text | 10,489 / 247.9 | 9,677 / 254.3 | 10,372 / 260.7 |
| 1,024 | 9,027 / 242.8 | 8,599 / 240.7 | 8,719 / 240.5 |
| 8,192 | 10,499 / 240.3 | 10,194 / 221.6 | 10,567 / 222.3 |
| 16,384 | 10,241 / 227.8 | 10,131 / 233.6 | 10,382 / 233.9 |
| 65,536 | 9,559 / 233.9 | 9,485 / 227.1 | 9,804 / 227.5 |
| 261,120 | 8,625 / 206.9 | 8,571 / 197.8 | 8,791 / 197.5 |

### Storage reads and first-token latency

| Profile | Text pass | Median first token | Host miss rate | Mean storage read per request |
|---|---|---:|---:|---:|
| FP8 32 GiB | Fresh | 1.147 s | 0.00% | 1.2 MiB |
| FP8 32 GiB | Repeat | 1.185 s | 0.00% | 0.0 MiB |
| BF16 32 GiB | Fresh | 1.874 s | 23.81% | 186.8 MiB |
| BF16 32 GiB | Repeat | 1.285 s | 0.00% | 0.0 MiB |
| BF16 16 GiB scenario | Fresh | 3.488 s | 51.07% | 411.9 MiB |
| BF16 16 GiB scenario | Repeat | 1.197 s | 0.00% | 0.0 MiB |

Host miss rate divides total host misses by host hits plus misses.
Storage reads use Linux process I/O counters over the entire request.
They can include readahead and other files. A host miss can be
satisfied from file cache. The FP8 table was already resident.

For the fresh documents, the smaller BF16 configuration read **2.2×**
as much per request. Decode fell about 4% while prefill fell about
46%. The repeated documents incurred no host misses. Highly repetitive
inventory text also reuses many rows. Its long-context rates are
a poor basis for predicting the cost of unseen prose.

The two BF16 runs matched response digests, output lengths and MTP
counts on **63/63** paired requests. Across the five inventory lengths,
pooled BF16 decode rates differed by at most 0.3% at each length.
The FP8 run reproduced all 45 response digests from the earlier FP8
context sweep. In the new comparison FP8 matched BF16 on 12/63
response digests, including 9/63 that also matched MTP counters and
output lengths. Different sampled continuations can affect decode
rates. A different digest says nothing about which answer was better.

Each setup ran once, in the order smaller BF16, FP8, larger BF16. Small timing differences can reflect clock and
storage variation. See [reproduction details](RELEASE_CHECKS.md#host-ram-and-engram-speed)
and `ram_speed_2026_12_30` in the [aggregate data](3090-nvlink.json).

## BF16 prefill read experiments

**Batched reads helped most when the host cache was small.** In the
16 GiB scenario, direct batched reads cut median time to first token
by 33% and raised median prefill by 49% on fresh text. Linux reported
82% fewer storage bytes per request. At 32 GiB the same change saved
about 0.10 seconds and 84% of the read traffic. Warm repeats took
slightly longer with direct reads at both sizes.

This is a separate comparison using one new binary and the same
unaltered BF16 checkpoint, local NVMe, public documents, execution
settings and [whole-workload budgets](#host-ram-and-engram-speed)
as above. Each profile started once with zero checkpoint file pages
resident and then warmed its RAM cache. The 16 GiB scenario uses
a 13 GiB hard limit and the 32 GiB setup uses 29 GiB. Both reserve
3 GiB outside the benchmark. Storage reads are process counters over
the whole request. The SSD may transfer a different number of bytes
internally.

TTFT is median time to first token. Read volume is the mean for the
nine fresh documents. Prefill and decode are respectively the median
and pooled tokens/s for those documents. Each repeat uses the same
text with prefix reuse disabled. Matches count equal response digests,
output lengths and MTP counters against the same-budget standard loader
across those 18 requests and nine inventory requests through 16K.

| GiB | BF16 loader | Fresh TTFT | Read MiB/request | Fresh prefill | Fresh decode | Repeat TTFT | Matches / 27 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Standard | 3.591 s | 413.3 | 3,441 | 239.8 | 1.173 s | reference |
| 16 | Buffered batch | 2.424 s | 411.9 | 5,100 | 241.7 | 1.211 s | 27 |
| 16 | Direct batch | 2.405 s | 73.2 | 5,143 | 241.8 | 1.202 s | 27 |
| 16 | Direct + protection + hints | 2.442 s | 72.7 | 5,064 | 240.3 | 1.263 s | 27 |
| 16 | Direct + smaller graphs | 2.577 s | 73.8 | 4,798 | 220.2 | 1.293 s | 4 |
| 16 | Standard + GPU rows | 6.145 s | 410.3 | 2,010 | 229.0 | 1.223 s | 27 |
| 32 | Standard | 1.853 s | 187.2 | 6,677 | 249.8 | 1.235 s | reference |
| 32 | Buffered batch | 1.724 s | 186.3 | 7,186 | 251.2 | 1.302 s | 27 |
| 32 | Direct batch | 1.753 s | 29.4 | 7,064 | 250.8 | 1.256 s | 27 |
| 32 | Direct + protection + hints | 1.722 s | 29.3 | 7,201 | 250.9 | 1.217 s | 27 |
| 32 | Direct + smaller graphs | 1.411 s | 29.6 | 8,783 | 230.0 | 1.270 s | 4 |

The two batched readers precompute row addresses, group unique misses
within each wide graph and issue up to 256 reads at a time. Both used
io_uring for all 905,008 planned fresh reads at 16 GiB and 421,733 at
32 GiB. Both recorded the same host misses as the standard loader.
Buffered batches still read about as many bytes as the standard path.
Direct batches used 512-byte aligned ranges. The similar timings
suggest that grouping and concurrency account for much of the gain.
The experiment does not isolate each of those changes.

**Graph shape changed the continuations.** Starting with 1,024 rows
let the next gather overlap GPU work earlier. It lowered fresh TTFT
to 1.411 s at 32 GiB but slowed the 16 GiB run relative to direct
batches of the standard width. Only 4/27 paired requests matched at
each budget, the three 1K requests and the 8K client tool case.
The two smaller-graph runs matched one another on 27/27. A different
partition can change floating-point rounding and sampled continuations
even with seed 42. These comparisons measure reproducibility, not answer
quality. Smaller graphs stay off by default.

**Protecting hot rows had little effect on first encounters.** Training
the warmup list on separate public blocks yielded 17,434 row IDs.
Enabling both the list and protection reduced fresh host misses from
925,530 to 919,793 at 16 GiB and from 431,507 to 429,819 at 32 GiB.
Both reductions were under 1%. The small timing differences went in
opposite directions. This run cannot separate the two effects or
predict performance under sustained eviction pressure.

**Partial GPU caching regressed on fresh BF16 text.** The sharded
186 MiB per GPU path at 16 GiB served 390,020 row hits from VRAM.
Host misses barely changed, from 925,530 to 922,799. This path stages
rows synchronously during wide prefill and does not overlap the next
host gather with the current GPU graph. It took 6.145 s to first token
on fresh text and 1.223 s on repeated text. The mapped full-table FP8
path uses a different lookup strategy.

All 330 requests finished without server errors, hard memory limit
events or OOMs. In each trial the salted 8K repeat reused 8,192 tokens.
All 33 salted checks matched their own uncached responses. These are
single-stream tests with one pass per configuration. Small differences
can reflect storage and clock variation. For similar partial BF16
deployments, try direct batches with standard graph sizes and GPU row
caching off. Check both first encounters and repeats on local hardware.

See the [loader settings](SERVING.md#bf16-prefill-io),
[layout analysis](RESEARCH.md#can-a-page-hold-all-the-rows-for-a-token--2026-12-30),
[replay instructions](RELEASE_CHECKS.md#bf16-prefill-read-experiments)
and `bf16_prefill_reads_2026_12_30` in the [aggregate data](3090-nvlink.json).

## BF16 table on a second drive

Moving a verified copy of the BF16 table to a second NVMe reduced time
to first token on **all 18 fresh-document comparisons** with the direct
reader. Median TTFT fell by 34.2% in the 16 GiB scenario and 10.5% at
32 GiB. Median prefill rose by 52.0% and 11.7% respectively. At 16 GiB
the second drive came within 0.08 seconds of the 32 GiB combined direct
run. That comparison covers ingestion of these documents only.

The original combined checkpoint stayed on the first NVMe. We
[extracted the table](../README.md#copy-the-bf16-table-to-a-second-drive)
to a Kingston KC3000 on a different storage path. Both paths used ext4
with 4 KiB blocks and accepted 512-byte direct reads. The export verified
all 128 table tensors and three lookup tensors by SHA-256. The second
copy uses aligned engram files. The original predates that layout.
The results include both file layout and drive differences.

| GiB | BF16 source and reader | Ready | Fresh TTFT | Fresh prefill | Fresh decode | Read MiB/request | Repeat TTFT |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Combined, direct | 64.8 s | 2.793 s | 4,427 | 233.4 | 73.2 | 1.180 s |
| 16 | Second drive, direct | 57.1 s | 1.839 s | 6,729 | 252.0 | 57.0 | 1.195 s |
| 32 | Combined, standard | 105.9 s | 2.122 s | 5,831 | 247.6 | 185.4 | 1.328 s |
| 32 | Combined, direct | 94.9 s | 1.762 s | 7,028 | 249.7 | 29.4 | 1.261 s |
| 32 | Second drive, direct | 82.1 s | 1.578 s | 7,848 | 254.1 | 26.6 | 1.223 s |

The [same 30-request trial](#bf16-prefill-read-experiments) ran once
per configuration on the same binary. Ready measures seconds from
process launch through warmup. Fresh prefill and decode are median and
pooled tokens/s on nine new documents. Repeat TTFT uses those documents
again with prompt caching bypassed. The memory limits include file
cache, server and client. We checked both sets of indexed files for
zero resident pages before each launch.

Against the 32 GiB standard reader, the second drive with direct reads
cut median fresh TTFT by 25.6% and raised median prefill by 34.6%.
That comparison includes the loader change. At 16 GiB a warm repeat
took 15 ms longer with the second drive. All 150 requests completed
without server errors or hard memory limit events. The 8K repeat
reused 8,192 tokens in every profile.

The two direct paths matched on response digests, lengths, MTP counters
and host cache hits and misses for **54/54** timed comparisons. On the
second drive the 8K inventory tasks reached 10,854 and 10,816 median
prefill tokens/s at 16 and 32 GiB respectively. Those repetitive inputs
reuse far more rows than the fresh documents. Performance also varied
between sessions. The same 16 GiB combined direct configuration took
2.405 s in the earlier run and 2.793 s here. Use the paired measurements
as evidence for this workload, with no guarantee of the same gain under
other storage loads or concurrent requests.

See the [replay steps](RELEASE_CHECKS.md#bf16-table-on-a-second-drive)
and `bf16_second_drive_2026_12_30` in the [aggregate data](3090-nvlink.json).

## Rolling prompt staging

This trial used the [second NVMe](#bf16-table-on-a-second-drive) for
all configurations. The existing direct reader already gathers the
next graph's inputs in RAM while the current graph runs. The optional
[staging path](ARCHITECTURE.md#rolling-prompt-staging) also overlaps the
first layer with the initial gather, uploads tiles to both GPUs as they
become ready and shares repeated rows across the prompt. We varied
the maximum number of reads per batch independently of staging.

| GiB | Read depth | Staging | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill |
|---:|---:|---|---:|---:|---:|---:|---:|
| 16 | 256 | Off | 1.847 s | 6,701 | 254.5 | 1.160 s | 10,697 |
| 16 | 256 | On | 1.929 s | 6,416 | 251.4 | 1.179 s | 10,538 |
| 16 | 1,024 | Off | 1.839 s | 6,734 | 253.4 | 1.219 s | 10,166 |
| 16 | 1,024 | On | 1.818 s | 6,810 | 253.5 | 1.189 s | 10,434 |
| 32 | 256 | Off | 1.564 s | 7,923 | 253.4 | 1.264 s | 9,819 |
| 32 | 256 | On | 1.534 s | 8,076 | 253.6 | 1.233 s | 10,060 |
| 32 | 1,024 | Off | 1.545 s | 8,021 | 254.8 | 1.215 s | 10,215 |
| 32 | 1,024 | On | 1.507 s | 8,221 | 255.0 | 1.203 s | 10,326 |

Each profile ran on the same build with 8,192-row Tensor Core prefill,
eight slots, vision, MTP, xhigh, seed 42 and a 192-token cap. The
16 GiB scenario applies a 13 GiB hard limit around the whole workload
inside a 32 GiB container. At 32 GiB the hard limit is 29 GiB. Both
disable swap. We checked for zero model file residency before startup,
then warmed the BF16 RAM cache. Each row uses nine fresh documents
of about 12K tokens and the same nine again with prefix reuse bypassed.
TTFT and prefill are medians. Decode pools tokens after the first over
their combined decode time. All rates are tokens/s.

At 32 GiB the deeper queue and staging together cut median fresh TTFT
by 57 ms (3.6%) and raised prefill by 3.8% over the depth-256 control.
At 16 GiB the same combination saved 29 ms (1.6%) on fresh documents,
while the depth-256 control was fastest on repeats. Isolating staging
at depth 1,024, it saved 38 ms at 32 GiB and 21 ms at 16 GiB. All
nine fresh documents improved at each budget. At depth 256 staging
slowed all nine at 16 GiB, adding 82 ms to the median. Each profile ran
once in the recorded order. Small differences may reflect run variance.

All 108 paired comparisons with staging on and off at the same read
depth and RAM budget matched on response digest, generated length and
MTP round, proposal and acceptance counts. These include nine additional
writing, code and client-tool cases per profile at 1K, 8K and 16K.
All 24 salted prefix checks reproduced the uncached response, with
0, 8,192 and 0 cached tokens per sequence. No profile hit its hard
memory limit. These checks cover the measured inputs only.

Across the nine fresh documents each staged run uploaded 110,880
prompt positions and reused 268,026 rows from temporary host storage.
Most of those repeated rows were already available in RAM in the
control. Smaller transfer groups gave the reader fewer opportunities
to combine neighboring misses. Planned block reads went from 905,065
to 907,549 at 16 GiB and from 421,760 to 423,034 at 32 GiB.
The first layer is the only part of the initial transformer pass that
can run before the first batch of engrams arrives.

See the [replay steps](RELEASE_CHECKS.md#rolling-prompt-staging)
and `bf16_prompt_staging_2026_12_30` in the [aggregate data](3090-nvlink.json).

## Continuous reads and early prefetch

This [single-drive comparison](RELEASE_CHECKS.md#continuous-reads-and-early-prefetch)
keeps the Kingston BF16 table, staging and a read depth of 1,024 fixed.
The direct control waits for each batch to finish. Continuous I/O
refills slots while other reads remain in flight. The third profile
also starts up to 2,048 uncached positions at admission, once the
scheduler knows the prefix length. All profiles use the same executable.

| GiB | Reader | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Early rows |
|---:|---|---:|---:|---:|---:|---:|
| 16 | Direct batches | 1.926 s | 6,437 | 252.2 | 1.186 s | 0 |
| 16 | Continuous | 1.828 s | 6,769 | 253.3 | 1.182 s | 0 |
| 16 | Continuous + early prefetch | 1.821 s | 6,797 | 251.6 | 1.227 s | 175,660 |
| 32 | Direct batches | 1.531 s | 8,093 | 253.0 | 1.241 s | 0 |
| 32 | Continuous | 1.604 s | 7,733 | 252.8 | 1.293 s | 0 |
| 32 | Continuous + early prefetch | 1.513 s | 8,186 | 253.1 | 1.234 s | 78,789 |

The [rolling staging protocol](#rolling-prompt-staging) applies here.
The 16 GiB scenario limits the entire workload to 13 GiB inside the
32 GiB container. The larger budget allows 29 GiB. Both disable swap.
TTFT and prefill are medians across nine documents of about 12K tokens
each. Decode pools tokens after the first over combined decode time.
Rates are tokens/s. Early rows count positions supplied from speculative
storage across all nine fresh documents, including duplicates. Each
profile ran once. The repeats bypassed prefix reuse.

At 16 GiB continuous reads improved fresh TTFT on all nine documents,
saving 98 ms at the median. Adding early prefetch saved another 7 ms
at the median, with three of nine individual documents improving over
continuous reads alone. At 32 GiB continuous reads alone slowed all
nine. Its repeats also slowed by 52 ms despite zero planned storage
reads. The combination saved 18 ms over direct batches at 32 GiB.

These are small differences relative to observed variation. In the
[previous session](#rolling-prompt-staging) direct batches with staging
at the same depth reached 6,810 and 8,221 tokens/s, slightly above both
new combined results. The sessions used different builds. This trial
does not establish a repeatable speedup. Manual TOML keeps these
options off when omitted. Automatic BF16 serving selects the streaming
reader and enables early prefetch on eligible peer configurations.
A full compressed cache skips disk prefetch.

Every reader issued the same number of planned block reads across the
nine fresh documents, 907,549 at 16 GiB and 423,034 at 32 GiB. All used
io_uring. None issued more during the repeats. All 108 timed comparisons
against same-budget controls matched on response digest, generated
length, MTP counters and host hits and misses. All 18 prefix checks
reproduced the uncached response with 0, 8,192 and 0 reused tokens per
sequence. No profile hit its hard memory limit.

See `bf16_continuous_reads_2026_12_30` in the [aggregate data](3090-nvlink.json).

## Lossless BF16 cache

The [lossless encoder](RESEARCH.md#lossless-bf16-rows) reduced the
original BF16 payload from 38.15 to 26.28 GiB. A separate scan verified
all 160,003,584 rows bit for bit. The full table fits the 26.5 GiB
cache budget. The partial cache holds 111,149,056 uncompressed rows.

| BF16 cache | Ready | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill | Repeat decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Partial | 100.4 s | 1.626 s | 7,613 | 253.5 | 1.300 s | 9,537 | 258.4 |
| Lossless | 160.0 s | 1.272 s | 9,744 | 260.4 | 1.163 s | 10,664 | 260.4 |

These [matched trials](RELEASE_CHECKS.md#lossless-bf16-cache) used
one executable and the same 32 GiB setup, with a 29 GiB hard limit
and no swap. Only `engram_compress` changed. Both used the Kingston
BF16 source, staging, full context, eight slots, vision, MTP, xhigh,
seed 42 and a 192-token cap. The partial cache used continuous direct
reads at depth 1,024 and early prefetch. The complete cache decoded
rows in RAM. Each profile started once with cold checkpoint files and
warmed its cache before accepting traffic.

Ready includes startup and warmup. TTFT and prefill are medians for
nine fresh documents of about 12K tokens each and then the same nine
again. Both passes bypassed prefix reuse. Decode pools tokens after
the first over their combined decode time. Rates are tokens/s.

**Fresh prefill rose 28.0% and median TTFT fell 354 ms (21.7%).**
All nine fresh documents and all nine repeats reached the first token
sooner. On fresh text, 431,507 host misses and 423,034 planned block
reads fell to zero. Whole-process storage reads averaged 27.58 MiB
and 0.21 MiB per fresh request respectively. The latter counter can
include files unrelated to the engram table.

The cost was 59.6 seconds more startup time. The measured CPU unpack
overhead was small enough to retain a net gain on these documents.
The complete table also skips sorting misses, LRU updates and indexing
repeated rows. The measurements cannot isolate how much each shortcut
contributed. On the nine more repetitive inventory tasks, median TTFT
increased 0.7%. At 8K and 16K their median prefill rates fell from
11,381 and 11,251 to 11,299 and 11,155 tokens/s. The partial setup
ran first and both profiles ran once. Timing can vary across sessions.

All 27 paired timed requests matched on response digest, generated
length and MTP counters. All six salted prefix checks reproduced their
uncached responses with 0, 8,192 and 0 tokens reused per sequence.
Neither profile hit the memory limit or reported inference errors.

See `bf16_lossless_2026_12_30` in the [aggregate data](3090-nvlink.json).

### CPU compression inference parity

On December 31, the [two-process comparison](RELEASE_CHECKS.md#cpu-compression-inference-parity)
found **zero bit differences in 138,810,880 logits**. Each run used
the same QAT weights, original BF16 engrams, 27,136 MiB row budget,
[execution settings](DEPLOYMENT.md#warm-bf16-profile) and CUDA build.
The first process explicitly disabled compression. The second used
the warm BF16 default. Neither reached the 29 GiB hard memory limit.

| BF16 cache | Resident rows | Host misses | Continuation perplexity |
|---|---:|---:|---:|
| Partial | 111,149,056 | 462,856 | 5.20727437 |
| Lossless | 160,003,584 | 0 | 5.20727437 |

The host misses cover the entire test. Perplexity covers just the
last 32 tokens of each of nine 12,288-token WikiText, C4 and Python
histories. At each step both runs scored the same known continuation.
The 288 distributions matched exactly, so their pairwise KL divergence
was zero. This checks the effect of cache storage within Cordite.
The [broader quality results](#quality-and-agent-results) use separate runs and references.

Each of the 559 vectors contained 248,320 finite scores. Alongside the
288 text positions, the test compared one prefill, one MTP draft and
five verification positions, 32 steps in each of eight concurrent slots
and eight steps after a synthetic million-token prompt. That prompt
uses mostly one repeated token with sparse substitutions to exercise
the long KV path. It does not measure retrieval accuracy.

All **31 paired xhigh chat requests** matched on messages, finish
reasons, token usage and speculative counts after excluding generated
tool call IDs. The in-process API used seed 42. The two image checks
allowed 1,024 output tokens and the other cases allowed 192. The tests
also verified three client tool calls with exact arguments, the color
order in PNG and JPEG images and a salted repeat that reused 12,330
tokens. Each run generated 5,355 tokens. This compares sampled outputs
on fixed cases, with no claim about untested prompts or schedules.

See `cpu_compression_parity_2026_12_31` in the [aggregate data](3090-nvlink.json).

### Automatic launch on the combined checkpoint

The [one-command test](RELEASE_CHECKS.md#automatic-launch-check)
started the combined QAT and BF16 checkpoint on two 24 GiB RTX 3090s
with NVLink and 32 GiB of host RAM. The worker already had a 28 GiB
soft threshold, 29 GiB hard limit and no swap. No separate engram
directory or TOML file was supplied.

The launcher reported 32,034 MiB of available RAM and 24,121 MiB free
on each GPU. It selected the 27,136 MiB compressed cache, eight slots,
vision on GPU 0, sharded MTP embeddings and 8,192-row prefill. The
server reported 1,048,576 context positions and all 160,003,584 BF16
rows resident. The health endpoint was ready after **167.67 seconds**
in one launch. Filesystem caches were uncontrolled.

All five HTTP checks matched the uncompressed reference above, including
a client tool call, two images and a repeated text request. The repeat
reused 12,330 tokens. There were no engram misses, planned disk reads,
inference errors or hard memory limit events. These checks exercised
the xhigh default without specifying effort on the requests. The
alternate vision placement, reduced-memory layouts and display reserves
were tested with simulated inputs. This run used an existing worker
scope and both GPUs were idle at startup.

## GPU lookup of lossless rows

The [offline experiment](RELEASE_CHECKS.md#gpu-lookup-of-lossless-rows)
compares four ways to read the same complete BF16 cache. CPU unpack
uses the existing staged path. CPU gather copies compressed slots in
token order to both GPUs for unpacking. The two mapped paths compute
row IDs on the GPUs and read pinned RAM directly over PCIe. The fourth
path also keeps expanded BF16 rows in VRAM.

| Lookup | Fresh TTFT by pass | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill | Repeat decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU unpack | 1.134 / 1.285 s | 1.237 s | 10,048 | 256.7 | 1.229 s | 10,111 | 256.2 |
| CPU gather + GPU unpack | 1.154 / 1.265 s | 1.226 s | 10,124 | 257.7 | 1.227 s | 10,127 | 254.9 |
| GPU mapped | 1.206 / 1.263 s | 1.247 s | 9,952 | 256.7 | 1.252 s | 9,996 | 254.1 |
| GPU mapped + VRAM | 1.231 / 1.250 s | 1.246 s | 9,955 | 254.3 | 1.249 s | 9,930 | 255.5 |

**No GPU path showed a consistent speed advantage.** CPU gather with
GPU unpack had the best pooled fresh TTFT, 11 ms ahead of CPU unpack.
It won 10 of 18 fresh comparisons. The two mapped paths each won
9 of 18. CPU unpack went from fastest in the forward pass to slowest
in the reverse pass, with a 151 ms shift in its own median. Timing
drift was larger than the differences between pooled medians.

The VRAM cache served 3,066,042 of 9,762,400 lookups (31.4%) across
both timed blocks, including the inventory requests. Hits avoided a
host read and row reconstruction. Cache probes, counters and peer
writes still cost time. Neither run isolated these costs. The process
crossed the 28 GiB memory pressure threshold during the experiment
without hitting the hard limit. The counters do not establish a cause
for the timing drift.

Both RTX 3090s shared work over NVLink. The 32 GiB setup kept the
same 29 GiB process limit with swap disabled. One process loaded the
QAT checkpoint, vision and the full compressed table once. The
26.23 GiB slot array stayed pinned in all timed blocks. All three
GPU paths also kept 52 MiB of exceptions per GPU. The
[prototype](RESEARCH.md#moving-bf16-unpack-to-the-gpu) uses space
available at short context. It does not reduce the RAM requirement.

The test ran once in table order and once in reverse, resetting the
scheduler and GPU row cache per block. Each block ran nine documents
of about 12K tokens each, their nine repeats, then nine inventory
requests covering writing, code and tools at 1K, 8K and 16K. All
used xhigh, seed 42, MTP, a 192-token cap and prefix bypass. Except for
the two pass medians shown separately, the table pools both passes
for 18 samples per cell. TTFT and prefill
are medians. Decode pools tokens after the first over total decode
time. Rates are tokens/s. This measures the in-process chat handler
after warmup. Compare rows within this table separately from the
earlier HTTP run.

Each implementation matched the CPU reconstruction on 32,768 row
lookups per GPU, including 42 exception lookups. Two passes matched
all 46 full-vocabulary logit vectors bit for bit per implementation
across prefill, decode, five-token verification and eight-lane decode.
All eight blocks matched the 27 reference responses, finish reasons,
token counts and MTP counters, ignoring generated tool IDs. All 24
tool requests returned the expected client function and arguments.
These checks cover sampled inference with the same QAT weights.
The separate full-table scan exercised the CPU codec.

See `bf16_gpu_lookup_2026_12_30` in the [aggregate data](3090-nvlink.json).

## Parallel lookup during inference

**Keeping the full table in RAM helped fresh prompts. We could not
establish an additional speedup from the parallel GPU decoder or
grouping.** Compared with the installed partial cache, the grouped
path reduced median fresh TTFT from 1.684 to 1.278 seconds and raised
prefill by 32%. On repeats it took about 25 ms longer. Fresh decode
changed by less than 1%.

| Lookup | Fresh TTFT | Fresh prefill | Fresh decode | Repeat TTFT | Repeat prefill | Repeat decode |
|---|---:|---:|---:|---:|---:|---:|
| Partial cache, HTTP | 1.684 s | 7,352 | 252.9 | 1.256 s | 9,878 | 260.1 |
| CPU unpack | 1.237 s | 10,035 | 256.5 | 1.217 s | 10,195 | 255.8 |
| Serial GPU | 1.205 s | 10,327 | 255.3 | 1.210 s | 10,265 | 256.2 |
| Parallel GPU | 1.259 s | 9,869 | 253.6 | 1.272 s | 9,777 | 251.9 |
| Parallel + cache | 1.276 s | 9,715 | 255.1 | 1.280 s | 9,713 | 255.1 |
| Parallel + cache + grouping | 1.278 s | 9,714 | 255.0 | 1.281 s | 9,697 | 253.5 |

TTFT is median time to first token. Prefill is the median rate.
Decode pools generated tokens after the first across total decode
time. Rates are tokens/s. The first row is one run of the serving
binary over authenticated loopback with the partial BF16 host
cache, early prefetch, prompt staging and a dedicated NVMe. It
uses nine fresh documents of about 12K tokens and their nine
repeats. The other rows use two passes each through the in-process
chat handler with the full lossless table pinned in host memory.
All rows use the engine's reported timings. No prefix reuse, external
requests or web searches enter the comparison.

The two RTX 3090s share real intermediate results over NVLink. All
runs use the same QAT weights, BF16 engrams, xhigh, seed 42, default
sampling, MTP, eight slots, vision loaded and a 192-token output cap.
Each 27-request block also includes nine writing, code and tool cases
at 1K, 8K and 16K. The table excludes those nine cases. The GPU cache
uses 593,088 packed slots per rank and resets at each block boundary.
Both cache modes bypass it on batches smaller than 32 tokens.

The [isolated kernel savings](RESEARCH.md#grouping-duplicate-histories-before-host-reads)
are small compared with roughly 1.2 seconds of model work. Grouping
and cache hits together avoided 71.5% of bulk primary row reads,
compared with 40.6% for caching alone. These counts include
inventory prompts. They exclude smaller batches and extra accesses
for raw exceptions or spill bytes. A reduction in reads does not
directly predict the change in generation time.

Run order matters here. Median fresh TTFT for the CPU decoder changed
from 1.133 to 1.256 seconds across its two passes. The serial controls
ran before conversion because the two formats share the same memory.
The parallel modes then ran in forward and reverse order. Differences
between the pooled compressed medians are smaller than that CPU drift.
Grouping won 6 of 18 paired fresh TTFT comparisons against the same
GPU cache without grouping and 9 of 18 on repeats. It lost all 18
fresh comparisons against the CPU decoder. Across the inventory cases
its median TTFT was 790 ms versus 723 ms over HTTP and 752 ms for
the CPU decoder. These data support keeping the GPU changes experimental.

All 270 in-process responses matched the corresponding HTTP messages
after removing generated tool IDs. Prompt and completion lengths and
MTP counts matched. Finish reasons also agreed across all in-process
blocks. All 30 in-process tool requests produced the expected function
and arguments. Each of the five paths passed two sets of 46 full
logit comparisons against the CPU decoder and 32,768 BF16 lookups
per rank. The 5.52-second in-memory conversion verified all
160,003,584 rows against the serial GPU decoder. The resulting
payload was 28,375,162,368 bytes (26.43 GiB). Timing excludes startup,
conversion and the accuracy checks. These tests cover the same QAT
checkpoint at up to 16K tokens. They do not establish quality versus
the original BF16 model, concurrent throughput or long-context speed.

The [test procedure](RELEASE_CHECKS.md#full-table-parallel-lookup)
uses a 32 GiB container with a 28 GiB reclaim threshold, 29 GiB hard
limit and zero swap. The initial attempt to start the second process
in the same memory group after the HTTP trial exceeded the startup
guard's budget. It exited before loading the table. The separate
run used the same limits in a fresh group. No memory limit was raised.
See `parallel_lookup_2026_12_30` in the [aggregate data](3090-nvlink.json).

## Context and speculative decode

Measured December 29 with the [FP8 settings](DEPLOYMENT.md#measured-fp8-profile).
For each build we repeated the workload three times in the same warm
process. The [profiling run](DECODE_PROFILE.md#where-verification-time-goes)
measured target verification at widths two through five. The sampled
[context workload](RELEASE_CHECKS.md#context-and-verification-profiling)
uses a separate prompt for each of three tasks at five lengths. Writing
and code reach the 192-token cap. The client tool can stop earlier.
Each count includes thinking. The inventory filler is synthetic and
the client tool calls never reach an external service.

### Historical FP8 rates

This table previously appeared in the README. It shows the tuned side
of the paired FP8 run. Prefill and task decode are medians in tokens/s.
The [live BF16 run](#live-bf16-throughput) uses a different engram source.

| Prompt tokens | Prefill (tokens/s) | Writing | Code | Client tool | Pooled decode |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 9,479 | 227.7 | 242.7 | 331.6 | 243.2 |
| 8,192 | 10,738 | 242.1 | 227.6 | 313.0 | 241.5 |
| 16,384 | 10,488 | 229.7 | 214.7 | 296.6 | 229.5 |
| 65,536 | 9,826 | 238.6 | 225.3 | 262.7 | 235.6 |
| 261,120 | 8,831 | 209.1 | 200.2 | 219.8 | 207.4 |

### Sampled throughput with three kernel changes

We enabled `stripe_mix`, `scan_index` and `batch_select` together on
the [previously selected settings](#single-stream-decode-and-prepared-weights).
Both builds had the full FP8 engram table in RAM and 186 MiB per GPU
for hot rows. The [fixed-ID sweeps](DECODE_PROFILE.md#parallel-mixers-and-sparse-indexing)
isolate the three changes. The HTTP comparison includes the sampler,
speculation, scheduling and actual stopping behavior.

Each entry shows **previous → new decode tokens/s** with MTP enabled.
The first three columns are medians of three requests at xhigh and
seed 42 with prefix reuse disabled. The pooled column divides all
tokens after the first token of each response by total decode time
across all nine requests at the indicated length.

| Prompt tokens | Writing | Code | Client tool | Pooled | Pooled change |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 229.3 → 227.7 | 239.7 → 242.7 | 323.6 → 331.6 | 239.1 → 243.2 | +1.7% |
| 8,192 | 238.8 → 242.1 | 221.9 → 227.6 | 305.0 → 313.0 | 236.3 → 241.5 | +2.2% |
| 16,384 | 225.6 → 229.7 | 211.4 → 214.7 | 290.2 → 296.6 | 224.3 → 229.5 | +2.3% |
| 65,536 | 228.9 → 238.6 | 214.5 → 225.3 | 250.7 → 262.7 | 224.6 → 235.6 | +4.9% |
| 261,120 | 186.3 → 209.1 | 178.5 → 200.2 | 194.2 → 219.8 | 184.9 → 207.4 | +12.2% |

Decode was faster in 43 of 45 matched requests and 14 of 15 case
medians. The 1K writing median fell 0.7%. The 1K tool case produced
only 44 tokens and ranged from 287 to 333 tokens/s on the new build.
All 45 message digests, prompt and generated counts, proposal counts,
accepted counts and round counts matched. Tool IDs are request-specific
and excluded from digests. Every tool request returned the expected
function and numeric argument.

**Prefill was slower in this comparison.** The table gives median
prompt tokens/s across the nine requests at each length. Both runs
used three consecutive passes per build in the same task order.
The 8K median for each pass went from 11,622 to 11,199 to 10,749 on
the previous build and 11,646 to 10,716 to 10,585 on the new build.
The runs were sequential and performance varied over time. These
measurements cannot separate code effects from run order.

| Prompt tokens | Previous prefill | New prefill | Change |
|---:|---:|---:|---:|
| 1,024 | 9,543 | 9,479 | −0.7% |
| 8,192 | 11,199 | 10,738 | −4.1% |
| 16,384 | 10,837 | 10,488 | −3.2% |
| 65,536 | 10,047 | 9,826 | −2.2% |
| 261,120 | 8,871 | 8,831 | −0.5% |

The six-seed inventory check immediately following those passes
measured the following medians. The first request at each length is
a warmup. The new build improved decode for 17 of the 18 measured
pairs. All 21 message digests and MTP counters matched, including
warmups. Separate spatial vision and client function checks passed.

| Inventory | Previous decode | New decode | Previous prefill | New prefill |
|---|---:|---:|---:|---:|
| 1,024 | 339.95 | 345.41 | 9,668 | 9,345 |
| 8,192 | 315.44 | 323.51 | 10,981 | 10,620 |
| 16,384 | 285.05 | 293.47 | 10,521 | 10,339 |

After 66 seconds idle, repeating the same six seeds on the new build
gave 9,948 / 11,590 / 10,998 prefill tokens/s at 1K / 8K / 16K and
354.52 / 330.76 / 297.72 decode tokens/s. The 21 responses and MTP
counts matched again. This extra run illustrates variability on one
build. The paired comparison above uses the original consecutive runs
for both builds. See `context_decode_2026_12_29` in the [aggregate data](3090-nvlink.json).

### How acceptance affects the inventory workload

These measurements include speculative decoding. The rate counts
generated tokens after the first token, divided by decode time.
A proposal contributes to delivered throughput only if accepted.
For a fresh control we repeated the earlier inventory benchmark on
the same build. Each row covers six seeds with 192 generated tokens
each, excluding warmup. Acceptance pools accepted and proposed draft
tokens. The last column divides total decode time by total MTP rounds.

| Prompt | Median tokens/s | Pooled tokens/s | Acceptance | Median rounds | ms/round |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 339.95 | 340.55 | 89.6% | 41 | 13.57 |
| 8,192 | 315.44 | 301.37 | 82.7% | 42.5 | 13.78 |
| 16,384 | 285.05 | 292.79 | 81.1% | 46.5 | 14.08 |

From 8K to 16K the median fell 9.6%, but pooled throughput fell
only 2.8%. The 8K runs used 39–61 rounds each and the 16K runs used
42–51. Their totals were 276 and 278. With only six seeds a slow
outlier changes the pooled number much more than the median. These
measurements give no evidence of a fixed 16K threshold.

## Engram storage and kernel experiments

The following experiments track the steps leading up to the December 29
[FP8 context sweep](#context-and-speculative-decode). Each comparison
uses its own control. Percentage changes across sections cannot be
added together.

### Bundled FP8 engram reconstruction

On December 29 we tested the opt-in FP8 path on CPU. We compared
all **160,003,584 rows** in the QAT checkpoint with the corresponding
original BF16 rows. This is a weight reconstruction test. The earlier
Cordite generation and quality measurements used original BF16 engrams.

| Storage, decimal GB | Default BF16 | Bundled FP8 |
|---|---:|---:|
| Text trunk | 24.14 | 24.14 |
| Selected engram table | 40.96 | 20.48 |
| Text trunk plus engrams | 65.10 | 44.62 |
| Safetensors with separate BF16 source | 160.88 | 47.23 |
| Safetensors with one checkpoint | 67.71 | 47.23 |

The [single-directory export](../README.md#build-a-single-bf16-engram-checkpoint)
keeps the original BF16 row bytes and drops the redundant FP8 table.
Its 32,346 tensor payloads occupy 67,708,376,568 bytes before headers.
This saves disk space. RAM requirements for a given cache size stay
the same.

The FP8 table already ships inside the QAT checkpoint. Selecting it
removes the need for the separate 113.65 GB original checkpoint at
inference time. The smaller table can fit in a 19,532 MiB host payload,
plus about 153 MiB of cache metadata. The CPU tests used small caches
and streamed the comparison. A separate serving check below used the
full FP8 cache.

| Statistic across 20,480,458,752 elements | Result |
|---|---:|
| Relative L2 error | 2.67009% |
| Cosine similarity | 0.99964355 |
| Mean absolute error | 0.00443453 |
| Root mean square error | 0.00657984 |
| Maximum absolute error | 0.0859375 |

We paired the 128 shards by number and the rows by offset. The native
decoder multiplies E4M3FN values by the checkpoint scale
0.005126953125, then rounds to BF16. The scan read up to 8,192 rows
per chunk, rejected nonfinite values and accumulated sums in FP64.
Relative L2 is the norm of the difference divided by the norm of the
original table. Cosine similarity uses the flattened tables. Neither
metric measures model accuracy. The 2.67% figure cannot be interpreted
as a predicted percentage change in accuracy.

All finite byte values matched CPU PyTorch bit for bit at seven scales.
The two nonfinite encodings matched PyTorch's NaN classification and
the native path rejects them. We also checked 2,048 real rows, including
the first and last in every shard. All 262,144 expanded BF16 elements
matched PyTorch exactly. See the [engram checks](RELEASE_CHECKS.md#checking-the-engram-source)
and the `engram_reconstruction_2026_12_29` entry in the
[aggregate file](3090-nvlink.json).

### Full FP8 cache check

On December 29 we ran the same four synthetic Chat Completions requests
before and after switching the two-GPU server to FP8 engrams. Both
runs used a 27,136 MiB host row budget, `--warm`, zero GPU hot rows,
eight slots, vision enabled, full context, MTP and default xhigh
sampling. The FP8 cache stopped at the table size. After warmup
`/server_info` reported capacity for all 160,003,584 rows.

| Observation | Original BF16 | Bundled FP8 |
|---|---:|---:|
| Host engram hits | 40,717 | 43,104 |
| Host engram misses | 2,403 | 0 |
| Repeated prompt tokens reused | 762 / 763 | 762 / 763 |
| Median decode tokens/s across four requests | 342.64 | 355.53 |
| Median time to first token, three fresh prompts | 166.91 ms | 308.33 ms |

The three inventory prompts had 768, 769 and 763 tokens. We repeated
the third with the same private cache salt. Each response reached its
96-token limit. Both servers also generated a separate client tool call
with the expected integer argument. No tool ran. Process anonymous
resident memory fell by 7.48 GiB between snapshots. Linux can use
the freed memory for file pages.

This verifies full warmup and cache use. A host miss can be served by
the filesystem cache. It does not imply a physical disk read. The BF16
server was already serving traffic and the FP8 run started immediately
after a restart with a new build. Timings include startup effects, the
sample is small and generation can vary. The [paired engram checks](#what-changes-with-the-engram-table)
measure quality separately. The [RAM comparison](#host-ram-and-engram-speed)
measures matched serving workloads.

### Automatic GPU row cache

The [automatic mode](SERVING.md#automatic-gpu-row-cache) passed a
paired GPU test on December 29. With the 128 MiB FP8 host cache,
21 final-position buffers of 248,320 logits each matched byte for
byte between GPU caching off and on. Cases included two 1,024-token
Tensor Core chunks, eight interleaved lanes and a fresh request after
switching to long KV and back. The second pass over 2,048 tokens
recorded 32,768 GPU hits and zero row uploads. This comparison holds
engram precision fixed. It does not compare FP8 with BF16.

We then tested the HTTP server with a 512 MiB warmed FP8 host cache,
eight slots, vision, long context enabled, MTP and default xhigh
sampling. We ran the host-only server first, followed by automatic
mode on the same build. For each length we sent one initial prompt
and six repeats, bypassing prefix reuse with an empty cache salt.
The synthetic inventory prompts used 42 and 172 bins. All responses
reached the 160-token limit. Both modes also returned the correct
typed argument on a separate client function request.

| Prompt tokens | Median over six repeats | GPU cache off | Automatic | Change |
|---:|---|---:|---:|---:|
| 846 | Prefill tokens/s | 4,712 | 4,756 | +0.9% |
| 846 | Decode tokens/s | 339.38 | 346.49 | +2.1% |
| 3,312 | Prefill tokens/s | 7,538 | 7,488 | −0.7% |
| 3,312 | Decode tokens/s | 327.85 | 318.39 | −2.9% |

Automatic mode started with 670 MiB per card inside the KV pools and
96 and 992 MiB of extra allocations. Free VRAM changed during graph
capture and use. The extra allocations can shrink during a run.
Over the twelve repeats we counted 425,720 GPU hits and 6,680 uploads.
Host lookups fell from 431,888 to 6,680. Host misses increased from
1,827 to 3,809. A GPU hit skips the host LRU update. Sampled text,
speculative acceptance and row addresses can also differ between runs.
The result does not establish faster generation or fewer storage reads.
The small host budget here differs from the full FP8 warmup above.
See `automatic_hot_2026_12_29` in the [aggregate file](3090-nvlink.json)
and the [GPU verification commands](RELEASE_CHECKS.md).

### GPU lookup with the full FP8 table

On December 29 we compared the CPU directory in `hot_mib = "auto"`
with [GPU lookup](SERVING.md#gpu-lookup-for-a-full-fp8-table) in
`hot_mib = "device"`. Both used the full FP8 host table, eight
slots, vision, NVLink and Tensor Core prefill.

The [startup comparison](RELEASE_CHECKS.md) used the same loaded model
for both paths. All 248,320 logits at each of 45 positions matched the
host reference byte for byte on first use and replay. Cases covered
32 decode positions, five verification positions and eight independent
lanes. The check switched to long KV and back without generating a
full-length context.

| Median tokens/s | Host lookup | GPU lookup | Change |
|---|---:|---:|---:|
| 1,024-token fixed prefill | 10,361.3 | 10,420.7 | +0.57% |
| Teacher-forced decode | 158.28 | 158.22 | −0.04% |
| 846-token HTTP prefill | 4,846.6 | 4,875.8 | +0.60% |
| 846-token HTTP decode | 351.65 | 344.52 | −2.03% |
| 3,312-token HTTP prefill | 7,811.5 | 7,844.9 | +0.43% |
| 3,312-token HTTP decode | 317.79 | 319.76 | +0.62% |

The HTTP runs used the previous and new builds, in that order, on
opposite sides of a restart. They used the same inventory prompts as
the 512 MiB experiment, with one initial request and six measured
repeats per length, an empty cache salt, xhigh sampling, MTP and
160 output tokens. These runs include normal sampling variation and
GPU cache resizing. The fixed-token test bypasses sampling. Neither
test establishes a general speedup.

After graph and image use, the packed cache settled at **17,508,000
slots** in 2,204 MiB across both cards, including tags. The earlier
2,300 MiB BF16 cache held 9,420,800 slots with host tags. These figures
measure capacity. Both runs kept the full FP8 table in RAM.
See `device_lookup_2026_12_29` in the
[aggregate data](3090-nvlink.json) for individual HTTP results.

### Prefill by prompt length with GPU lookup

The 10,421 tokens/s startup measurement above times a single 1,024-row
forward pass. To compare with earlier HTTP results, we also ran the
historical synthetic inputs on the same live GPU-lookup build on
December 29. Each rate below uses server time to first token. All
251,904 input tokens went through Tensor Core prefill with BF16 KV,
zero prefix reuse, zero host row misses and zero request errors.

| Input tokens | Graph widths | Warm tokens/s | Earlier HTTP reference |
|---:|---|---:|---:|
| 1,024 | 1 × 1,024 | 10,341 | — |
| 8,192 | 1 × 8,192 | 11,774 | [11,457](RESEARCH.md#rechecking-the-same-histories-after-arithmetic-changes) |
| 16,384 | 2 × 8,192 | 11,227 | [11,069](RESEARCH.md#http-throughput-and-validation) |

The 1K and 8K cases used ID `1000 + (7919 * i + 1) % 30001` at
position `i`. We divided length by median time over five requests
after one warmup, requesting 64 output tokens. At 16K we used the
three [prefill fixtures](../tests/prefill.py) with 16 output tokens,
pooling 49,152 input tokens per round and taking the median of three
warm rounds. All used temperature 1, top-k 20, top-p 0.95, seed 42,
EOS ignored and an empty cache salt. Output IDs repeated exactly
within each fixture. Individual server times in seconds are under
`prefill_lengths_2026_12_29` in the [aggregate data](3090-nvlink.json).

The historical HTTP runs used different builds, a 512 MiB host cache
and no GPU row cache. The live run used a fully warmed FP8 table.
These references give context for each length. The paired 1K startup
measurement above better isolates the effect of moving lookup to the GPU.

### Single-stream decode and prepared weights

On December 29 we compared two builds on the same NVLink pair, first
the earlier device-lookup server and then an isolated candidate. Both
used eight slots, vision, MTP, full-context support, Tensor Core prefill
and a fully warmed FP8 engram table. The candidate enabled
[`group_verify`, `shard_draft`, `prepare_prefill` and `pool_only`](SERVING.md#optional-execution-settings).
It kept the usual shortlist copy. No sampling or precision changes.

| Prompt tokens | Earlier decode | Candidate decode | Change | Earlier prefill | Candidate prefill |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 330.04 | 345.17 | +4.58% | 10,008 | 10,085 |
| 8,192 | 303.20 | 324.01 | +6.86% | 11,519 | 11,771 |
| 16,384 | 283.76 | 287.20 | +1.21% | 11,363 | 11,459 |

Rates are medians in tokens/s for the [inventory workload](RELEASE_CHECKS.md#single-stream-execution-check).
At each length one warmup preceded six seeds, 42 through 47. Each
request generated 192 tokens using xhigh and the default thinking
sampler. Prefix lookup was bypassed. Decode excludes the first token.
Prefill uses server time to first token. All 21 pairs including warmups
matched the complete response message digest, proposal counts, accepted
counts and round counts. The candidate decoded faster on 6/6, 6/6 and
4/6 measured pairs respectively. Median within-pair gains were 4.63%,
3.71% and 1.88%. Changes in the table compare medians across seeds.
The launches were sequential and the sample is small, particularly
for the 16K result.

The candidate used 186 MiB per GPU for 2,955,072 packed hot rows in
total. The earlier build had 17,508,000 slots. Prepared weights used
484 MiB per card from the same pool. Removing the extra allocation
released 864 MiB on the second GPU relative to the original profile.
Free memory during the candidate run measured 467 and 1,360 MiB.
The RAM table remained resident. A separate repeat reused 921 of 922
prompt tokens. A two-color image and a typed client tool call passed.

#### Isolating speculative work

The [fixed-history run](../tests/decode_profile.cpp) uses the same
candidate executable with different execution settings, a 512 MiB
host row cache and no GPU rows. Each timed round launches four
draft proposals and one five-position verification. All successors
are fixed. Results are mean milliseconds per round over 32 rounds
after ten settling rounds. Lower is faster.

| Variant | 1K | 8K | 16K |
|---|---:|---:|---:|
| Warm control | 13.315 | 14.118 | 14.012 |
| Group repeated experts | 12.867 | 13.472 | 13.561 |
| Shard draft embeddings | 13.280 | 13.897 | 13.989 |
| Direct mapped shortlists | 14.196 | 14.758 | 14.857 |
| Prepare prefill weights | 13.380 | 14.009 | 14.257 |
| All four options | 13.699 | 14.316 | 14.442 |
| Restored control | 13.470 | 14.079 | 14.146 |

Relative to the mean of the two warm controls at each length, the
median reduction across lengths was 3.92% for grouped experts and
0.84% for sharded embeddings. Direct host writes increased latency
by 5.52%. The full combination regressed by 2.29%. This motivated
keeping direct writes off. The isolated prefill option changes prefill
work only. The HTTP test measures the combined serving configuration.

An instrumented pass measured about 2.29 ms per round in the rank-zero
vocabulary projections at all three lengths. The difference between
the synchronous host calls and the CUDA event intervals was 71–83 µs
per round, including input preparation and launch overhead. These
measurements exclude host sampling. We kept the synchronization before
each sampling decision.

Each variant and the restored control matched the cold reference on
100 complete 248,320-score FP32 vectors and 96 shortlists, byte for
byte. This includes both KV layouts and all four draft depths.
Startup also compared 45 full vectors across the automatic and mapped
lookup paths. These fixtures test equivalence to the engine's existing
arithmetic. They do not establish equivalence to a BF16 checkpoint or
measure general task accuracy. Individual rates and round timings are
under `solo_execution_2026_12_29` in the [aggregate data](3090-nvlink.json).

## Earlier concurrency and capacity tests

The following studies used earlier builds. The original December 27
HTTP records are under `mixed`, `stream` and `million` in the
[aggregate data](3090-nvlink.json). See `million_comparison` and
`sparse_retest` for later attention experiments. Older counter names
remain in the data. Current exports use the `cordite_` prefix.

## Shared context under load

Measured 2026-12-28 on dual RTX 3090s with NVLink. One private HTTP
server used eight slots, Tensor Core prefill, vision loaded, long KV
enabled, 26.5 GiB of warmed original BF16 engrams and no GPU row cache.
Startup took 115.40 seconds. Each client sent a distinct repeated token
ID, disabled prompt reuse and requested 32 greedy tokens with EOS
ignored. Times run from concurrent submission through the last response
and exclude startup. Repeated IDs hit the engram cache readily. This is
a capacity test. Natural documents have different cache hit rates.

| Input per request | Aggregate input | Wall time | Pauses | GPU moves | Replayed tokens |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 800,000 | 93.85 s | 0 | 0 | 8,192 |
| 131,068 | 1,048,544 | 142.31 s | 1 | 6 | 139,264 |

All eight were active together in E5M2. Each returned 32 output IDs.
The first 8,192 tokens of repeated work came from the initial tier
switch. In the second case four outputs per stream filled all 1,048,576
positions. Seven streams finished, then the paused one reconstructed
131,072 positions and produced its remaining 28 outputs. Both trials
returned to BF16 at idle. In separate admission checks, eight 150K
prompts produced six running and two waiting. Those jobs were cancelled
before completion.

The guarded test scope peaked at 28,406 MiB of sampled anonymous,
kernel and shared memory combined. File pages also count toward
the limits. The 28 GiB soft threshold triggered reclaim. There were
zero hard-limit events, OOMs or OOM kills with a 29 GiB hard cap
and swap disabled. Minimum sampled free VRAM was 471 and 1,364 MiB.
Peak sampled temperatures were 63 and 79 °C. These observations
do not guarantee headroom for every mix of uploads and long outputs.

[Reproduce the workloads](RELEASE_CHECKS.md#scheduler-pressure-tests)
or review [how the scheduler works](ARCHITECTURE.md#queueing-and-reuse).

## Independent decode graphs

The server now handles six or seven ready requests in a single replay.
Previously these took separate graphs of four plus two or three.
An eight-row projection now shares each BF16 weight load across four
tokens. Independent requests also submit CPU engram misses together,
including duplicate rows, while keeping separate token histories.

This paired comparison used the saved executable and the new build
in that order on the same two RTX 3090s. Rates are **aggregate tokens/s**.
The common rate pools simultaneous decode time. Wall rate is the
median of three bursts from first send through the final response,
including prompt processing. Both runs used 512 MiB of host rows,
no startup fill, no GPU row cache, vision and the full long KV
allocation. This smaller cache is a test setting.

| Clients | Common before | Common after | Change | Wall before | Wall after |
|---:|---:|---:|---:|---:|---:|
| 1 | 231.1 | 241.5 | +4.5% | 221.2 | 232.4 |
| 6 | 359.7 | 525.0 | +46.0% | 335.6 | 481.3 |
| 7 | 409.1 | 552.0 | +34.9% | 383.8 | 503.9 |
| 8 | 557.0 | 596.3 | +7.1% | 510.0 | 543.7 |

The [decode_widths workload](RELEASE_CHECKS.md#independent-decode-widths)
uses 256 tokens per client with fixed seeds and alternating writing
and code prompts. All 21 concurrent 96-token controls in each build
matched isolated generation. Both builds produced the same isolated
control IDs. Separate launches can differ in file cache residency and
temperature. With just three trials and unchanged solo scheduling,
treat the single-stream delta as a regression check. In the
eight-client test, the p95 gap between stream
updates fell from 16.06 to 14.06 ms. The worst gap rose from 82.35
to 87.73 ms. Minimum sampled free VRAM fell by 24 MiB per card to
533 and 1,426 MiB in the new run. Other workloads may need more memory.

A third launch ran the packaged test on the same updated executable
after the 24 GiB stress run. It matched all 21 controls again but
returned 167, 422, 493 and 513 common tokens/s at 1, 6, 7 and 8 clients.
Wall rates were 174, 390, 495 and 480 tokens/s. This run took 98 s to
start compared with 16 and 10 s for the paired comparison. A CPU
build overlapped startup on the third launch. File cache contents and
background activity were uncontrolled. The variation across launches
exceeded the paired eight-way gain. These measurements do not
establish a reliable 7% improvement on every launch.

See the [kernel and MTP experiments](RESEARCH.md#target-batching-and-eight-lane-speculative-verification--2026-12-27)
and the `decode_tuning` entries in the [aggregate data](3090-nvlink.json).
The five-width sweep below predates the new graphs.

## Concurrency on two RTX 3090s with NVLink

For the current compressed BF16 configuration see [one through eight
clients](#when-does-mtp-switch-off). This earlier test also checked
what happens when ten clients compete for eight slots.

The earlier native server ran with eight slots, vision, MTP, Tensor Core
prefill and the full long KV allocation. The host cache held 24 GiB
of original BF16 row payload. We filled it at startup and left the
GPU row cache off for host lookahead. Startup including model load
took 107.61 seconds. The harness used authenticated loopback HTTP
and recorded timing and counters only.

Each width ran four times, alternating the sweep direction. The 100
streams generated 25,600 tokens. They mixed code and writing with fresh
KV, 256 generated tokens each, normal speculative rejection, fixed seeds
and forced lengths. All clients in a burst start together. The aggregate
column measures wall time through the last completion. The per-client
column uses the median of individual rates. Both include prefill.
TTFT is observed time to first token. The final column is the p95
interval between stream updates with new tokens.

| Clients | Aggregate tokens/s | Per client tokens/s | Median TTFT | p95 TTFT | p95 gap |
|---:|---:|---:|---:|---:|---:|
| 1 | 235.4 | 235.4 | 66 ms | 75 ms | 13.35 ms |
| 2 | 222.6 | 122.5 | 116 ms | 181 ms | 20.05 ms |
| 4 | 373.0 | 94.6 | 262 ms | 353 ms | 10.45 ms |
| 8 | 495.8 | 62.5 | 479 ms | 560 ms | 16.15 ms |
| 10 | 344.1 | 57.6 | 540 ms | 4,419 ms | 16.16 ms |

Two concurrent jobs can take turns verifying drafts. At wider batch
sizes the scheduler can share a target-only decode pass. Eight yielded
the highest aggregate throughput on this mix. Ten arrivals left two
clients waiting for a slot. The slowest ten-way caller averaged 33.1
tokens/s. Prompt mix, acceptance and output lengths matter. The sweep
does not isolate a causal effect of MTP depth. With only four single
requests and eight two-way requests the corresponding p95s are maxima.

## Eight streams compared with SGLang

These are historical matched runs. The [December 31 eight-client
results](#eight-clients-on-the-live-bf16-service) used the newer
compressed BF16 configuration. We did not rerun SGLang in that session.

See the [eight-way GPU profile](DECODE_PROFILE.md) for the matched HTTP runs,
per-kernel timings and the cost of verifying 24 rows with MTP=2.

On two RTX 3090s with NVLink, the native server fell behind the previous
SGLang deployment during simultaneous decode. Matching the timing window
did not close the gap. All rates below are **aggregate tokens/s** across
eight streams. Each cell shows **simultaneous decode / end-to-end**.

| Engine and storage | Writing | Mixed | Code |
|---|---:|---:|---:|
| SGLang, FP8 engrams and FP8 KV | 919.6 / 837.7 | 1,043.6 / 866.2 | 1,226.9 / 1,090.3 |
| SGLang, BF16 engrams and short BF16 KV | 666.7 / 621.8 | 821.7 / 709.4 | 1,045.4 / 974.2 |
| Earlier native, BF16 engrams and short BF16 KV | 459.3 / 438.2 | 464.2 / 440.2 | 461.1 / 435.3 |
| Native before grouping, BF16 engrams and short BF16 KV | 594.1 / 560.0 | 591.4 / 555.5 | 564.8 / 527.6 |
| Native grouped, BF16 engrams and short BF16 KV | **592.9 / 559.1** | **619.4 / 580.1** | **630.6 / 585.1** |

All native rows used the original dual-3090 workload on private
servers with a warmed 24 GiB BF16 host row payload, GPU
rows off, vision, long KV and eight slots. All eight lanes ran, with
zero scheduler errors or hard memory-limit events. Each launch measured 27,648
output tokens. The 16 prompt strings were each primed with 96 generated
tokens. Each timed burst then used a fresh salt per request, the same
384-token budget and sampling settings as the earlier runs, and no fixed
seed. Three bursts were pooled for each group. Code reached 78.8
tokens/s per stream during common decode.

Grouping changed the measured common rates by −0.2% for writing, +4.7%
for mixed and +11.6% for code versus the preceding native launch. The
three code bursts measured 633, 632 and 627 tokens/s, compared with 591,
565 and 540 before grouping. These differences include storage state,
output sampling and temperature. The smaller [512 MiB comparison](DECODE_PROFILE.md#serving-results-and-profile)
used fixed seeds and found a 3.7% code improvement.

The grouped server reached readiness in 158.67 s including startup
fill. Peak sampled anonymous memory was 25,503 MiB. The test crossed
its soft memory threshold during the run, with no hard-limit or OOM
events. The minimum sampled free VRAM was 533 and 1,426 MiB. See
`decode_tuning.grouped_warm`, `decode_tuning.warm` and
`decode_tuning.grouped_512_mib` in the [aggregate data](3090-nvlink.json)
for per-burst measurements.

The SGLang rows are historical measurements on the same GPU pair.
The FP8 run used a pinned table. The closer BF16 comparison used 16 GiB
of CPU rows and a 256K BF16 KV budget backed by FP8. SGLang used a
different warmup sequence. Storage cache state, sampling and build
differences limit attribution. These were separate launches.

SGLang kept two speculative steps at eight requests. The native
scheduler performs a target-only pass for a batch of eight. A previous
SGLang comparison with pinned FP8 rows measured 777.2 code tokens/s
with speculation disabled at startup and 1,205.9 with the concurrent
two-step policy. We tested both one- and two-step
batched verification in a [private prototype](RESEARCH.md#target-batching-and-eight-lane-speculative-verification--2026-12-27).
The small change in code wall rate did not justify the writing slowdown.

The standalone [eight_stream test](RELEASE_CHECKS.md#eight-stream-comparison-with-sglang)
uses the same workload and timing rules. An earlier launch with a
512 MiB host row cache and no startup fill measured 474.0 writing,
504.0 mixed and 530.8 code tokens/s during simultaneous decode.
The two runs had different storage and temperature histories and
sampled different continuations. See `eight_stream` in the
[aggregate data](3090-nvlink.json) for individual bursts. The
`compare` run used the original client and `verify` used the standalone
runner. Both exercised the native server.

## Interactive stalls

During three 384-token writing streams we submitted a fresh 16,384-token
prompt after the first 16 generated tokens. The 16K request used warm
engram rows and no reusable prefix. The control prefill took 4.626 s on
first use and reached 10,610 tokens/s on warm replay.

| Trial | Largest gap alone | Largest gap with prefill | Writing time alone | Writing time with prefill |
|---:|---:|---:|---:|---:|
| 1 | 18.9 ms | 794.6 ms | 2.145 s | 3.656 s |
| 2 | 18.3 ms | 794.9 ms | 2.084 s | 3.804 s |
| 3 | 16.8 ms | 794.3 ms | 2.057 s | 3.708 s |

The scheduler can advance decoders between prefill chunks. An 8,192-row
graph can delay an active stream by about 0.8 seconds on this machine.
A cold fetch or several prefilling slots could delay it further.
For interactive use avoid scheduling bulk ingestion during latency-sensitive
conversations. A slot limit alone does not guarantee a bound on pauses.

## Correctness under load

The updated build ran another 18 bursts after the warmed eight-stream
timing. All **11,904 checked tokens** matched the isolated controls
with speculative rejection off. The 132 jobs included four visual
requests and four cancellations. The server reused 6,088 prefix tokens.
The scheduler reported zero errors and zero active jobs. Over the
entire launch, five-second samples showed at least 505 and 1,398 MiB
free on the two cards, peak temperatures of 62 and 75 °C and up to
25,790 MiB of anonymous memory for the guarded scope. The 28 GiB
soft threshold triggered reclaim. The 29 GiB hard limit, OOM and
OOM-kill counters stayed at zero. This short run cannot exclude
transient spikes or establish long-term stability.

### Earlier stress and client checks

The 77.09-second stress test completed 32 bursts containing 232 jobs.
The scheduler reached a real batch width of eight, processed seven visual
requests and cancelled six in-flight streams. All **21,024 checked text
tokens** matched isolated outputs, including seeded cases with penalties
and wider top-k. This comparison disables speculative rejection to keep
the random draws aligned. The server restored 8,416 prefix tokens, with
zero cross-salt hits in the isolation tests. The scheduler reported zero
errors and zero remaining active jobs. This is a short stress test.
It does not establish multi-day reliability.

OpenAI SDK 2.8.0 and Anthropic SDK 2.23.0 passed streamed and non-streamed
text checks, synthetic function arguments and tool-result replay.
JPEG, PNG and WebP left/right color checks passed. No real search or
tool execution occurred. Specific UI integrations were not exercised.

The server's sampled RSS went from 26,055 to 26,085 MiB across stress
bursts. The guarded scope including the test client peaked at 25,935
MiB of sampled anonymous memory. Sampled GPU free memory fell to 507
and 1,400 MiB. Peak observed GPU temperatures were 64 and 75 °C.
The 28 GiB soft threshold triggered reclaim. The 29 GiB hard limit and
OOM counters stayed at zero. Five-second sampling can miss spikes.

~~~sh
# Reserved idle window only.
scripts/guarded.sh python3 -u tests/release.py scaling interference stress clients \
    --seconds 75 --cache-mib 24576 --warm --hot-mib 0
~~~

## Automatic prefix reuse

These follow-up measurements use Tensor Core prefill, eight slots,
vision, MTP, long KV enabled, 512 MiB of CPU rows and no GPU row
cache. Tests used authenticated loopback requests with synthetic token
IDs. **Server TTFT** includes prefix matching, state restore, any draft
repair, prefill of remaining tokens and first-token sampling. It excludes
the client's request encoding and transport.

The first table uses the same `prefix_timing` workload as the earlier
24 GiB profile below. Each cell is a single observation. Both tests
disabled speculative rejection and compared 32 generated tokens against
two fresh controls. The initial prompt had 16,384 tokens.

| Follow-up request | Previous TTFT | New TTFT | Tokens reused now | New fresh TTFT |
|---|---:|---:|---:|---:|
| Exact repeat | 773.36 ms | 1.95 ms | 16,384 | 1,523.98 ms |
| Append one token | 790.40 ms | 15.15 ms | 16,384 | 1,543.62 ms |
| Replace token at offset 12,000 | 794.40 ms | 795.81 ms | 8,192 | 1,539.91 ms |

A separate series used ordinary speculative rejection, 32 sampled tokens
and no client salt. Five timed repeats per length gave these medians.

| Prompt length | Tokens reused | Server TTFT |
|---:|---:|---:|
| 16,383 | 16,382 | 7.58 ms |
| 16,384 | 16,384 | 1.87 ms |
| 16,385 | 16,384 | 7.62 ms |
| 16,400 | 16,399 | 7.81 ms |
| 16,512 | 16,512 | 1.85 ms |

For a continuation 16 tokens beyond a 16,384-token base, grouping
the small scalar remainder cut one timing from 65.96 to 39.96 ms.
Exact repeats can now run the output head on saved hidden states.
On an append the draft index and KV for the final group need repair.
A late edit still needs the preceding compatible checkpoint and a full
replay of the affected suffix. Tier switches and eviction can erase
all previous work.

The regression cases checked 2,944 generated tokens on 12 prompt
lengths and four series of extensions and edits. The 12 fresh
controls also matched the previous binary's seeded outputs. A separate
GPU test compared 64 full-vocabulary FP32 vectors bit-for-bit, covering
target and draft outputs in both KV layouts. These checks do not
guarantee identical scores for every input or deployment.

### Cost on a fresh prefix

On the final build, six alternating pairs measured **10,747.5 tokens/s
bypassing reuse** and **10,725 saving a new prefix** at the median.
The observed 0.21% difference was smaller than the spread of the
samples. Seven exact automatic repeats in this one-token greedy test
took 1.55 ms at the server and **5.95 ms client wall time** at the
median including serialization of 16,384 input IDs and loopback HTTP.
See [the procedure](RELEASE_CHECKS.md#terminal-checkpoint-verification)
and [individual measurements](3090-nvlink.json) under `prefix_tests`.

In separate launches on the same first 16K fixture, five fresh-prefix
runs measured 11,304 tokens/s on the previous binary and 10,928 on
the final binary with saving enabled. This 3.3% difference includes
run-to-run variation. Rates declined over the course of the final
trial. The alternating test isolates saving on the current executable.
It cannot rule out a change to baseline performance between builds.

The final 31.45-second stress check included 106 requests, three
cancellations and three image requests. The scheduler reached batch
width eight. All 9,600 checked tokens matched isolated controls with
speculative rejection off. The scheduler reported zero errors. The
full validation run recorded at least 465 and 1,358 MiB of sampled
free GPU memory with no hard-limit or OOM events.

## First visible answer and prefix reuse

On a second 24 GiB run the warmed server took 152.06 seconds to
start. The first test used four tiny factual or arithmetic questions
per effort, greedy sampling, streamed Chat and a 2,048-token budget.
These are medians. First token uses the server clock. First answer
measures client time until the first non-whitespace content.

| Reasoning | First token | First answer | Generated tokens |
|---|---:|---:|---:|
| Off | 75.5 ms | 76.4 ms | 2.5 |
| Low | 66.3 ms | 117.6 ms | 12.5 |
| High | 67.9 ms | 155.9 ms | 25.5 |
| Extra high | 73.9 ms | 161.7 ms | 27 |

All 16 answered correctly with zero truncations or visible think tags.
All 12 reasoning-enabled requests emitted a separate reasoning delta.
Long agent histories and reasoning-heavy prompts can behave differently.

### Historical checkpoint behavior

Before terminal replay we warmed a 16,384-token synthetic prefix and requested 32
seeded tokens per case. Each row is one timing pair. The server
restored one full 8,192-token checkpoint on each same-salt request.
For each case the generated IDs matched both fresh controls. The
test disabled speculative rejection to compare the same random draws.

| Request | Restored tokens | First token with reuse | Fresh salt |
|---|---:|---:|---:|
| Identical | 8,192 | 773 ms | 1,498 ms |
| Append one token | 8,192 | 790 ms | 1,527 ms |
| Replace token at offset 12,000 | 8,192 | 794 ms | 1,537 ms |

This earlier build required a nonempty salt. See the
[current settings](SERVING.md#automatic-prefix-caching) for automatic
reuse on trusted deployments.

### Exact repeats around the 16K boundary

A separate loopback probe used a 512 MiB host cache without startup
fill, GPU rows off, the same synthetic IDs as `prefix_timing` extended
to the desired length, greedy sampling and one output token. We primed
with 16,385 tokens in a separate namespace. Each length started with
its own fresh salt, then one untimed repeat and five timed repeats
of **that same length** with that salt. All repeated IDs matched the
corresponding fresh output. Times below are medians in milliseconds.
Client time includes serializing the input IDs and reading the reply.

| Prompt | Reused | Recomputed | Server TTFT | Client wall |
|---:|---:|---:|---:|---:|
| 16,383 | 16,352 | 31 | 82.15 | 86.82 |
| 16,384 | 8,192 | 8,192 | 753.95 | 758.90 |
| 16,385 | 16,384 | 1 | 7.29 | 11.89 |
| 16,400 | 16,384 | 16 | 63.45 | 68.15 |
| 16,512 | 16,384 | 128 | 34.17 | 38.63 |

This older implementation skipped the last graph when saving
recurrent checkpoints. At exactly 16,384, that leaves only the midpoint. At
16,385, both wide graphs are interior. Small tails below 64 tokens
use a different execution path, so fewer remaining tokens can still
take longer. TTFT includes restoration and generation of the first
token. This probe does not isolate the device copy. Appending to
an earlier 16,384-token prompt cannot retroactively create its missing
checkpoint.

## Sustained single-stream decode

### Adaptive drafts on warm BF16

On December 31 the [warm BF16 server](#live-bf16-throughput) ran the
[original sustained workload](RELEASE_CHECKS.md#sustained-decode-with-adaptive-drafts)
after the concurrency sweep. Each of three passes used eight writing
and eight programming prompts, one at a time. This produced 98,304
forced tokens across 48 streams, plus a 96-token warmup. Each stream started
with a fresh salt. We used raw completions at temperature 1, top-p
0.95 and top-k 20, without a fixed seed. Each rate pools sustained
decode after the first 128 tokens and any overlapping stream update.
The gap columns use all updates that increased the token count.
The server counted 49 completions, 98,351 tokens after the first
token of each request and no cache hits. See
`adaptive_sustained_2026_12_31` in the [archive](3090-nvlink.json).

| Pass | Writing tokens/s | Code tokens/s | Median TTFT writing / code | p95 gap writing / code |
|---|---:|---:|---:|---:|
| 1 | 229.16 | 348.59 | 45 / 49 ms | 10.25 / 11.35 ms |
| 2 | 233.36 | 342.62 | 45 / 49 ms | 10.30 / 11.39 ms |
| 3 | 240.75 | 355.62 | 45 / 49 ms | 10.42 / 11.34 ms |
| Median rate | **233.36** | **348.59** | | |

All three passes cleared the original targets of 200 tokens/s for writing
and 300 for code.
The benchmark forces generation even after a stop token. Use
[chat completion timing](../README.md#how-long-does-an-answer-take)
to see how long an answer takes with ordinary stopping.

### Earlier sustained results

The earlier run used the same workload on a different build and
cache configuration. Changes in sampling, cache and execution paths
prevent attributing the difference to adaptive coverage alone.

| Pass | Writing tokens/s | Code tokens/s | Median TTFT writing / code | p95 gap writing / code |
|---|---:|---:|---:|---:|
| 1 | 194.28 | 292.04 | 71 / 68 ms | 12.84 / 13.99 ms |
| 2 | 202.79 | 291.64 | 71 / 61 ms | 12.47 / 13.99 ms |
| 3 | 206.81 | 289.98 | 71 / 61 ms | 12.41 / 14.03 ms |
| Median rate | **202.79** | **291.64** | | |

The writing median cleared 200 tokens/s. Code missed 300 by 2.8%.
The combined check returned exit status 2. This is a speed check.
Forced generation can continue after EOS, and the harness does not
compile the generated code or judge the stories. Sampled GPU free
memory stayed at or above 541 and 1,434 MiB, with peaks of 63 and
78 °C. The scope reached 25,776 MiB of sampled anonymous memory.
Reclaim occurred at the soft threshold. No hard-limit or OOM events
were observed.

~~~sh
scripts/guarded.sh python3 -u tests/release.py chat_timing prefix_timing throughput \
    --cache-mib 24576 --warm --hot-mib 0
~~~

## Million-token comparison

Private loopback runs on 2026-12-27 used exactly the same one
million input IDs and 128 greedy output tokens with EOS ignored.
SGLang ran first, followed by the native grouped build and later
the new native selector with split query scoring. All runs used
the same QAT weights, original BF16 engram rows, 512 MiB of unfilled
host row capacity, no GPU row cache, eight configured slots, vision,
MTP and the long E5M2 KV configuration on two 3090s with NVLink.
The SGLang launcher used adaptive speculation and 1,280-token prefill
chunks. All reported **zero cached prompt tokens** and retrieved
the requested first word correctly at offset 499,989.

| One request | SGLang fork | Native before | Native split + exact | Native repeat |
|---|---:|---:|---:|---:|
| Time to first token | 153.46 s | 320.47 s | 148.04 s | 151.39 s |
| Input tokens/s to first token | 6,516 | 3,120 | 6,755 | 6,606 |
| Decode tokens/s after first token | 257.9 | 113.4 | 159.2 | 158.1 |
| Time through last token | 153.96 s | 321.59 s | 148.84 s | 152.19 s |
| Startup excluded from timing | 91.1 s | 23.2 s | 11.4 s | 14.0 s |
| Sampled scope peak anonymous RAM | 7,162 MiB | 783 MiB | 784 MiB | 787 MiB |
| Minimum sampled GPU memory free | 524 / 523 MiB | 527 / 1,420 MiB | 527 / 1,420 MiB | 527 / 1,420 MiB |
| Peak sampled GPU temperature | 63 / 76 °C | 63 / 78 °C | 63 / 76 °C | 64 / 79 °C |

Native reached the first token **169–172 seconds sooner** than before
and 2.1–5.4 seconds sooner than the SGLang control. Input throughput
increased 2.12–2.16×. The new server reported 147.87 and 151.24 seconds
internally. The lead over SGLang is small relative to run variation.
The [reproduction client](RELEASE_CHECKS.md#matched-million-token-comparison)
starts its clock just before sending the already serialized body. It
uses cumulative token counts and stops at the last token-bearing event.
All streams sent one token in the first event. The remaining 127
tokens took 0.49, 1.12, 0.80 and 0.80 s respectively. SGLang reported an
average 4.74 emitted tokens per speculative round. The short, repetitive
completion is a poor proxy for sustained creative writing or coding.

The fixture uses a single repeated filler token and one lookup among
distractors. This favors engram reuse. The measurement isolates a
length where the [short prompt results](#prefill-and-accuracy) no
longer predict relative performance. We timed two separate launches of
the new native build and one each of the other builds. No hard memory-limit or OOM events occurred. The preceding
attempt with 1,048,544 input and 32 output tokens exceeded SGLang's
budget by five reserved speculative slots. It never entered prefill.
The separate native full-window measurement below retains those sizes.

### Sparse attention selection

At a million positions, each attention query can consider 250,000
completed four-token blocks and retain 512. The [previous native selector](../src/tensor/sparse.cuh)
used stable FP32 radix sorts of 4,096 entries, carrying 512 winners into
each next tile. The last query needed 70 sorts. The local SGLang fork's
fast top-512 JIT kernel first builds a histogram of the high byte of
FP16-converted scores. It stores up to 4,096 candidates from the
cutoff bucket for refinement with FP32 keys. This is a consequential
difference when many scores are close together.

An isolated GPU test timed 256 rows of FP32 scores with stride 262,144
at each length. The same shuffled row was replicated across the batch.
For 250,000 candidates, let `u` be a permutation of integers from 0 to
249,999 divided by 250,000. We timed five sets of eight launches after
four warmups and report median CUDA event times per launch.

| Scores | Previous native | New exact native | SGLang fast top-k | Mean true top-512 members retained by SGLang |
|---|---:|---:|---:|---:|
| Exponential tail, −log(1 − u) | 3.80 ms | 1.38 ms | 0.82 ms | 512 |
| Uniform, u | 3.79 ms | 1.72 ms | 0.91 ms | 127.5 |
| Constant, all equal | 3.42 ms | 1.45 ms | 0.88 ms | Any 512 are valid |

The first two cases had distinct scores at the cutoff. The respective
cutoff buckets contained 392 and 31,250 candidates. Native matched the
reference IDs and ordering in both cases and selected the first 512
on ties. SGLang does not promise a particular output order. The uniform
case lost actual winners even after ignoring order. These are synthetic
kernel inputs. We did not measure the frequency of oversized buckets
on real prompts or establish that the full-window run dropped a winner.

The [new selector](../src/select.cuh) handles both decode and Tensor Core
prefill with pool capacities above 20,480. It counts the top 11 bits of
nonnegative FP32 values and refines the cutoff by 10 bits per pass until
at most 1,024 candidates remain or every bit has been examined. A large
exact tie uses a prefix scan to retain the earliest IDs. The final sort
includes the reverse block ID so that arrival order cannot break ties.
The isolated kernel matched the reference for all 27 length/distribution
pairs. The [device tests](../tests/device.cu) cover both workspace layouts
on both GPUs, including 511 strict winners and a large tie for last place.

### Splitting sparse prefill over NVLink

Each warp now shares a tile of 16 compressed keys across 32 queries,
up from four. On one GPU, 256 queries at one million positions took
2.48 ms versus 5.97 ms for scoring alone. At 500K the times were
1.21 and 2.91 ms. The full FP32 score arrays matched in the sweep.
These microbenchmarks exclude the selector and communication.

The [prefill graph](../src/tensor/plan.cuh) gives each GPU half the queries.
Both retain their compressed keys and exchange the 512 ordered IDs per
sparse query, 2 KiB, before computing attention on local heads. The
score buffers remain bounded at 256 MiB per rank. The decode graph uses
the same exact histogram but keeps its own scoring path. A paired
65,600-token synthetic replay with nonzero KV offset matched all
248,320 logits at 9 BF16 and 65 E5M2 chunk boundaries byte for byte.
A second fixture with 32,832 input tokens and 32 forced decode steps
matched at 38 prefill boundaries and all 64 decode steps across the
two KV modes. All 176 compared vectors were finite. These checks
compare native versions on specific inputs. They cannot establish
parity with a different engine or checkpoint.

### Shorter requests after the sparse changes

We ran the [same HTTP prefill test](../tests/prefill.py) on the two
binaries in sequence with 512 MiB of initially empty host row cache,
no hot GPU rows, vision, MTP and BF16 KV. All prompts had fresh prefix
state except the explicit reuse checks. Rates are tokens per second.

| 16,384 input tokens | Previous | New |
|---|---:|---:|
| First pass across three varied inputs | 7,593 | 4,684 |
| First pass on fresh processes in a second trial | 9,554 | 10,080 |
| Median of three repeat passes | 10,525 | 10,920 |
| Writing decode, 384 output tokens | 197.8 | 201.0 |
| Python decode, 384 output tokens | 257.2 | 260.9 |

Each prefill pass pools three different 16K inputs. The repeat median
rose 3.8%. The first pass fell 38% in the original pair and rose 5.5%
in a fresh-process retest. First passes include graph setup and row
misses. Only the second pair recorded process storage counters. Linux
charged about 35 and 6 MiB of reads, respectively. The validation
scope recorded 0.19 and 0.04 seconds of I/O pressure. OS cache contents
were uncontrolled. The original large drop remains unexplained.
Both decode rows use the median of three seeded runs. The output digest
matched across builds. Interleaving, prefix reuse and a short retrieval
before and after a KV tier change passed. See the [eight-stream retest](DECODE_PROFILE.md#eight-stream-retest-after-sparse-attention-changes)
for concurrent requests.

## Full-window retrieval

This earlier run measured 347.47 seconds to the first token. The
[later three-engine study](#what-ran-in-the-same-process) repeated
the same single-record probe in its warmed process and measured
162.24 seconds. The builds and process histories differed. Neither
timing measures the December 31 compressed BF16 profile.

The test sent **1,048,544 fresh input tokens** and reserved 32 for
output. The combined reservation used the full 1,048,576-token pool.
A record at zero-based offset 524,261 identified the color of one tree
among two distractors. The model returned the right first word using
E5M2 KV. A short direct-answer chat after the tier change also passed.
This exercises actual prefill through the final chunk.

| Input tokens | Time to first token | Input tokens/s | Restored prompt tokens |
|---:|---:|---:|---:|
| 1,048,544 | 347.47 s | 3,018 | 0 |

This was a separate startup with a 512 MiB host cache, no warm fill,
GPU rows off, vision, MTP and eight configured slots. Readiness took
43.28 s and is excluded from TTFT. The test used a repeated single
filler token and one depth. Host row locality is unusually good.
The result cannot predict retrieval accuracy on diverse documents.
A nearly full request occupies the shared pool. New requests wait when the remaining positions cannot fit their inputs. Increase client and proxy timeouts
accordingly.

Peak sampled temperatures were 64 and 79 °C. Minimum sampled free
VRAM was 539 and 1,432 MiB. No hard memory limit or OOM events
occurred. CPU builds and tests ran outside the benchmark scope during
part of this check. The GPUs were exclusive to the server.

~~~sh
scripts/guarded.sh python3 -u tests/release.py retrieval \
    --length 1048544 --needle-percent 50 --cache-mib 512 --hot-mib 0
~~~

## Three engines on two RTX 3090s

On December 28 we ran Qwen4-35B-A3B on the same pair of 24 GiB cards
with NVLink and 32 GiB of host RAM. Each engine had exclusive use of
both GPUs. Cordite finished both short requests fastest and scored
highest on our [MMLU-Pro protocol](#complete-mmlu-pro-test-split).
Unsloth on llama.cpp scored highest on seven-object deduction.
Strata had the lowest KL divergence from BF16 among the three engines
on both answer-position tests and the two short continuations. On the
[extended sample](#extended-distribution-results), llama.cpp had the lowest KL. The [aggregate data](3090-nvlink.json)
under `comparison_2026_12_28` includes individual timings and input hashes.
For the [scope of the quality claims](#what-the-comparisons-establish),
we distinguish answer accuracy, distribution fidelity and task completion.

| Configuration | Documentation | CUDA code | Text weights | Engram source | Text + engrams¹ |
|---|---:|---:|---:|---:|---:|
| Cordite QAT-HAWQ, MTP | **1.528 s** | **0.871 s** | 24.14 GB | 40.96 GB BF16 | **65.10 GB** |
| llama.cpp, Unsloth UD-Q4_K_XL | 2.210 s | 2.206 s | 24.11 GB | 11.52 GB IQ4_NL | 35.63 GB |
| Strata Balanced v3, lookup drafting | 1.949 s | 1.250 s | 24.87 GB¹ | 11.52 GB Q4 | 36.39 GB |

**The configurations differ substantially in backing storage.** The
original BF16 engrams are 3.56 times the size of either quantized
table, adding 29.44 GB. Including engrams, Cordite's text model uses
about 83% more backing storage than Unsloth and 79% more than Strata.
These are comparisons on the same GPUs with similar text trunks.
They do not hold total weight storage or engram precision fixed.

Each time covers **1,024 input and 256 generated tokens**, including
prefill. We alternated the documentation and code prefixes from the
[continuation test](#continuation-diagnostics), warmed up once per
prefix, then took the median of five requests per prefix. One stream,
greedy, no early EOS, zero cached prompt tokens. Each model followed
its own continuation. Startup, tokenization and quality instrumentation
were outside the timer. The measured interface was loopback HTTP for
Cordite, a local binary driver for llama.cpp and the persistent
stdio worker for Strata. These are configuration timings, with
different drafting methods and interfaces. They do not establish
a speed advantage on arbitrary prompts.

¹ Decimal GB. We measured the text tensors for Cordite and llama.cpp
excluding vision, MTP and the engram table. Strata's figure is the
published Balanced v3 container size before packing. The Unsloth
first shard also contains 0.594 GB of MTP tensors, unused by this
driver. Including 1.72 GB of MTP and 0.89 GB of vision tensors brings
Cordite's selected weight data to about 67.71 GB. Keeping both
[complete checkpoints](../README.md#checkpoints) requires more disk.
Their safetensors files total 160.88 GB, including unused tensors.
The two source Unsloth GGUFs total 36.24 GB and the Strata download
pair totals 36.39 GB before packing. File sizes exclude auxiliary
files and any temporary conversion space.

The original engram table holds 40,960,917,504 bytes (38.15 GiB).
Cordite reads missing rows on demand. The comparison used a 512 MiB
host row cache and zero GPU hot rows. A larger host cache can reduce
storage reads. The OS can also cache file pages. These storage figures
do not describe total RAM or VRAM use, and the row cache is separate
from the prompt prefix cache.

### What ran in the same process

After the timed December 28 requests, the same eight-slot Cordite server passed
SDK text and tool round trips, three client label calls and spatial
image checks for JPEG, PNG and WebP. It completed 24 streaming tool
cases with 41 calls and two follow-up checks with tool results. These
check protocol behavior. The [multi-turn benchmark](#multi-turn-tool-execution)
measures how often the model completes the task.

That process then consumed **1,048,544 fresh input tokens** with room
for 32 output tokens. It retrieved the target at offset 524,261 in
162.24 seconds to first token (6,463 input tokens/s), then returned
to BF16 KV and passed a short isolation check. This was a single
retrieval probe. The million-token capacity is shared across slots
and uses E5M2 KV above the short-tier limit. MTP ran for the timed
text requests. Image input and constrained generation disable MTP.

### Configurations and controls

- Cordite ran with Tensor Core prefill, eight slots, vision,
  long KV, 512 MiB host row cache and no GPU hot rows. Across the
  twelve requests, including warmup, MTP accepted 1,992 of 3,570
  proposed tokens. The timed runs used the short BF16 KV tier.
- [llama.cpp 6a1e889](https://github.com/ggml-org/llama.cpp/tree/6a1e889f728c662bff50916d71152465b059c69f)
  loaded both [Unsloth shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL).
  CUDA SM86, layer split, all 42 reported layers offloaded, Flash
  Attention, 2,048 context and batch, 1,024 microbatch, four CPU
  threads. The driver cleared sequence memory per request, used the
  backend greedy sampler and called `llama_decode` without drafting.
- [Strata 464a7bd](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c)
  used the main CUDA engine and
  [Balanced v3 and PLE Q4](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48).
  The upstream conversion used `Q4S_ROT=0`, `iq_pack --compat-bf16`
  and the native Q4S expert index. We used a uniform profile, automatic
  expert cache, 20/20 layer split, direct PLE reads, FP16 KV,
  2,048 context and prefill, `--spec 2` and no prompt checkpoints.
  No separate MTP or vision sidecar was loaded for either baseline.

All 248,320 GGUF vocabulary strings in each baseline matched the
original tokenizer. For quality scoring we sent identical token IDs,
with no extra formatting. llama.cpp exposed the last raw logits via
`llama_get_logits_ith`. In Strata we added a binary copy of the
verifier's FP32 row at `print_lp_line` before log-probability conversion.
Only scoring requests invoked that copy. Strata re-prefilled each
teacher-forced history. The other native engines advanced their state
one known token at a time after prefill. The [scorer](RELEASE_CHECKS.md#complete-choice-tasks)
checks the exact question ordering and token fingerprint. The later
[extended sample](#extended-distribution-results) used Strata's
token-forcing path to advance through a history in one request.

## Paired quality checks

We use the same token histories across implementations. Native
Cordite reads packed QAT experts and the original BF16 engrams.
Transformers 5.27.1 runs the Qwen4 MoE model forward twice, with the
original BF16 checkpoint and with restored QAT weights. Both passes use
eager experts and attention. The BF16 comparison includes the effect of
changing the checkpoint. The QAT comparison measures implementation
differences. See [reproduction steps](RELEASE_CHECKS.md#complete-choice-tasks).

### Complete MMLU-Pro test split

We scored all **12,032 questions** in the
[MMLU-Pro test split](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)
using the same 5,404,130 input tokens per engine. Each prompt had two
fixed demonstrations and thinking off. We ranked only the answer
letters available for each question. This is a custom direct-choice
test, distinct from chain-of-thought leaderboard evaluations.

| Implementation | Correct | Accuracy | Choice NLL | Answer PPL | KL (nats) |
|---|---:|---:|---:|---:|---:|
| Transformers original BF16 | 7,013 | 58.29% | 2.6132 | 14.011 | 0 |
| Cordite packed QAT | **7,121** | **59.18%** | 2.2533 | 9.648 | 0.5869 |
| llama.cpp Unsloth UD-Q4_K_XL | 6,919 | 57.50% | 2.7316 | 15.981 | 0.5433 |
| Strata Balanced v3 | 6,966 | 57.90% | 2.4413 | 11.872 | 0.4310 |

Choice NLL uses the valid letters only. Answer perplexity scores the
correct letter against all 248,320 tokens. KL(BF16 ‖ engine) compares
the entire answer-position distribution. Lower is better for all
three loss measures. Without the choice restriction, greedy first-token
hits were 6,973, 7,102, 6,850 and 6,909 respectively.

| Cordite compared with | Changed choices | Gained | Lost | Accuracy gain in points (95% paired interval) |
|---|---:|---:|---:|---:|
| Original BF16 | 2,627 | 698 | 590 | +0.90 (+0.31 to +1.49) |
| llama.cpp Unsloth | 2,897 | 820 | 618 | +1.68 (+1.07 to +2.30) |
| Strata Balanced v3 | 2,785 | 796 | 641 | +1.29 (+0.68 to +1.91) |

Intervals use 10,000 paired question resamples. They describe variation
across questions under this prompt and scoring rule. They exclude
variation across prompts, quantizations and builds. These runs compare
complete configurations. They cannot isolate the effect of the engine
from the checkpoint. Cordite gained 108 correct answers over BF16
while changing more than one in five choices.

### Seven-object logical deduction

The seven-object logical deduction task from BIG-Bench Hard has 250
items. We used every item, two fixed demonstrations, thinking off
and answer-letter ranking. Choice NLL conditions on valid letters.
Answer perplexity and KL(BF16 ‖ engine) use the entire vocabulary at
the answer position. Lower is better for all three loss measures.

| Implementation | Correct | Accuracy | Choice NLL | Answer PPL | KL (nats) |
|---|---:|---:|---:|---:|---:|
| Transformers original BF16 | 159/250 | 63.6% | 1.6921 | 5.443 | 0 |
| Transformers restored QAT | 144/250 | 57.6% | 1.9949 | — | — |
| Cordite packed QAT | 150/250 | 60.0% | 2.0026 | 7.411 | 0.5304 |
| llama.cpp Unsloth UD-Q4_K_XL | 165/250 | 66.0% | 1.9235 | 7.166 | 0.3693 |
| Strata Balanced v3 | 148/250 | 59.2% | 1.7753 | 5.918 | 0.2775 |

Unrestricted greedy decoding picked an invalid first token six times
with llama.cpp, giving 162 correct. All other rows picked valid letters.
We recorded only choice scores and greedy IDs for restored QAT here.

Cordite and BF16 chose different answers on 54 questions. Cordite
gained 11 correct answers and lost 20. The paired accuracy difference
was −3.6 percentage points, with a 95% bootstrap interval of −8.0 to
+0.8. Against restored QAT, 28 answers changed, with 10 gains and four
losses. The difference was +2.4 points, with an interval of −0.4 to
+5.2. These results leave meaningful regressions possible.

### Continuation diagnostics

We teacher-forced 256 known tokens after 1,024 input tokens from each
of two sources, repository documentation and CUDA code. Every comparison
uses all 248,320 vocabulary entries. The input fingerprint was
`9d39ee1dc63158e3a6333e09c2f45df453e9f484876f9f5204b64f3fd04fb6cc`.
The two excerpts are local regressions, with no claim of general
language-model perplexity. See the [distribution test](RELEASE_CHECKS.md#identical-inputs-at-layer-zero).

| Reference → candidate | Reference PPL | Candidate PPL | Mean KL (nats/token) | Greedy changes / 512 |
|---|---:|---:|---:|---:|
| Original BF16 → Cordite | 4.0337 | 3.9589 | 0.03712 | 36 |
| Original BF16 → llama.cpp Unsloth UD-Q4_K_XL | 4.0337 | 4.0478 | 0.03231 | 33 |
| Original BF16 → Strata Balanced v3 | 4.0337 | 3.9306 | 0.02672 | 26 |
| Original BF16 → restored QAT | 4.0337 | 3.9465 | 0.03747 | 36 |
| Restored QAT → Cordite | 3.9465 | 3.9589 | 0.01049 | 16 |

The native and restored QAT runs each predicted 357 of the actual next
tokens correctly. BF16 predicted 364. Lower perplexity on these excerpts
coexists with fewer correct top choices.

### What the comparisons establish

On the two short workloads, Cordite reduced median latency by 30.8%
and 60.5% relative to llama.cpp, and by 21.6% and 30.3% relative to
Strata, in documentation and code order. Each percentage is
`100 × (1 − Cordite seconds / other seconds)`. Each workload had one
stream and zero cached input tokens. This makes the two comparisons
more useful for latency than the [agent pilots](#matched-xhigh-pilots-across-three-engines),
where concurrent generation and prefix reuse differed.

For **accuracy**, our strongest evidence comes from scoring every
MMLU-Pro test question. Relative to llama.cpp, Cordite got 820 questions
right that llama.cpp missed and missed 618 that llama.cpp got right.
The net advantage was 202 questions. On seven-object deduction the
direction reversed, with llama.cpp ahead by 15 answers out of 250.
The two tasks measure different skills. Neither exercise checks whether
a tool call actually succeeded. The full BFCL run measures that separate
capability, and only Cordite has a full xhigh score here.

For **fidelity**, the following table separates the two 256-token
continuations and the two complete sets of answer positions. It uses
original BF16 as the reference throughout. Numbers are forward KL in
nats per scored position. Lower means closer to BF16.

| Candidate | Documentation | CUDA | MMLU-Pro | Seven-object deduction |
|---|---:|---:|---:|---:|
| Transformers restored QAT | 0.05300 | 0.02194 | — | — |
| Cordite packed QAT | 0.05064 | 0.02361 | 0.58691 | 0.53040 |
| llama.cpp Unsloth | 0.04629 | 0.01833 | 0.54326 | 0.36930 |
| Strata Balanced v3 | **0.03758** | **0.01586** | **0.43104** | **0.27754** |

Choice accuracy depends on the highest ranked available letter.
KL also weighs the probability assigned to every other token. A change
that moves the correct answer into first place can increase KL. That
explains why better accuracy and greater divergence can coexist. An
answer-letter position also has a different distribution from an
arbitrary continuation. We keep those columns separate.

The two QAT configurations give a control for implementation effects.
On the two continuations combined their divergences from BF16 differ by
only 0.00034 nats per token, yet their greedy predictions disagree at
16 positions. Direct KL from restored QAT to Cordite is 0.01618 on
documentation and 0.00481 on code. KL is directional and does not add
across models. Subtracting two BF16 comparisons cannot tell us how much
error the implementation introduces. Nor can these short examples
establish parity on long histories, images, reasoning or tools.

### Extended distribution results

The Cordite row below uses Cyankiwi revision `dce1f6df`. A [separate
comparison of both QAT revisions](RESEARCH.md#qat-revisions-on-the-extended-sample)
on the same targets found lower mean KL against BF16 and higher
perplexity for the December 30 release.

On December 29 we measured **102,400 predictions across 635 histories**
with each of five configurations. The three serving engines had
similar text weight sizes and different checkpoints. We also ran
Transformers 5.27.1 with the original BF16 weights and with the
QAT-HAWQ weights restored from the packed checkpoint. See the
[sample design](#extended-distribution-protocol) and
[reproduction steps](RELEASE_CHECKS.md#reproducing-the-extended-distribution-sample).

| Configuration | Pooled PPL | Mean KL from BF16 | Mean TV | Top-token differences vs BF16 | Correct next tokens |
|---|---:|---:|---:|---:|---:|
| Transformers original BF16 | 3.4182 | 0 | 0 | 0 | 75,917 |
| Transformers restored QAT | 3.3789 | 0.05321 | 0.05889 | 6,634 | 75,919 |
| Cordite packed QAT | 3.3736 | 0.05270 | 0.05870 | 6,586 | 75,922 |
| llama.cpp Unsloth UD-Q4_K_XL | 3.4204 | **0.03624** | **0.04806** | **5,454** | 75,789 |
| Strata Balanced v3 | **3.3651** | 0.03706 | 0.05033 | 5,634 | 75,911 |

**Accuracy and agreement answer different questions.** Cordite's
top choice matched the supplied text five more times than BF16's did,
while the two differed at 6,586 positions. That small net difference
in hits provides little evidence for an accuracy advantage. On this
larger sample llama.cpp had the lowest mean divergence, whereas Strata
had the lowest divergence on the earlier two local excerpts.

#### Perplexity on the supplied continuations

Each column covers 20,480 labels. Lower means higher probability
assigned to those labels. The tools column contains a large fraction
of predictable formatting tokens. The pooled figure gives each domain
20% of the total token loss.

| Configuration | WikiText | C4 | Python | BFCL calls | GSM8K solutions |
|---|---:|---:|---:|---:|---:|
| Original BF16 | 7.4551 | 12.3504 | 1.8910 | 1.0713 | 2.5019 |
| Restored QAT | 7.3293 | 12.2054 | 1.8985 | 1.0599 | 2.4466 |
| Cordite | 7.3168 | **12.1736** | 1.8950 | **1.0591** | 2.4447 |
| llama.cpp Unsloth | 7.4712 | 12.3758 | 1.9097 | 1.0698 | 2.4782 |
| Strata Balanced v3 | **7.2857** | 12.1815 | **1.8810** | 1.0675 | **2.4213** |

#### Forward KL in nats per position

Each row names its own reference. Lower values mean closer agreement
with that reference across the entire vocabulary.

| Reference → candidate | WikiText | C4 | Python | BFCL calls | GSM8K solutions |
|---|---:|---:|---:|---:|---:|
| BF16 → restored QAT | 0.07248 | 0.04798 | 0.10355 | 0.00520 | 0.03681 |
| BF16 → Cordite | 0.07169 | 0.04737 | 0.10370 | 0.00509 | 0.03568 |
| BF16 → llama.cpp | 0.04293 | 0.03179 | 0.06973 | 0.00489 | 0.03187 |
| BF16 → Strata | 0.04953 | 0.03623 | 0.06819 | 0.00342 | 0.02795 |
| Restored QAT → Cordite | 0.01696 | 0.01164 | 0.01521 | 0.00153 | 0.01329 |

**Same-weight comparison.** Cordite and restored QAT agreed on
98,989 of 102,400 top tokens (96.67%). Their direct mean KL was
0.01173 and mean TV was 0.02831. The 95th percentile of per-position
KL was 0.04814. This comparison includes different batching, prefill
and decode paths as well as numerical kernel differences. It does
not establish bitwise parity or identify any particular kernel as the
cause. Python showed the largest BF16 divergence for all three engines.
The largest same-weight divergence was on WikiText.

#### Tool-call detail

These are **token positions** in 217 fixed BFCL histories. Each cell
reports mean KL followed by the count of differing top tokens. A
multi-token name contributes multiple observations. The last column
compares Cordite to restored QAT directly.

| Target | Positions | BF16 → Cordite | BF16 → llama.cpp | BF16 → Strata | Restored QAT → Cordite |
|---|---:|---:|---:|---:|---:|
| Function name | 1,516 | 0.000562 / 0 | 0.001341 / 1 | 0.000535 / 0 | 0.000174 / 0 |
| Argument name | 1,598 | 0.003543 / 1 | 0.005090 / 2 | 0.002437 / 0 | 0.000933 / 0 |
| Argument value | 2,889 | 0.006736 / 10 | 0.005756 / 12 | 0.004502 / 6 | 0.002300 / 5 |
| JSON punctuation | 285 | 0.008314 / 3 | 0.007240 / 4 | 0.004096 / 2 | 0.002165 / 0 |
| Qwen markup | 14,192 | 0.005342 / 62 | 0.005028 / 51 | 0.003601 / 45 | 0.001569 / 40 |

Cordite and restored QAT agreed on every top choice at the 3,114
name positions. Both can agree on an incorrect choice. The next step
always received the expected history even after a wrong prediction.
These results cannot rule out malformed arguments in a generated call.
See [multi-turn tool execution](#multi-turn-tool-execution) for the
separate simulator-based test.

#### How much the sample matters

As a sensitivity check, we drew 10,000 paired bootstrap samples of
whole histories within each domain, retaining the domain's history
count and equal weighting across domains. Each cell gives Cordite
minus the other configuration and the 2.5th to 97.5th percentiles.
Negative values favor Cordite for that metric.

| Compared with | Difference in pooled PPL | Difference in mean KL from BF16 |
|---|---:|---:|
| Restored QAT | −0.00523 [−0.00984, −0.00074] | −0.00050 [−0.00099, −0.00002] |
| llama.cpp Unsloth | −0.04672 [−0.05905, −0.03530] | +0.01646 [+0.01432, +0.01873] |
| Strata Balanced v3 | +0.00856 [−0.00344, +0.02015] | +0.01564 [+0.01346, +0.01786] |

The perplexity interval against Strata crosses zero. These intervals
describe variation within the selected histories. They do not account
for other corpora, repeated source documents, different prompting or
different checkpoint builds. The [aggregate data](3090-nvlink.json)
under `extended_fidelity_2026_12_29` includes counts, hashes, per-domain
metrics and bootstrap estimates.

### Extended distribution protocol

We fixed the following design before scoring. The target is **102,400
next-token predictions per configuration**, with equal weight for five
domains. Each row scores one known target given the preceding tokens.
After scoring, advance by the known token even if the model would choose
something else. This keeps the histories aligned after a disagreement.

| Domain | Source and split | Target tokens | What the score covers |
|---|---|---:|---|
| Edited prose | [WikiText-103 raw test](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) | 20,480 | Continuation of encyclopedia text |
| Web prose | [English C4 validation shard 0](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en) | 20,480 | Continuation of web documents |
| Python | [CPython 3.11.9 standard library](https://github.com/python/cpython/tree/v3.11.9/Lib) | 20,480 | Public source code outside this repository |
| Tools | [BFCL v4](https://pypi.org/project/bfcl-eval/2026.3.23/) function questions and possible answers | 20,480 | Qwen tool syntax and arguments under a fixed history |
| Worked solutions | [GSM8K main test](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) | 20,480 | Published step-by-step solutions in the reasoning channel |

These are fixed samples. They do not give whole-corpus perplexity,
BFCL execution accuracy or GSM8K solve rates. The tool and reasoning
histories use the xhigh chat template. We supply the expected continuation
directly. No model generates the reference solution. No tools execute.
For tool calls we also group targets by function name, argument name,
argument value, JSON punctuation and surrounding Qwen markup. Nested
objects and arrays can contain JSON punctuation. Qwen's outer call
format uses tags. An empty category has no estimate.

**Scoring.** Let `p` be the original Transformers BF16 next-token
distribution and `q` the candidate's distribution over all 248,320
tokens. Score the raw output head before temperature, top-k, top-p,
schema masks or any other sampling step. Use natural logarithms.

- Forward KL averages `sum(p × (log p − log q))` over positions.
  It weights disagreement by the BF16 probability of each token.
- Total variation averages `0.5 × sum(abs(p − q))` over positions.
  A greedy change means that the two vocabulary argmax IDs differ.
- Perplexity is `exp(mean(−log q[target]))`. Combine token losses
  before exponentiation. Averaging the five perplexities would change
  the weighting. A lower value means the model assigned higher geometric
  mean probability to the particular text supplied.
- Score restored QAT against BF16 and compare Cordite directly with
  restored QAT on the same positions. This second comparison keeps the
  weight source fixed while varying how it is executed.

**Checks and limits.** Freeze the sequence of prefix and target IDs
before inference. Pair by that fingerprint, position and vocabulary
order. Reject missing or nonfinite rows and incomplete histories.
Keep logits in temporary storage and publish aggregate measurements.
Report domain scores separately, since equal weighting is a design
choice. Neighboring tokens share history, so 102,400 token observations
are not 102,400 independent trials. Short teacher-forced sequences
cannot measure long-context drift, free-running error accumulation,
sampling correctness, speculative acceptance or end-to-end latency.

### Multi-turn tool execution

Cordite passed **338 of 800 episodes (42.25%)** in one sampled
[BFCL v4 Multi-Turn run](RELEASE_CHECKS.md#berkeley-multi-turn-tool-use)
with `xhigh` reasoning. Berkeley's checker evaluates execution responses
and simulator state across turns. Only Cordite ran the full Multi-Turn
split. This result excludes the separate web and memory categories.

| Category | Earlier greedy run | Sampled xhigh run | Change in passes |
|---|---:|---:|---:|
| Base | 98/200 | 108/200 | +10 |
| Missing function | 55/200 | 53/200 | −2 |
| Missing parameter | 71/200 | 80/200 | +9 |
| Long context | 83/200 | 97/200 | +14 |
| **Total** | **307/800 (38.38%)** | **338/800 (42.25%)** | **+31** |

The earlier build used automatic tool guidance, thinking off,
temperature zero, presence penalty 1.5 and a 768-token cap per reply.
It took about 1 hour 40 minutes including startup. The grader rejected
480 episodes, nine had a turn-count mismatch and four returned HTTP 400.
The new run changed the build, guidance policy, sampling and output
budget together. These results cannot isolate any one change.

The rebuilt server used the same conditions as the xhigh pilot below.
We reran all 800 cases from scratch with temperature 1, top-p 0.95,
top-k 20, min-p 0, presence and frequency penalties 0, repetition
penalty 1 and no fixed seed. The cap was 8,192 tokens per response,
including reasoning. No client tool requested strict guidance.
Evaluation took **5h 54m 23s** plus 13 seconds of startup.

- All 11,262 requests completed without request errors. The grader
  rejected 456 episodes and six had the wrong number of turns.
- The run used 125,574,638 input tokens, including 64,936,704 cached
  tokens, and generated 4,698,262 tokens. 10,356 replies included reasoning.
- The scheduler recorded 46 length stops. Chat reported
  `finish_reason=length` for 45 replies across 28 episodes. Chat prioritizes
  `tool_calls` when a response contains a completed call. Three of the
  28 episodes passed. The counts alone cannot establish which failures
  a larger budget would prevent.
- Of the four prior HTTP error cases, 196 passed. Cases 11, 38 and
  144 reached the grader and failed. Case 144 had two length stops.

The [run data](3090-nvlink.json) under `bfcl_full_xhigh_2026_12_29`
includes the executable hash, settings, category totals and passing
case IDs. The same 40 cases scored 22/40 in the full run and 17/40
in the earlier xhigh pilot. Six changed from fail to pass and one
changed from pass to fail. This illustrates the variation between
single sampled runs.

#### Sampled pilot on the rebuilt server

We ran the same [40 BFCL episodes](RELEASE_CHECKS.md#berkeley-multi-turn-tool-use)
once per mode with the rebuilt Cordite QAT server, four clients,
eight slots, a 512 MiB host row cache, no mirrored hot rows and no
startup warmup. BFCL supplied ordinary Chat functions without explicit
strictness. The server applied no tool masks. We used the
[Qwen4 sampling presets](https://huggingface.co/Qwen/Qwen4-35B-A3B#api-usage)
and left the random seed unset. Only the case selection was fixed.

| Mode | Base | Missing function | Missing parameter | Long context | Total | Evaluation time |
|---|---:|---:|---:|---:|---:|---:|
| Off | 5/10 | 3/10 | 5/10 | 3/10 | 16/40 | 345.33 s |
| Xhigh | 6/10 | 2/10 | 3/10 | 6/10 | 17/40 | 959.67 s |

Both modes passed ten episodes. Xhigh alone passed seven, off alone
passed six, and both failed seventeen. A one-episode difference in a
single sampled trial gives little evidence of a general advantage.
The earlier 800-episode run used different sampling and tool guidance.
This pilot cannot isolate the effect of the server changes.

| Mode | Requests | Input tokens | Generated tokens | Cap per reply | Length stops | Request errors |
|---|---:|---:|---:|---:|---:|---:|
| Off | 476 | 3,712,286 | 44,640 | 768 | 0 | 0 |
| Xhigh | 554 | 5,576,324 | 224,072 | 8,192 | 0 | 0 |

Xhigh returned reasoning on 521 replies. It generated 5.02 times as
many tokens and took 2.78 times as long. Off had 24 grader failures.
Xhigh had 21 grader failures and two turn-count mismatches. A successful
HTTP response can still contain an invalid tool argument or raw markup.
The times exclude server startup (10.22 and 10.62 seconds respectively).
Scaling the observed times by 20 gives rough full-split estimates of
1 hour 55 minutes and 5 hours 20 minutes. The [run data](3090-nvlink.json)
includes the paired case IDs and settings under `bfcl_pilots_2026_12_28`.

#### Matched xhigh pilots across three engines

Each row covers the same 40 BFCL Multi-Turn episodes, ten per category.
All used the xhigh settings above, including an 8,192-token response
budget, no fixed seed and no tool masks. Times exclude model loading.

| Engine and checkpoint | Base | Missing function | Missing parameter | Long context | Total | Evaluation time |
|---|---:|---:|---:|---:|---:|---:|
| Cordite QAT (pilot above) | 6 | 2 | 3 | 6 | 17/40 | 16m 00s |
| llama.cpp, Unsloth UD-Q4_K_XL | 8 | 5 | 4 | 5 | 22/40 | 48m 51s |
| Strata, Balanced v3 | 6 | 3 | 3 | 5 | 17/40 | 44m 05s |

All three passed 12 of the same cases and failed 15 of the same cases.
Cordite scored 22/40 on these IDs during its full run. That five-case
swing equals the spread across the pilots. A single sample per case with
different checkpoints cannot establish an engine quality ranking.

The two external pilots used the same SDK, BFCL simulator and grader as
Cordite. An offline adapter used Cordite's Chat renderer and response
parser around each engine's native token generation. This bypasses each
external server's HTTP and tool parsing code. Both vocabularies matched
Qwen's token strings by ID. The two pilots had identical sets of initial
prompt token sequences, verified by hash. Later prompts retained reasoning
and depended on each model's own actions and tool results.

Both external engines used 262,144 tokens of context and FP16 KV.
llama.cpp used layer splitting, Flash Attention and its sampler chain.
Strata used a 20/20 layer split and `--spec 2`. Neither reused prefix
tokens, clipped history, hit the response limit or raised a request error.

| Engine | Requests | Input tokens | Output tokens | Largest prompt | Load time |
|---|---:|---:|---:|---:|---:|
| llama.cpp | 570 | 5,953,612 | 216,096 | 71,318 | 36.85 s |
| Strata | 538 | 5,623,704 | 207,880 | 71,506 | 35.99 s |

**Use these times for planning.** Four BFCL clients shared one generation
at a time on each external engine. Cordite served concurrent requests
with prefix caching enabled. The timings reflect those differences in
scheduling and cache use as well as the work each model generated.

| Projected time for 800 cases | 20 × pilot time | Scaled to Cordite's full token counts |
|---|---:|---:|
| llama.cpp | 16.3 h | 17.5 h |
| Strata | 14.7 h | 16.5 h |

The second estimate scales each pilot's prompt and generation times
separately to 125,574,638 input and 4,698,262 output tokens and multiplies
remaining evaluation overhead by 20. Longer prompts and different tool
trajectories could change both estimates. The [run data](3090-nvlink.json)
includes the external results under `bfcl_external_pilots_2026_12_29` and
the engine revisions and checkpoint hashes under `comparison_2026_12_28`.

#### Extended matched BFCL results

The comparison covers the first **200 of 800 episodes** in the fixed selection order,
with **50 per category**. Within each category we sorted all 200
case IDs by SHA-256 and selected successive blocks of ten. The two
external engines used the pilot setup above and include their original
40 episodes once. Cordite uses the corresponding IDs from its full
800-case xhigh run throughout, including the 22 passes in the first
40 cases. The separate 17/40 Cordite pilot is excluded.

| Configuration | Base | Missing function | Missing parameter | Long context | Passed | Rate |
|---|---:|---:|---:|---:|---:|---:|
| Cordite QAT | 24 | 17 | 23 | 30 | 94/200 | 47.00% |
| llama.cpp Unsloth | 28 | 20 | 18 | 23 | 89/200 | 44.50% |
| Strata Balanced v3 | 24 | 14 | 17 | 24 | 79/200 | 39.50% |

| Cordite paired with | Both passed | Cordite alone | Other alone | Both failed |
|---|---:|---:|---:|---:|
| llama.cpp Unsloth | 70 | 24 | 19 | 87 |
| Strata Balanced v3 | 65 | 29 | 14 | 92 |

| External configuration | Requests | Input tokens | Output tokens | Length finishes | Evaluation time |
|---|---:|---:|---:|---:|---:|
| llama.cpp Unsloth | 2,793 | 30,181,705 | 1,166,988 | 4 | 4h 17m |
| Strata Balanced v3 | 2,778 | 30,416,693 | 1,154,627 | 4 | 3h 58m |

Both external drivers completed every request. Length counts refer
to the Chat finish reason. Evaluation times sum the measured blocks
and exclude startup. Only one external generation ran at a time.
All matched blocks passed the initial prompt hash checks. The
[run data](3090-nvlink.json) under `bfcl_paired_xhigh_extension`
contains the passing IDs and per-block pass counts. Each configuration
has one sampled trajectory per case in this comparison. The checkpoint,
batching and cache differences described above still apply.
This interim result covers only the matched subset. It cannot establish
a ranking for the full split.

#### Long-context error diagnosis

The original run retained only the exception class. A rerun of all
200 long-context episodes with the same binary and settings reproduced
83 passes, 112 grader failures, one turn-count mismatch and four HTTP
400s. The IDs below are from the rerun. Request numbers start at one
within each episode.

| Long-context case | Request | Error at 768 output tokens | Targeted replay |
|---|---:|---|---|
| 11 | 6 | `tool_truncated` | 785 tokens, one call, grader rejected episode |
| 38 | 11 | `tool_truncated` | 933 tokens, 20 calls, episode passed |
| 144 | 3 | `tool_truncated` | 954 tokens, two calls, grader rejected episode |
| 196 | 11 | `tool_format` | New call started inside an unfinished argument |

We replayed the four episodes individually with a diagnostic build
that counted parser events. Only truncated requests were retried,
first with 4,096 output tokens and then in a separate run with 1,024.
Both limits gave the same lengths and outcomes. In case 196 the parser
received a second tool-call opening token before the current parameter
closed. The parser rejected the nested call.

#### Case 196 and empty strings

Request 11 needed `resolve_ticket` with an empty `resolution`. Qwen
represents that string as `<parameter=resolution>\n\n</parameter>`.
At generated token 41, the old tool guide allowed only a single newline
(198). This excluded the token for both newlines (271). The nested call
appeared 16 tokens later. Allowing the second tokenization as the only
change to the guide reproduced the unguided continuation through the
closing call. No argument repair was involved.

We replayed the same 10,495 input tokens greedily and independently ran
the five-turn episode from scratch. All runs used the same prompt
renderer, tool parser and BFCL checker. The other engines supplied raw
token predictions. Their native HTTP adapters were outside this test.

| Engine and weights | Frozen request, both arguments exact | Fresh five-turn episode |
|---|---|---|
| Cordite QAT, best effort | Yes | Failed |
| Transformers 5.27.1, original BF16 | Yes | Failed |
| Transformers 5.27.1, restored QAT | Yes | Untested |
| llama.cpp, Unsloth UD-Q4_K_XL | Yes | Failed |
| Strata, Balanced v3 | Yes | Passed |

Cordite's unguided raw replay matched all 51 output tokens from both
Transformers runs and Strata, including the end token. llama.cpp used
52 tokens. With the old build's first 56 output tokens forced, both
Transformers runs, llama.cpp and Strata ranked the nested opening token
first at position 57. The rebuilt Chat endpoint
returned the exact call on the fresh request and a replay with 10,494
cached input tokens. An explicit `strict: false` also passed with a
slightly different prompt because the tool definition included that field.

When starting from scratch, Cordite, Transformers BF16 and llama.cpp
skipped the last `get_ticket` lookup. Strata made the lookup and passed.
This targeted diagnostic leaves the earlier 307/800 score unchanged.
The later xhigh run above used [opt-in guidance](SERVING.md#tools-and-structured-output).

#### Client tool streams with opt-in guidance

On the rebuilt server, **19/24 best-effort streams** passed the
[synthetic client checks](RELEASE_CHECKS.md#sdks-tools-and-vision).
Five URL-fetch cases produced invalid `__labels__` values. Replaying
the same seeds through raw generation reproduced the offending value
in each case. Four cases produced lists and one produced text where
the client expected an object. The suite stops before mock result
turns on a stream failure.

With explicitly strict schemas, **24/24 streams** passed, covering
39 calls and nine streams with parallel calls. Both mock result turns
passed. The strict control also changed the schema to require all
properties, close objects and make the count nullable. The difference
cannot be attributed to the sampler alone. Both tests used the same
512 MiB host row cache, no mirrored hot rows and no startup warmup.

## Prefill and accuracy

| Workload | Native Tensor Core | Native scalar | SGLang | Original BF16 |
|---|---:|---:|---:|---:|
| Warm varied 16K prefill, tokens/s | 11,069 | 712 | 8,597 | — |
| MMLU-Pro subset, correct / 200 | 126 | 122 | 125 | 115 |
| Seven-object logical deduction, correct / 100 | 63 | 62 | 64 | 60 |
| Mean conditional choice NLL, lower is better | 2.013 | 2.067 | 1.931 | 2.322 |
| Known continuation NLL, 512 positions | 1.31844 | 1.32117 | 1.31820 | — |

The speed row uses 512 MiB of host rows on the fast server. Its first
pooled pass ran at 1,281 tokens/s. No KV prefix hits were allowed.
Historical SGLang used a different timing field and 18 GiB of host rows.
The accuracy rows use the same tokenized questions, thinking off, and
letter ranking. The two 189/300 scores hide 33 different answers.
These are custom regression subsets. They do not establish generated
code quality or application-level equivalence. See [the paired
measurements](RESEARCH.md#paired-quality-results).

## Service readiness

Two transient systemd user services ran sequentially with an
authenticated loopback listener. Both reported the correct model,
vision, 1,048,576 context and an 8,192-row short graph limit. The
[service test](RELEASE_CHECKS.md#service-startup-check) used an
unlisted alias with compatibility enabled. Both a default extra-high
reasoning request and an explicit direct answer succeeded on each.

| Slots | CPU row payload | Fill on startup | Time to ready |
|---:|---:|---|---:|
| 2 | 128 MiB | No | 13.44 s |
| 8 | 24 GiB | Yes | 100.14 s |

The cache, storage state and slot count varied together. These timings
do not isolate the cost of a slot. The guard separately refused a busy
GPU pair and a reserved checkout. This did not install or exercise a
system service at boot or route external traffic.

## Reproducing a run

For the README throughput results use the [warm BF16 profile](DEPLOYMENT.md#warm-bf16-profile)
and [live speed checks](RELEASE_CHECKS.md#live-speed-checks). The December 29
kernel comparison uses the [FP8 configuration](DEPLOYMENT.md#measured-fp8-profile)
and [isolated context sweep](RELEASE_CHECKS.md#context-and-verification-profiling).
For the quality table see the [choice tasks](RELEASE_CHECKS.md#complete-choice-tasks),
[BFCL procedure](RELEASE_CHECKS.md#berkeley-multi-turn-tool-use) and
[distribution sample](RELEASE_CHECKS.md#reproducing-the-extended-distribution-sample).
The commands below cover a shorter stress test and the separate
sustained throughput workload.

Build the sm86 preset, use complete local checkpoints and allow exclusive
access to the GPUs. The [release runner](RELEASE_CHECKS.md) creates a
temporary authenticated loopback server, checks its advertised capabilities
and reaps it on exit. The GPU validation wrapper verifies memory limits and
uses a lock. The full streaming suite takes several minutes. The short
stress check is useful before committing to a longer run.

~~~sh
scripts/guarded.sh python3 -u tests/release.py clients stress --seconds 60 --hot-mib 0
scripts/guarded.sh python3 -u tests/release.py throughput --hot-mib 0
~~~

Compare startup times only with the same warmup and filesystem cache
state. Record whether the answer is streamed, whether token counts
include reasoning, and how many requests were queued. Decode speed
depends on the generated text and draft acceptance. Forced-length runs
can continue beyond EOS. They measure speed, not answer quality.
