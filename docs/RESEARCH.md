# Cordite experiments

This archive follows individual experiments, including configurations
that were later changed or removed. Terms such as “current” and
“default” within an experiment describe that build. The [December 31
single-stream results](BENCHMARKS.md#live-bf16-throughput), [concurrency tests](BENCHMARKS.md#eight-clients-on-the-live-bf16-service) and [optimization
catalog](PERFORMANCE.md#optimization-catalog) describe the tested service
and its execution paths. For current settings use the
[serving guide](SERVING.md). For comparable results start with the
[benchmark report](BENCHMARKS.md).

- [Tool arguments at prefill boundaries](#tool-arguments-at-a-prefill-boundary--2026-12-28)
  and [per-layer checks against Transformers](#per-layer-comparison-with-transformers)
- [Growing prompts](#prefix-reuse-on-growing-prompts--2026-12-28)
  and [shared context](#shared-kv-and-continuation-cost--2026-12-28)
- [Optimization trials](#live-optimization-log--2026-12-28)
  and [earlier implementation history](#earlier-measurements-and-implementation-history)
- [Lossless BF16 rows](#lossless-bf16-rows)
- [Request-local draft vocabulary](#request-local-draft-vocabulary)
- [Reasoning and token selection](#reasoning-and-token-selection)
- [QAT revisions and AWQ](#comparing-checkpoint-revisions-in-cordite)
  and [the full QAT comparison](#qat-revisions-on-the-extended-sample)

## Request-local draft vocabulary

On December 31, 2026, we tested a [request-local policy](../src/draft_policy.hpp)
on two NVLink-connected RTX 3090s using the QAT checkpoint with a fully
warmed lossless BF16 engram cache. The
[llamAmpere draft vocabulary map](https://github.com/JakeATX/llamAmpere/blob/3f583aa49d5732d8f2e59a181ef56a57169da31a/src/llama-mtp-vocab.h)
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

We also compared the original server with a build exposing all three
draft heads. Each cell pools three Chat Completions requests using
seeds 53–55, 1,024 input tokens, 384 generated tokens and normal stop
handling. We disabled prefix reuse and warmed the full BF16 engram
cache. The two builds ran in separate windows on the same system.
Small differences can reflect timing noise.

| Task | Mode | Original decode tok/s | GPU presence with full draft | GPU presence with adaptive draft |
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

A follow-up build made adaptive the default and added the local
projection layout for systems without room for the extra weights or
without NVLink. Tests used a 128 MiB BF16 host cache. The balanced and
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

The [warm BF16 rerun](BENCHMARKS.md#live-bf16-throughput) measures
the default-on build on the published context, answer and concurrency
workloads. The [copying and batching trials](BENCHMARKS.md#copying-and-two-client-batching)
explain why those options are separate. Compare the same workloads
when evaluating a change. The 384-token Python example here uses a
different prompt and output budget from the README context sweep.

## Reasoning and token selection

On December 31 we tested the combined QAT checkpoint with BF16 engrams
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

### Reasoning prefix comparison with Transformers

We compared fixed histories in the native target path with Transformers
5.27.1 on PyTorch 2.14.1, using eager attention and experts, BF16 engrams
and layer-wise loading. The QAT reference unpacked the original packed
experts to BF16 with PyTorch. The BF16 control used the original full
model. The diagnostic extended the [reference runner](../tests/hf_reference.py)
to capture several rows of one long sequence per forward pass. The
native run used incremental decoding. Transformers processed entire
histories with no KV reuse.

The short set crossed three writing tasks, four reasoning prefixes and
two effort levels. The longer sets came from the same synthetic
3,983-token prompt at xhigh, seed 113. For default rejection sampling
we replayed the generated sequence and scored every 16th position plus
the reasoning terminator. For direct target draws we scored every 32nd
position through step 2,400, including both copies of the ID list.
These are selected positions in two trajectories, not independent
questions. KL is in nats from the stated reference to Cordite over
the full vocabulary before sampling filters.

| Positions | QAT top token agreement | KL from QAT | BF16 top token agreement | KL from BF16 |
|---|---:|---:|---:|---:|
| Short histories | 24/24 | 0.0189 | 22/24 | 0.0583 |
| Default trajectory | 125/128 | 0.0064 | 116/128 | 0.0347 |
| Direct target draws through step 2,400 | 75/76 | 0.0016 | 75/76 | 0.0053 |

At all 228 positions, the three paths agreed on whether the reasoning
terminator survived top-k and top-p filtering. At the six positions
sampled inside the second copy of the ID list, all three ranked the
emitted token first. The first token of that copy fell between samples,
so the test checks how copying continued and leaves its onset unexplained.

On the default trajectory, all 97 checked reasoning tokens remained
eligible in the QAT reference after top-k 20 and top-p 0.95. On the step
that ended reasoning, all three paths ranked the closing token second.
Its filtered probability was 24.3% in Cordite, 18.8% in Transformers
QAT and 19.2% in Transformers BF16. There were real numerical differences.
For example, mean relative residual error against QAT on that trajectory
grew from 0.0030 at layer 0 to 0.0676 at layer 39. These observations
do not establish parity or predict the probability of a free-running
loop. No Transformers run used the 63K queue prompt.

### Replaying the beginning of a repeated list

A second comparison scored **every position from 1,990 through 2,280**
on the direct-draw trajectory. The repeated 204-token span started at
step 2,054 and matched the span at step 805. At all 204 positions,
Cordite, Transformers QAT and Transformers BF16 each retained only
the emitted token after top-k 20 and top-p 0.95 filtering at temperature
1. At step 2,051 there were two eligible tokens. The one selected had
probability 0.165 in Transformers QAT and 0.469 in Transformers BF16.
The same random draw selected it in both references. All comparisons
use the actual preceding IDs from the native run. They do not tell us
whether independent generations would have reached this point.

On the separate default trajectory we measured 246 positions through
step 1,540, including every position from 1,480 onward. The native
winner matched Transformers QAT at 241 positions and BF16 at 226.
At step 296 the emitted token retained 1.69% filtered probability
in the native replay and fell outside the nucleus in both references.
At step 1,524 the closing probability was 24.28% in Cordite, 19.76%
in Transformers QAT and 17.25% in Transformers BF16.

The two Transformers runs scored 98 common positions on that trajectory
using full sequences of 5,999 and 5,523 tokens and different numbers of
projected rows. Despite identical causal prefixes, the top token changed
at four positions within each reference. This gives a measure of
variation within Transformers under different forward-pass shapes.
It does not explain every difference between implementations.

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

### Comparing checkpoint revisions in Cordite

On December 31 we tested three checkpoints on two RTX 3090s with
NVLink, using the same BF16 engram source, a 512 MiB host cache,
BF16 KV, eight slots and a single active request. The offline driver
used the serving scheduler and CUDA libraries. It joined separately
stored expert tensors in numeric order, preserved all packed values,
and used each release's own MTP weights. The raw AWQ repository
requires a conversion and was tested with a private adapter.

- The installed Cyankiwi QAT-HAWQ revision was `dce1f6df`.
- [Cyankiwi QAT](https://huggingface.co/cyankiwi/Qwen4-35B-A3B-QAT/tree/e11e2e06fdaf60fa7384c17bf24e22ae94f829cd)
  changed 1,066 of 1,498 compared tensor payloads after joining split
  experts. Vision and MTP matched the previous revision.
- [Ar4ikov AWQ](https://huggingface.co/Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16/tree/aa7f894d9af58db35e1a9ca69ffc715ebbce4ac2)
  used asymmetric INT4 experts in groups of 128. All 31 MTP tensors
  differed from the installed model. The model allocation per GPU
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
| Transformers with installed QAT weights | 4.11219 | 0.058989 | 5,689 |
| Cordite installed QAT | 4.11383 | 0.059843 | 5,679 |
| Cordite December 30 QAT | 4.16616 | 0.044862 | 5,700 |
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
| Installed QAT | 7,506 / 224 | 10,803 / 245 | 10,659 / 247 |
| December 30 QAT | 7,465 / 256 | 11,293 / 233 | 11,094 / 246 |
| AWQ | 7,900 / 205 | 11,561 / 215 | 11,390 / 215 |

The first driver treated EOF after the last response as a parse error.
The table uses clean runs. The earlier 8K measurements were 11,421 /
248 for installed QAT and 11,097 / 214 for AWQ. For each of those two
checkpoints all 94 saved outputs matched on repeat, including 12
sampled sequences, two trajectory score arrays and 80 per-history
metric arrays. Timing variation exceeds some of the prefill gaps.

Each checkpoint matched all 130 cold versus cached full-vocabulary
score rows at ten prompt lengths from 8,191 to 62,975. With the same
target random draws, six draft-assisted generations per checkpoint
matched target-only output through EOS or a 1,024-token cap. The
[resident regression](RELEASE_CHECKS.md) also passed on installed QAT
across 13 boundary lengths, 169 score vectors and 1,664 draws.
In 36 default-sampling generations across the three models, two
synthetic prompts and six seeds, all closed reasoning within 8,192
tokens. None repeated a 64-token reasoning span. Shorter paraphrased
loops can evade this check. These trials do not grade answer quality
or measure agent success.

### QAT revisions on the extended sample

We reran both QAT releases in Cordite on all 635 histories of the
[extended sample](BENCHMARKS.md#extended-distribution-protocol).
Each domain contributes 20,480 targets. We recomputed Transformers
5.27.1 eager BF16 scores with a padded batch budget of 24,576 tokens
and checked the full 248,320-token vocabulary against each native run.
We forced the continuation one token at a time, without prefix hits or
drafts. Every target's negative log-likelihood matched the previous
run for both BF16 and the installed QAT. AWQ only ran on the pilot.

| Model | PPL | Mean KL from BF16 | Mean TV | Top-token differences vs BF16 | Correct next tokens |
|---|---:|---:|---:|---:|---:|
| Transformers original BF16 | 3.41820 | 0 | 0 | 0 | 75,917 |
| Cordite installed QAT | 3.37364 | 0.052705 | 0.05870 | 6,586 | 75,922 |
| Cordite December 30 QAT | 3.43642 | 0.040788 | 0.05091 | 5,718 | 75,815 |

| Domain | Installed PPL | Dec 30 PPL | Installed KL | Dec 30 KL |
|---|---:|---:|---:|---:|
| Wiki | 7.31684 | 7.46413 | 0.071691 | 0.054762 |
| C4 | 12.17361 | 12.31911 | 0.047367 | 0.036317 |
| Python | 1.89498 | 1.93435 | 0.103700 | 0.072848 |
| Tool calls | 1.05907 | 1.06781 | 0.005086 | 0.005564 |
| GSM8K solutions | 2.44467 | 2.52316 | 0.035681 | 0.034450 |

The new release tracked BF16 more closely on average. It assigned less
probability to the supplied text on average in each domain. Tool-call
KL rose slightly, while correct tool tokens increased from 20,206 to
20,217. These are fixed next-token tests. We did not run an agent
benchmark or establish a change in reasoning-loop frequency.

We resampled whole histories with replacement within each domain,
using the same draws for both models, 10,000 replicates and NumPy
`default_rng(1231)`. The paired 95% percentile intervals for the new
revision relative to the installed one were +1.53% to +2.21% for PPL,
−0.01368 to −0.01021 nats for mean KL and −0.2124 to +0.0010 percentage
points for next-token accuracy. The accuracy interval includes zero.
These intervals reflect variation across the sampled histories only.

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

On December 30 the [full scan](RELEASE_CHECKS.md#lossless-bf16-cache)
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
real sample needed it for 10 of 131,072 rows. Given the earlier full
scan, the entire payload including the same 213,000 raw exceptions
would occupy **28,375,162,368 bytes (26.43 GiB)** with 75.34 MiB left
in 26.5 GiB. The later full-table inference test confirmed the payload
size. CUDA registration, model state and process memory need additional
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
including both local destinations in all 1,944 replay cases. An earlier
build of the same decoder also passed 9,437,184 synthetic boundary
rows including 1,396,891 spills and 4,432,611 raw exceptions. See
`warp_unpack_2026_12_30` in the [aggregate data](3090-nvlink.json).

A follow-up boundary sweep passed **33,554,432 synthetic rows** across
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

All 1,944 comparisons passed with the updated counters. We excluded
an exploratory build that retained old counts when caching was disabled.
The test checks full row IDs for each copy as well as both outputs
against sampled BF16 rows. The original replay also passed 648 checks
after this change. The experiment uses the same sample and single GPU
limitations as above. It does not change the serving path.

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

## Tool arguments at a prefill boundary · 2026-12-28

The synthetic `tool_label_fixture` in [tests/workloads.py](../tests/workloads.py)
offers four client functions with a required object-valued progress label.
No functions were executed. On two SM86 peers with 8,192-row tensor
prefill, BF16 KV and the QAT checkpoint, the prompt rendered to 848
tokens. With seed 264, temperature 0.7, top-p 0.8, top-k 20 and
`speculative_rejection=false`, raw generation produced three array
labels in 168 tokens. The same IDs appeared with cache bypass and on
two cached repeats. The first 75 IDs matched in four- and six-request
batches with zero speculative rounds. The Chat parser returned arrays
before the opening-delimiter constraint was added.

To isolate the boundary, append the first 44 through 52 raw generated
IDs to the original tokenized prompt and greedily decode to total
length 901 with cache bypass. Verify all IDs up to position 899 against
the original run. At zero-based position 900, the first label began
with `[` for prefill lengths 892–895 and `{` for 896–900. The graph
partition changes from 512 + 256 + 64 plus a scalar tail to 512 + 256 +
128 plus any tail. This observation is independent of sampling
randomness. Tensor and scalar execution can round differently. These
checks do not isolate a kernel defect or establish numerical parity
with another runtime. The tool constraint limits the opening delimiter
in the API and leaves raw generation available for comparison.

### Per-layer comparison with Transformers

The [offline comparison](RELEASE_CHECKS.md#per-layer-inference-comparison)
failed the same-checkpoint greedy prediction check. It ran 35,980
input tokens in 68 cases on two SM86 peers. Ten of the cases split the
same 900 tokens at different prefill lengths, leaving 59 unique histories.
The reference used PyTorch 2.14.1+cu130 and Transformers 5.19.0 with eager
attention and experts, reference convolution and gated delta operations,
and right-padded batches of up to 8,192 tokens. Each run used original
BF16 engram rows. Both native paths disabled prefix reuse, speculative
decoding and tool constraints. The comparison measures one prediction
at the last real input position per case.

Each cell counts **different greedy predictions**. These are controlled
comparisons, not estimates of the error rate on user conversations.

| Pair | Plain (12) | Tool prompt (12) | Truncated prefix (18) | Inside a call (16) | Label splits (10) | All (68) |
|---|---:|---:|---:|---:|---:|---:|
| Native scalar vs native Tensor Core | 0 | 0 | 5 | 2 | 5 | 12 |
| Transformers QAT vs native scalar | 1 | 0 | 8 | 1 | 0 | 10 |
| Transformers QAT vs native Tensor Core | 1 | 0 | 7 | 3 | 5 | 16 |
| Transformers BF16 vs Transformers QAT | 3 | 2 | 5 | 5 | 0 | 15 |
| Transformers BF16 vs native Tensor Core | 2 | 2 | 7 | 2 | 5 | 18 |

The two native paths produced bit-identical full logit vectors on 19
cases. Neither matched Transformers QAT bit for bit on any case.
Across the 68 cases, the mean relative L2 difference between native
Tensor Core and Transformers QAT residuals was 0.0128 at layer 0 and
0.2446 at layer 39. The mean number of common experts fell from 7.62
to 6.85 out of eight. The largest total variation distance inside a
call was 0.9845. Looking only at which function the model starts to
write would miss the differences later in the call.

On the fixed label history, scalar execution gave identical logits
at all ten splits. The Tensor Core runs with prefill through 895 tokens
matched the 848-token split exactly. At 896 tokens the last position's
residual already differed at layer 0 (relative L2 of 0.001765). Expert
selection first changed at layer 3 (relative L2 of 0.028888). By layer
39 the difference reached 0.283424 and the largest absolute logit
change was 4.9093. Indices start at zero.

At that position both Transformers references ranked the object opener
(ID 4754) above the array opener (ID 1143). The following gaps subtract
the array logit from the object logit. Transformers evaluated the common
history once per checkpoint. All five negative results came from one
native graph partition.

| Path | Prefill 848 and 892–895 | Prefill 896–900 |
|---|---:|---:|
| Transformers BF16 | +8.3750 | +8.3750 |
| Transformers QAT | +3.7500 | +3.7500 |
| Native scalar | +0.4370 | +0.4370 |
| Native Tensor Core | −2.2378 | +5.1886 |

These measurements localize a prediction change before the sampler.
They do not identify a faulty operation. The original native router kept FP32
scores and resolves ties by expert ID. The reference projects to BF16
before softmax and top-k. The output projections also return different
precisions (native FP32, reference BF16). A useful next comparison is
to hold the input to each layer-0 operation fixed and measure the
attention output and router scores on either side of BF16 rounding.

### Rechecking the same histories after arithmetic changes

Using the same synthetic inputs and checkpoint, the first attention
mixer matched on all 2,048 channels at the last position of the label
case. One of the first 1,024 query projection channels differed. In
the first 2,048 recurrent output channels, the initial build differed
on 1,132. Rounding the convolution before SiLU and rounding the update
strength to BF16 reduced this to 62 in the first candidate. The relative
L2 difference in the gated normalization output fell from 0.00484 to
0.00054. These probes include the effect of earlier positions.

The table shows separate trials on the same SM86 pair. Each change
after the first row includes the BF16 boundaries for convolution,
gating, attention and expert routing, products and accumulation.
The column-order change restores the input order of dense cuBLAS
projections. The recurrence change forms the prediction before
subtraction, separates query normalization from scaling, rounds the
FP32 outer product before state addition and uses division for SiLU.

| Build | First-layer expert sets changed | Greedy changes outside label splits / 58 | Greedy changes on splits / 10 | Mean total variation / 68 |
|---|---:|---:|---:|---:|
| Original | 24 | 11 | 5 | 0.1935 |
| BF16 boundaries | 3 | 10 | 5 | 0.2047 |
| With column order | 4 | 11 | 0 | 0.1250 |
| With recurrence changes | 4 | 12 | 0 | 0.1594 |
| With both | 4 | 11 | 0 | 0.1144 |

All comparisons above use the original 8,192-token reference batch
limit. Reducing only that limit to 4,096 changed eight predictions
within Transformers itself. Two were inside partial calls where
Transformers changed from an array to an object. The reference
object-minus-array gap on the fixed label history increased from
+3.75 to +7.875. Both reference runs preferred the object.

The combined build disagreed on 11 of 68 cases with the original
reference and 10 with the smaller batches. On the 60 cases where both
references agreed, the original native build differed on ten and the
combined build differed on five. The full 68-case check still fails.
No scores or cases are excluded from that check. The five fewer
mismatches with the original reference all come from repeated splits
of one history. The remaining 58 cases changed which predictions
disagreed, with mean total variation falling from 0.1494 to 0.1306.

The combined candidate's object-minus-array logit gaps were +5.2413
and +8.5897 across the two partitions. Its raw HTTP replay reproduced
all preceding tokens and chose the object on all nine splits from
892 through 900. Fresh generation moved the boundary to position 885
and also chose the object across all nine splits. The client test
passed 24 streams, 41 calls, 11 parallel streams and two mock-result
turns. A separate recurrence-only trial failed one stream and still
chose an array in its fresh raw history. Passing the fixed fixture
alone would have missed this.

For a timing check, run an isolated eight-slot server with vision,
long KV available, 512 MiB of host rows and no GPU row cache. After
one warmup, issue five identical 8,192-ID requests with cache bypass,
64 new tokens, seed 42, temperature 1, top-p 0.95, top-k 20 and EOS
ignored. Input ID at offset `i` is `1000 + (7919 * i + 1) % 30001`.
Prefill uses the median server time to first token. Decode measures
63 tokens over client wall time minus that first-token time.

| Build | Prefill tokens/s | Decode tokens/s |
|---|---:|---:|
| Original | 11,456.8 | 163.49 |
| Combined | 11,029.5 | 196.11 |

Prefill fell 3.7%. Restoring dense column order adds copies inside
the prefill graph. This trial did not isolate their cost. Generated
IDs and speculative acceptance can differ across builds, so these
decode rates do not establish a general speedup. Appending two tokens
to a 16,383-token input reused 8,192 tokens. The exact repeat reused
16,384. All 64 output IDs matched fresh inference within each build.

### Full Qwen4 MoE comparison and prefill layout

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
Each row below compares the **same 59 histories**. A history counts
as different if any prefill split gives a different greedy prediction.
The last column averages total variation over splits within each
history, then over histories.

| Reference | Comparison | Different splits / 68 | Different histories / 59 | Mean TV / 59 |
|---|---|---:|---:|---:|
| Original BF16 | Original native | 18 | 14 | 0.19412 |
| Original BF16 | Revised native | 18 | 9 | 0.19215 |
| Original BF16 | Transformers QAT | 21 | 12 | 0.21166 |
| Transformers QAT | Original native | 16 | 12 | 0.14334 |
| Transformers QAT | Revised native | 11 | 11 | 0.13352 |

The revised native run differed from BF16 on zero plain prompts, one
tool prompt, three truncated prefixes, four partial calls and all ten
splits of the label history. Including all ten as independent cases
raises mean TV against BF16 from 0.23624 on the original build to
0.29433. Against Transformers QAT it falls from 0.18453 to 0.11620.
First-layer relative L2 against QAT fell from 0.01279 to 0.00406.
The final layer fell from 0.24470 to 0.21122. **Exact parity failed.**
No full logit row matched the same-weight reference bit for bit.
The change in the number of matching histories does not establish
accuracy on unseen tasks.

The fixed 900-token input ends immediately before the required object
value for a synthetic client tool. The following values subtract the
array logit from the object logit. Each single-history run used the
same full forward with a batch of one and no padding.

| Transformers 5.27.1 weights | Batched | Single history |
|---|---:|---:|
| Original BF16 | −3.375 | −5.000 |
| Restored QAT | +10.375 | +2.250 |

Both BF16 runs ranked the array first. The original model can prefer
a schema-invalid delimiter in this fixture before sampling. The
revised native QAT run chose the object at all ten splits. The older
5.19.0 comparison above used a different implementation and batch
shape. It cannot isolate why those BF16 results differ. Keep raw
inference comparisons separate from API tool conformance tests.

The separate `--wide` suite covers the 1,024-token shared expert split
and the 2,048-token fused mixer. Each of eight histories runs with and
without a one-token tail. Both Transformers checkpoints agreed on all
eight greedy predictions. Native prefill matched 15 of 16 cases against
each checkpoint. With 2,047 tokens of prefill and one teacher-forced
token it favored the array by 0.50859 logits. With all 2,048 tokens in
prefill it favored the object by 4.328. The QAT reference favored the
object by 1.875 and BF16 by 7. The two native runs first differed in
their final-position residual at layer 0 and in their selected experts
at layer 20. This raw split sensitivity persists even though the API
tool tests passed.

### Isolating the first decoder layer

For the 900-token synthetic tool history, the [operation test](RELEASE_CHECKS.md#identical-inputs-at-layer-zero)
supplies each CUDA operation with the same inputs used by Transformers
5.27.1 with restored QAT weights. It checks a single rank. The prefill
row includes convolution and delta together. The separate delta row
starts after the reference convolution. Projection tests here use the
scalar dot products. Production Tensor Core GEMMs can round differently.

| Output | Different elements / total | Relative L2 |
|---|---:|---:|
| Attention RMS | 104 / 7,372,800 | 0.00000558 |
| Mixer down and SiLU | 494 / 230,400 | 0.00005039 |
| Injection projection | 0 / 3,600 | 0 |
| Mixer up and reduction | 31 / 1,843,200 | 0.00000986 |
| QKV projection | 4,926 / 3,686,400 | 0.00012210 |
| Prefill convolution and delta | 1,034 / 1,843,200 | 0.00007655 |
| Convolution and SiLU | 0 / 3,686,400 | 0 |
| Scalar delta | 1,034 / 1,843,200 | 0.00007655 |
| Gated normalization | 1 / 1,843,200 | 0.00000085 |
| Output projection | 3,114 / 921,600 | 0.00017476 |
| Residual injection | 0 / 7,372,800 | 0 |
| Router scores after BF16 rounding | 138 / 230,400 | 0.00014227 |
| Expert IDs | 0 / 7,200 | 0 |
| Expert weights | 0 / 7,200 | 0 |

On identical logits, the selected experts and their weights matched
at every position. Upstream projections can still change those logits.
The largest relative error in this probe was in the output projection.
These isolated differences do not establish which operation changes
the final token. A candidate kernel also has to improve end-to-end
results on new histories and pass the performance controls.

### Keeping a 32-token tail on Tensor Cores

The next test used the same Transformers full forward, software versions
and 32,768 padded-token cap. An aligned continuation after at least 64
positions can now use a 32-row graph. Each GPU scores 16 index queries.
The new device check compares both halves against the existing 32-query
kernel, including the causal cutoff. This leaves standalone short prompts,
decode, sampling and checkpoint precision unchanged.

We first tried the 32-row graph even at position zero. The separate
`--tails` suite exposed a regression on its 16 short controls. Greedy
disagreements rose from two to three against restored QAT and from four
to six against the original BF16 model. We kept those prompts on the
existing scalar path. On the 16 longer tool prompts, mean total variation
fell from 0.10945 to 0.06612 against QAT and from 0.25968 to 0.23091
against BF16. The number of greedy disagreements stayed at one and
three respectively. The QAT miss moved to another prompt. These inputs
informed the choice of graph policy, so they are no longer an independent
estimate of generalization.

The rebuilt engine matched the separate experiments bit for bit on
their applicable cases, including all sampled residuals, expert IDs
and logits. This table counts greedy next-token differences. The
original BF16 and restored QAT references agreed on all 16 wide cases
in the earlier run. We reused those BF16 winners and reran the other
two suites with the original checkpoint.

| Suite | Cases | QAT before | QAT after | BF16 before | BF16 after | Mean TV against QAT before → after |
|---|---:|---:|---:|---:|---:|---:|
| Default | 68 | 11 | 11 | 18 | 18 | 0.11620 → 0.11879 |
| Wide | 16 | 1 | 0 | 1 | 0 | 0.08503 → 0.07141 |
| Tails | 32 | 3 | 3 | 7 | 7 | 0.11068 → 0.08902 |
| All splits | 116 | 15 | 14 | 26 | 25 | 0.11038 → 0.10404 |

For the 2,047-token prefill plus one forced token, the object now leads
the array by 3.554 logits. Full prefill still gives a lead of 4.328.
All ten splits of the 900-token history still pick the object. Against
BF16 those ten splits account for ten misses on one history. Overall,
14 of 99 distinct histories have a miss against restored QAT and 16
against BF16. Mean TV per history against QAT fell from 0.12222 to
0.11608. On the default suite alone it rose from 0.13352 to 0.13681.

Every same-weight residual sample already differed at layer 0. Across
116 cases the mean relative L2 error was 0.00418 there and 0.22318 at
layer 39. The previous values were 0.00417 and 0.22266. The selected
expert sets differed in 8 and 65 cases at those layers respectively.
One of the 14 greedy differences was a tie in the reference. Rounding
the final native logits to BF16 offline left all 14 differences in place.
No complete logit row matched. The full parity check still fails.

On the earlier 84 cases, changing the packed expert projection order
and accumulation increased same-weight greedy disagreements from 12
to 20. Changing residual RMS reduction order increased them to 19.
Both trials brought back wrong object delimiters. We discarded both.

We timed the previous prepared layout and the tail change on loopback
with eight slots, long context and vision available, 512 MiB of host
rows, GPU rows off and prefix reuse bypassed. Each cell shows median
tokens/s after one warmup and nine measured runs. For prefill we used
one greedy output token and divided input length by server time to
first token. For decode we used the repeating 1,024-token control
described below. All 192 greedy output IDs matched. The first comparison
used separate trials with other tests in between. The repeat timed
the candidate first and the previous build immediately afterwards.

| Workload | Previous | Tail change | Tail change repeated | Previous repeated |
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
uses the added graph. These timings cannot exclude a small regression.
The first capture of a new graph width is outside the timed runs.

### Reusing prefill storage

The first optimization makes prefill write the activations in
checkpoint order and restores plane-compressed weights directly into
that order. It prepares attention output weights during plan setup.
The second combines routed input packing with the shared expert copy.
The third also prepares the short-tier mixer down projections and
router weights once per plan. It uses the existing memory budget by
overlapping buffers with disjoint lifetimes. See the
[workspace layout](ARCHITECTURE.md#what-is-resident).

The first layout matched the earlier combined arithmetic candidate
bit for bit on all 68 original cases. The second and third matched
the first on all 84. This comparison covers each sampled residual,
expert selection and logit. The revised engine and Transformers
still use different accumulation orders.

On the same SM86 pair we repeated the earlier loopback test with
eight slots, long context and vision available, 512 MiB of host
rows, the GPU row cache off and cache bypass. For each input length
we used the same synthetic ID formula and 64-token sampling parameters
as above, with one warmup and nine measured requests. A separate
decode control repeats the four IDs 1000, 777, 7129 and 482 for a
total of 1,024 input tokens and requests 192 greedy output tokens.
The decode measurement excludes the first token. We checked the
returned token sequences before comparing decode rates.

| Median tokens/s | Original | Revised | Change |
|---|---:|---:|---:|
| Prefill 1,024 | 9,864.5 | 9,902.0 | +0.4% |
| Prefill 2,048 | 10,914.6 | 10,852.1 | −0.6% |
| Prefill 8,192 | 11,259.6 | 11,479.8 | +2.0% |
| Greedy control prefill 1,024 | 10,786.4 | 10,682.8 | −1.0% |
| Greedy control decode | 364.94 | 365.09 | +0.04% |

The final pair ran the revised build first. Earlier runs of the
original build were as high as 11,456.8 tokens/s at 8,192. Treat
small differences as workload-specific. The earlier 3.7% loss at
8,192 did not recur. The shorter prompts still include slower
results. The 192 generated control IDs agreed across builds. On the
sampled inputs the two builds generated different IDs, so their
decode rates do not isolate changes in kernel speed.

## Prefix reuse on growing prompts · 2026-12-28

With four rotating snapshots, a succession of narrow tail graphs could
displace every full-width boundary. A separate issue let a short shared
header select an idle branch even when it had no reusable snapshot.
In an eight-slot CPU scheduler test with synthetic IDs, alternating two
8,223-token prompts that differ at offset 30 gave zero hits on return.
Selecting by usable snapshot restored 8,222 tokens on both returns.

The table compares the previous rotation with protecting the last full
graph while rotating the other three snapshots. The CPU test simulated
one append per fresh prompt with a fixed salt, identical leading IDs,
four snapshots and maximum graph width 8,192. Starting lengths ran
from 8,192 through 65,535 in steps of 17, giving 3,374 cases per row.
The final column counts cases where the new policy reused fewer tokens.

| Added tokens | Previous misses | New misses | More reused | Fewer reused |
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

## Shared KV and continuation cost · 2026-12-28

The early elastic scheduler admitted eight 100K prompts but stripped
growth room from the first two during promotion. Both replayed after
four outputs. That trial took 117.88 s. Preserving margins when the
larger layout has room avoided both replays.

At 8 × 131,068 input plus 32 output tokens, the first implementation
replayed 1,056,768 positions and took 249.00 s. Packing same-tier KV
directly on each device reduced replay to 139,264 positions and wall
time to 142.31 s. Six spans moved and one request paused. The early
trials used 512 MiB of host cache and the final trials used 26.5 GiB
warmed. The synthetic IDs yielded effectively all host hits. Compare
replay counts directly and treat timings as single observations across
different cache settings. See [the final measurements](BENCHMARKS.md#shared-context-under-load).

Checked byte-identical target logits for 189 vectors in each tier
during same-tier movement. The next eleven greedy tokens after one
live BF16 boundary crossing matched a fresh long replay. Neither result
implies numerical equivalence between BF16 and E5M2. A paused
continuation incurs a fresh prefill and may see different rounding.
The [scheduler tests](RELEASE_CHECKS.md#scheduler-pressure-tests)
also cover explicit client limits, the waiting threshold and disconnects.

## Live optimization log · 2026-12-28

The [projection sweep](DECODE_PROFILE.md#projection-sweep--2026-12-28)
reused activation loads across channels, kept the reduction tree and
tested three expert variants. The private verifier reached 820 sampled
code, 840 greedy code and 609 writing tokens/s with two drafts per
lane at eight streams. Three drafts were slower. The regular eight-row
graph showed no repeatable benefit, so its kernels are unchanged.

The [single-stream sweep](DECODE_PROFILE.md#why-single-stream-code-ranges-from-266-to-324-tokenss)
reproduced 324 tokens/s for the short Python fixture. At 16K it needed
115 speculative rounds versus 96 for the short prompt and ran at 266
tokens/s. The [32-row verifier](DECODE_PROFILE.md#eight-lanes-at-mtp-depths-two-and-three)
passed mixed rollback tests. MTP=3 trailed MTP=2 on eight sampled
code, greedy code and writing requests in both launch orders. Keep
the extra graphs private. The next useful target is a shorter
verification pass at the measured acceptance length.

**Tensor Core prefill now ships in the native server, graph CLI and
source archive.** It is the default on peer-connected SM86 devices.
Use `--scalar-prefill` for the previous path. The SGLang deployment
is separate and unchanged.

[QEngine source review and ideas for other models](QENGINE.md) tracks published claims separately.

See the [eight-way GPU profile](DECODE_PROFILE.md) for the matched HTTP runs,
per-kernel timings and the cost of verifying 24 rows with MTP=2.

### Second eight-lane verification sweep · 2026-12-27

The [expert queue and projection experiments](DECODE_PROFILE.md#reducing-idle-expert-blocks-and-projection-work)
reduced idle thread blocks while preserving all 272 full-vocabulary
checks. The fastest queue averaged 26.13 ms per round. Tiling the
output projection separately landed near 26.50 ms in a second sweep.
The combined prototype remains private. Its eight-way MTP=2 writing
throughput still trailed ordinary grouped decode. On [fixed seeds](DECODE_PROFILE.md#repeating-identical-sampling-seeds)
it delivered 757 code and 575 writing tokens/s in common decode versus
653 and 674 for the regular build. The regular scheduler
continues to use target-only decoding at three or more requests.

### Matched one-million-token run · 2026-12-27

[Full results and selector measurements](BENCHMARKS.md#million-token-comparison)
show a 2.12–2.16× improvement in native input throughput. Time to first token
fell from 320.47 to 148.04 and 151.39 seconds, versus 153.46 for SGLang.
Decode improved from 113 to 158–159 tokens/s, behind SGLang at 258. All runs
retrieved the correct record. This is a repetitive one-record lookup.

The first change replaces repeated tile sorts with an FP32 histogram
that refines crowded buckets without dropping candidates. Decode uses
the same selector. The second shares 16 keys across 32 prefill queries
and splits the queries between GPUs. Exchanging the 512 IDs saves both
ranks from scoring and selecting every row. The isolated changes saved
2.42 ms in selection on the exponential tail and 3.48 ms in scoring
per 256 queries at a million positions, before distributing the work.
There is no additional weight, activation or KV quantization.

### Grouping routed experts at eight requests · 2026-12-27

The [new decode path](../src/tensor/grouped.cuh) reuses packed expert
weights for up to four tokens at a time. On the [24 GiB workload](BENCHMARKS.md#eight-streams-compared-with-sglang),
writing held steady at 593 tokens/s, mixed reached 619 and code reached
631. The [GPU profile](DECODE_PROFILE.md#grouped-expert-results) includes
the fixed-seed comparison and the separate experiments with the 24-row
verifier. Grouping, retiled projections and a split mixer over NVLink
reduced the forced speculative round from 32.8 to 26.5 ms. Only
eight-way target grouping is enabled in the regular build.

### Target batching and eight-lane speculative verification · 2026-12-27

We reproduced the [earlier throughput gap](BENCHMARKS.md#eight-streams-compared-with-sglang)
and profiled four warm, eight-row CUDA graph replays with synthetic
distinct histories on two SM86 devices. Across both ranks, the largest
kernel shares of summed GPU time were 17.2% for the hyper-connection
down projection, 12.5% for the attention input projections, 16.8% for
all three packed expert gate types combined and 7.7% for the
hyper-connection up projection. The two boards execute concurrently.
These shares exclude storage stalls, CPU sampling, graph gaps and HTTP.

An unprofiled loop with 128 measured steps after 32 settling steps
took 12.70–12.74 ms per warm eight-row call, or 628–630 tokens/s before
sampling. To deliver 1,000 target-only tokens/s, a step including host
work must fit in 8 ms. Eliminating engram misses alone cannot do that.

The first build shared a BF16 weight load across four separate FP32
accumulators in the 8,192-wide down projection. It also combined
independent engram reads into one worker dispatch. Warm replay reached
648–649 tokens/s with 64 threads per block. We then swept 32, 64,
128 and 256 threads and groups of one, two, four and eight. A separate
projection microbenchmark rotated matrices to exceed L2. Four rows
per warp with 256 threads took about 14.5 µs versus 22.3 µs for the
original 64-thread single-row kernel in the last sweep. The final
build uses that layout for eight-row calls only. Each lane still
performs the original FMA chain and warp reduction. No lower precision
or approximate expert routing was introduced. The two warm eight-row
rechecks took 12.19 and 12.35 ms (648–656 tokens/s). The new
[six- and seven-slot graphs](BENCHMARKS.md#independent-decode-graphs)
gave larger gains. A GPU regression fixture compared every logit at
three successive positions for widths six, seven and eight with
independent serial execution. All 63 vectors matched byte for byte.

**Prefill and solo regression check.** With 512 MiB of host rows
and no GPU row cache, the updated binary ran the width sweep followed
by [the prefill fixture](../tests/prefill.py). The saved pre-change
executable then ran the same prefill fixture. The two output ID digests
matched, including seeded generation, interleaved requests, cached
prefixes and the long KV reservation test. The old and new warm medians
were 10,719 and 10,626 tokens/s on three varied 16K prompts. Median
384-token solo rates went from 198.31 to 198.32 for writing and
257.28 to 258.00 for Python. These are individual long-prompt fixtures.
The first prefill pass was 2,186 tokens/s on the updated build and
10,185 on the saved binary run afterwards. Startup was 98 and 12 s
respectively. The launches had very different file cache histories.
No inference about first-use speed follows from that comparison.

**Batched MTP experiment.** The private prototype ran one or two full
BF16 draft steps across eight slots, then verified 16 or 24 rows in
one target pass. Recurrent kernels advanced only the rows of their own
sequence. Each request selected its own rollback state, successor and
saved target hidden state. The saved inputs occupied separate workspace
rows beyond the longest verification. Four rounds with mixed acceptance
and permuted slots matched all 272 serial score vectors byte for byte
(248,320 FP32 scores per vector, short BF16 KV). This checks the replay
math on the fixture. It does not prove equivalence of stochastic samples.

All variants below used the first 64-thread build, 512 MiB of unfilled
host row capacity, GPU rows off, vision, the long KV allocation and
the [eight-stream workload](RELEASE_CHECKS.md#eight-stream-comparison-with-sglang).
Three bursts per cell, fresh KV, normal rejection sampling and no fixed
seeds. Each cell gives aggregate tokens/s in common decode / wall time.

| Eight concurrent streams | Writing | Mixed | Code |
|---|---:|---:|---:|
| Target only | 537 / 508 | 564 / 529 | 583 / 543 |
| Prototype, speculation disabled | 542 / 513 | 524 / 494 | 591 / 550 |
| One draft per lane | 470 / 439 | 562 / 502 | 616 / 551 |
| Two drafts per lane | 389 / 366 | 505 / 449 | 605 / 533 |

The prototype control first ran with a misplaced configuration key.
We confirmed the actual speculative runs by counting verification
rounds. With two drafts, sampled 128-round windows near the end of the
code run emitted about 2.76 tokens per lane per round. The larger
verification pass, draft KV rebuild and two vocabulary projections
still cost too much. Writing paid the largest penalty. The best code
wall rate was within 1% of the prototype control. The extra graphs
cost roughly 6 MiB per GPU in sampled free memory.

The released scheduler keeps adaptive solo drafting and a depth cap
of two for two active requests. Wider independent batches keep the
target-only path. Adding a configuration switch for the prototype
would expose an unproven trade-off for normal traffic. Future work
should reduce the cost of verification and proposal heads before
extending speculative coverage. The older SGLang numbers include a
different implementation and row-cache policy.

### Terminal checkpoint replay · 2026-12-27

The [new HTTP benchmark](BENCHMARKS.md#automatic-prefix-reuse) addresses
the discontinuity below. Save the original graph partition and the final
group of target hidden states. Recompute the LM head for a repeat, repair
draft KV and the pooled index key on append, and use the last pre-decode
state for scalar tails. Exact 16K repeats took 1.87 ms median. A one-token
extension took 15.15 ms in the branch test. Grouping short tails dropped
one 16-token extension from 65.96 to 39.96 ms. The edit at token 12,000
still reprocessed 8,192 tokens. Changing graph width to cover that case
would need new numerical comparisons. Two KV tiers passed the
[score checks](RELEASE_CHECKS.md#terminal-checkpoint-verification).

Cold-prefix throughput on a warm server was 10,747.5 tokens/s
bypassing cache and 10,725 saving snapshots in six alternating pairs.
In separate launches we saw a larger 3.3% difference between old
and new binaries. See [measurement limits](BENCHMARKS.md#cost-on-a-fresh-prefix).

### Prefix checkpoint boundary · 2026-12-27

[Exact-repeat timing](BENCHMARKS.md#exact-repeats-around-the-16k-boundary)
shows a sharp discontinuity. A 16,384-token prompt reprocessed 8,192
tokens in 754 ms. At 16,385 it reprocessed one token in 7.29 ms.
This earlier run motivated separate replay and continuation paths. A
terminal state suitable for a repeated prompt may need different draft
state for a changed successor. Validate fresh-versus-replayed outputs
and measure cold prefill before changing the graph partition.

### Concurrent serving and readiness · 2026-12-27

The [HTTP benchmark report](BENCHMARKS.md) and [aggregate
observations](3090-nvlink.json) cover the current Tensor Core build.
Older entries below document earlier binaries and experiments. In
particular, scalar hot-row capacity and historical release gates should
be read in the context of the build tested at the time.

With 24 GiB of warmed CPU rows, vision, MTP, eight slots, long KV
enabled and GPU rows off, two cold starts took 108 and 152 seconds.
Storage cache state was uncontrolled. Median aggregate HTTP rates at
1, 2, 4, 8 and 10 concurrent callers were 235, 223, 373, 496 and 344
tokens/s. Eight-way achieved a real target-only batch of eight. The
two-way result merits measuring draft verification against target-only
decode in a matched trial. This sweep alone cannot select a better policy.

A 16K prefill paused other streams for up to 795 ms. That matches a
single 8,192-row graph at about 10,600 tokens/s. The scheduler can only
yield between chunks. Test smaller chunks specifically while an existing
stream is active, including effects on graph memory and checkpoint reuse,
before changing the default. A repeat, append and late edit each saved
8,192 of about 16K input tokens when using a matching nonempty salt.
All three matched independent controls. A separate mixed workload
matched 21,024 seeded text tokens with speculative rejection disabled.

Sustained single-stream raw completions measured 202.79 writing and
291.64 code tokens/s. The code gate failed. An idle machine, a small
prompt and a 256-token burst do not predict performance on the full
48-stream suite. No accuracy or precision settings were changed
to improve the reported rates.

A [full-window run](BENCHMARKS.md#full-window-retrieval) processed
1,048,544 fresh input tokens with 32 reserved for output. The first
word identified the middle record correctly after 347.47 seconds,
or 3,018 input tokens/s with E5M2 KV. The following short chat passed.
This separate test used repetitive filler with 512 MiB of CPU rows.
It verifies the earlier untested full prefill for one synthetic case.

### Moving Tensor Core prefill into the server · 2026-12-27

The 11,454 tokens/s result below came from a separate single-sequence
CLI. The scalar server was still processing 32 tokens at a time.
The new server and graph CLI share the SM86 prefill kernels and a
separate decode workspace. Use [the serving guide](SERVING.md) for
the active limits and [the paired checks](RELEASE_CHECKS.md#paired-difficult-question-subsets)
for reproduction.

#### What changes in the execution path

- Capture power-of-two CUDA graphs from 64 to 8,192 rows for short
  requests on CUDA peers. Tensor Cores handle the dense and packed
  expert projections with BF16 operands and FP32 accumulation. The
  existing expert scales, zero points and BF16 engram rows are retained.
  Each GPU owns complete alternating experts. Small tails, independent
  decode and speculative verification read the same rearranged weights.
- Keep the two FP32 partial reductions for each down projection. The
  order of floating-point additions can still change routing and
  sampled continuations. There is no bitwise compatibility claim.
- Apply the request's KV base offset and vision positions to the
  attention, index projection, score selection and draft writes. Import
  and export the recurrent state of only the scheduled slot. A wide
  graph starts and ends between groups of four. Every compressed key it
  needs from an earlier group already lives in the KV pool.
- Save a recurrent checkpoint at eligible graph boundaries for explicit
  salts. Stop reusing a prefix before any changed graph width, even
  with identical text. The successor check for draft KV still applies.
- Overlay the BF16 plan on reserved long KV storage. Leave the rest for
  engrams and report the effective capacity. This earlier layout assumed
  each long reservation exceeded a quarter of the pool and supported
  three. It drained active jobs before changing precision. The current
  [eight-lane scheduler](ARCHITECTURE.md#queueing-and-reuse) supersedes
  both restrictions.
- With the GPU engram cache off, read the next host chunk while the
  graph runs and verify its entire hash dependency span before reuse.
  With the GPU cache on, stage each 32-token group directly into the
  prefill workspace, including cross-card writes in sharded mode.
  This path still pays a host synchronization cost per group.

#### Paired quality results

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

The new default tied SGLang on accuracy but gave the correct answers
less probability on average by log score. Its choice NLL rose by 0.082
nats. The native scalar comparison holds the weights and scheduler
fixed and also changes how experts are distributed. The BF16 comparison
changes both checkpoint and implementation. It cannot isolate the effect
of quantization. The intervals describe sampling variability for this
question mix. These are custom subsets with direct ranking. They do not
measure free-form reasoning, writing quality, coding pass rates, long
agent runs or repetition. Neither the win on this mix over the original
checkpoint nor the tie with SGLang establishes general equivalence.

#### Fixed 8K-prefix continuations

A second comparison scored 256 positions after 8,192 tokens from each
of two sources, project prose and CUDA code. Every path consumed the
same known suffix even when its top prediction differed. Native trials
used target-only graph generation. The reference SGLang server reported
input log probabilities. This measures one batch prefill in SGLang
against incremental continuation in the native engine. Rebuilding
fixtures from edited sources will change the exact numbers.

| Path | Prose NLL | Code NLL | Combined NLL | Hits / 512 | Top choices differing from native Tensor Core |
|---|---:|---:|---:|---:|---:|
| SGLang | 1.37458 | 1.26181 | 1.31820 | 358 | 38 |
| Native scalar | 1.37859 | 1.26374 | 1.32117 | 357 | 27 |
| Earlier fast CLI | 1.39207 | 1.24482 | 1.31844 | 359 | 0 |
| Native Tensor Core | 1.39207 | 1.24482 | 1.31844 | 359 | 0 |

On these inputs all 127,139,840 FP32 logit values matched the earlier
fast CLI exactly. Relative to SGLang, perplexity was 0.025% higher
pooled. The prose result was worse and code better. Relative to native
scalar, perplexity was 0.27% lower and mean total variation was 0.0313.
Almost all FP32 values changed relative to scalar. The original BF16
checkpoint was evaluated on the question set above only in this round.
See [earlier BF16 continuation tests](#fixed-continuation-comparison)
for a different, shorter sample.

#### HTTP throughput and validation

The [HTTP prefill check](RELEASE_CHECKS.md#tensor-core-http-prefill)
uses the three historical inputs. At each position i use
`1000 + (i * 7919 + seed) % 30001` with seeds 0, 1 and 2. Each
request contains 16,384 tokens and requests 16 outputs. The rate pools
49,152 tokens per round using the scheduler's time to first token.
This excludes HTTP transport, tokenization and model load. Each input
runs four times with fresh KV. The first pooled round includes the
first use of the wide graph. The server enabled MTP, eight slots, vision,
long KV and a 512 MiB on-demand host cache. No images were in the speed
inputs. The CUDA peers had NVLink.

| Server variant | First pass | Warm 1 | Warm 2 | Warm 3 | Median warm tokens/s |
|---|---:|---:|---:|---:|---:|
| Tensor Core, host lookahead | 1,281 | 11,108 | 11,069 | 11,024 | 11,069 |
| Extra graphs for the first 20,480 positions, rejected | 8,655 | 10,873 | 10,837 | 10,790 | 10,837 |
| Tensor Core, NVLink-sharded GPU rows | 7,045 | 10,832 | 10,752 | 10,726 | 10,752 |

Host lookahead reached 96.6% of the earlier 11,454 CLI rate and 15.5
times the historical scalar server's 712. That is about 1.48 seconds
per warm 16K prompt. In the first pooled round it took about 12.8 seconds
per prompt. The OS file cache was uncontrolled and carried over between
builds. All three used a fresh in-process cache. Do not attribute
differences in the first column to the GPU cache or to graph capture
alone. The historical 8,597 SGLang rate used a larger host cache and
different server timing. None of these rates measures a fully cold disk.

The rejected change bounded the sparse index grid for large chunks near
the start of the sequence and used the histogram selector for medium
lengths during decode. This needed additional graph shapes. Its warm
prefill dropped 2.1% in this pair. The sharded trial requested 3,341
MiB per card, got 656, and stored 475,874 distinct rows after the three
varied prompts. It ran 2.9% slower than host lookahead on warm prefill.
The extra staging steps can outweigh avoiding host lookups. Its benefit
on other access patterns depends on the checkpoint read cost.

For two additional raw prompts we replaced the end of a synthetic
16K input with the first writing and Python prompts from the baseline.
Each produced 384 tokens three times at temperature 1, top-k 20, top-p
0.95 and seed 42. The table uses the median reported completion rate,
excluding the first token. The initially slow host-cache runs measured
119.4 and 174.4 tokens/s. These individual fixtures do not establish
a sustained decode rate or replace the 16-prompt release test.

| Variant | Writing tokens/s | Python tokens/s |
|---|---:|---:|
| Host lookahead | 199.3 | 259.2 |
| Extra graphs, rejected | 203.7 | 264.8 |
| NVLink sharding | 198.4 | 258.0 |

The first attempt at the port failed on a misaligned 16-byte expert
store in the scalar tail. Align the shared workspace and require the
offset at compile time. Compute Sanitizer memcheck then reported zero
errors on the first two cases and the answer scores matched the rerun.
All benchmark results here use the corrected layout.

The server tests checked seeded replay, exact cache hits at 64, 128,
4,096, 8,192 and 8,193 tokens, sampled color retrieval,
and eight interleaved sequences with different lengths against
isolated outputs. The concurrency comparison disabled speculative
rejection to keep the random draws consistent. All of the varied 16K
input tokens ran through wide graphs. A 4,096-token request reserving
the full million-token window used 1,024-row E5M2 graphs, stopped
after one token, then returned to BF16. The host-only and sharded
runs both passed. Sampled minimum free VRAM was 467 / 1,360 MiB
and 465 / 1,358 MiB respectively. Neither hit a memory guard limit.
These samples cannot exclude shorter spikes or exhaustion on other
workloads. The integration checks ran with small host payloads.

A separate sharded API trial used 128 MiB of host rows. It passed
streaming and JSON responses on five routes, image colors and image
prefix reuse, tool calls, schema output, client disconnect and explicit
cancellation. The eight-way short code check returned 768 tokens at
481.5 tokens/s aggregate including prefill. For the two short baseline
prompts, writing measured 221.1 then 243.2 tokens/s and Python 288.1
then 319.8. Two passes are a smoke check only. The server reached a
1,091 MiB RSS high-water mark. Vision was resident. Host cache size,
checkpoint activity and concurrency all affect that number.

Under the earlier fixed-budget policy, a **262,113-token** HTTP prompt reserved 32 output positions,
one token above the short-tier limit. It retrieved the correct record
at offset 131,046 using E5M2 KV in **42.756 s** to first token
(6,130 tokens/s), then passed the BF16 follow-up and restored the hot
tier. This fixture uses highly repetitive filler. It verifies the KV
boundary on a real prefill. It does not test a full million input
tokens, varied-document retrieval or production stability.

~~~sh
# Current scheduler needs actual long input for a guaranteed E5M2 start.
scripts/guarded.sh python3 tests/release.py retrieval --length 262144 --needle-percent 50 --hot-mib 3341 --shard-hot
~~~

The graph CLI passed 20 sequential requests in each of three modes
using `tests/prefix.py`. Target-only graphs, staged MTP with prompt
lookup and staged MTP with rejection each restored 6,464 tokens and
matched their own fresh outputs. The target-only and staged lookup
runs also matched each other.

## Earlier experiments

The following entries record the builds available at the time of each
measurement. References to a private CLI and a scalar-only server
describe the period before the integration above. The 3,341 MiB hot
cache capacity per card applies to the scalar layout.

### NVLink engram sharding · 2026-12-27

The native server can now [assign rows exclusively to RAM or one of
the two GPUs](SERVING.md#optional-nvlink-sharding). This is an
opt-in experiment on the scalar server. The private Tensor Core CLI
still uses host lookahead.

With 24 GiB of RAM payload and 3,341 MiB on each GPU, the unique
capacity ceiling is **30.525 GiB**, about 80% of the original 38.148 GiB
BF16 table. The full table still needs checkpoint access. This is a
capacity calculation. The test reserved both GPU shards, warmed RAM
and filled GPU slots on demand. A short sequence of API tests had only
4,635 GPU rows in use before switching KV layout.

Every host miss can use an empty slot in one of two eight-way sets,
one on each GPU. CPU hits retain their RAM ownership. The owning rank
publishes bytes to both temporary windows over the peer link, while
storing one persistent copy. There is no need to read a displaced GPU
row back to RAM. On the other hand, a shard full of old rows cannot
adapt. New entries then use the CPU LRU until a tier switch or restart.
This policy favors stable working sets. Warmup fills RAM only. Each GPU
tag needs four bytes, for the same total tag space as an eight-byte tag
on one mirrored copy. The second pinned transfer plan costs 132 KiB.

#### Deliberately small caches

We gave the server just 1 MiB of RAM payload and at most 1 MiB per
GPU, then repeated the same 576 synthetic tokens (9,216 row references)
four times with seed 871. The table gives medians of passes two through
four. The cards used NVLink. Prefix reuse was disabled.

| Mode | GPU hits | Host cache misses | Scalar prefill tokens/s |
|---|---:|---:|---:|
| GPU cache off | 0 | 9,177 | 788.3 |
| Mirrored | 1,006 | 7,967 | 796.0 |
| Exclusive shards | 7,943 | 9 | 801.1 |

The first implementation indexed both tiers by the row ID modulo
their set counts. It left 389 host misses per warm pass. Mapping IDs
independently and checking the other GPU on overflow cut this to nine.
The new layout filled 7,943 of 8,192 available GPU slots on the first
pass. The eight-lane phase reused a short span in each sequence and
had zero host misses on its second pass, compared with 6,818 mirrored.
The 21 full-vocabulary output buffers matched byte for byte in all
three modes, including after a round trip through long KV.

A host miss here means a request for checkpoint data. The OS can serve
it from the page cache. Physical reads were not counted or forced.
The 0.6% prefill difference between sharding and mirroring is small
enough to be noise. First-use, full-size and dynamic workloads can
behave differently.

#### Full-size server check

A separate loopback run used eight slots, vision, MTP, the long KV
allocation, 24 GiB of prewarmed CPU rows and 3,341 MiB per GPU.
Startup including warmup took 106.19 seconds. The test passed streaming,
JSON, tools, image formats, cancellation, eight concurrent requests and
a long reservation with forced early stop. It checked sharding before
and after returning to BF16. The long reservation does not represent
a million-token prefill.

| Measurement | Result |
|---|---:|
| Server RSS / anonymous RSS after concurrency | 25,956 / 25,731 MiB |
| Scope peak sampled anonymous memory | 25,766 MiB |
| Free VRAM on GPU 0 / GPU 1 at the lowest sample | 569 / 1,466 MiB |
| Scope high / hard limit / OOM events | 46,287 / 0 / 0 |
| Aggregate eight-request throughput including prefill | 522.6 tokens/s |
| Writing decode first / repeat | 234.32 / 247.68 tokens/s |
| Python decode first / repeat | 305.10 / 324.08 tokens/s |

The memory controller reclaimed pages at the 28 GiB soft threshold.
Keep the 29 GiB hard limit, swap disabled and room for file cache.
The decode probes use one 384-token fixture per category. They are
not sustained throughput measurements.

#### Matched scalar measurements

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
used only 11,904 distinct GPU rows combined. They show the cost of the
extra transfers on a small working set. Measuring sustained throughput
with both GPU shards full and frequent prompt changes remains open.

### Balancing the two cards · 2026-12-27

**The revised private CLI measured 11,454 tokens/s on warm 16K prefill,
3.3% above its matched control.** Time to first token dropped from
1.477 to 1.430 seconds. The 15,000 target requires another 338 ms
per 16,384-token input. The work uses the existing INT4/INT5 checkpoint,
BF16 engram rows and KV, and FP32 accumulations. The difference from
the public scalar path still needs separate evaluation.

#### Does one GPU always need less work?

The same 16K target-only profile produced very different GPU gaps.
On the last pass of the earlier trace, GPU 0 ran kernels for 1,284 ms
and GPU 1 for 1,412 ms. A fresh trace of the same executable gave
1,304 and 1,334 ms. The three warm gaps in the fresh run were 40, 30
and 30 ms. The two devices ran concurrently. The difference in summed durations overstates the
wall time available from perfect load balancing. Both were between kernels for only 10.6 ms
during the final 1,390 ms interval. This is a different measurement
from staged speculative time to first token below.

In a screening run on one 16K input we varied the row boundary in
each 8,192-row graph. The trial also assigned expert ties to the next
consumer and omitted a wait between two local operations. Both control
runs used the unchanged binary. All emitted IDs agreed.

| GPU 0 rows | GPU 1 rows | Warm median tokens/s |
|---:|---:|---:|
| 4,096 | 4,096 | 11,440 control before |
| 4,224 | 3,968 | 11,548 |
| 3,968 | 4,224 | 11,435 |
| 4,096 | 4,096 | 11,413 |
| 4,352 | 3,840 | 11,423 |
| 4,096 | 4,096 | 11,284 control after |

The best result was less than 1% above the first control. The controls
themselves moved by 1.4%. Keep equal halves and avoid binding the engine
to a particular device order.

#### Isolated trials

The following CUDA event medians are milliseconds per launch on 8,192
synthetic rows. They exclude checkpoint loading. Quoted pairs refer to
GPU 0 and GPU 1 respectively. All retained timings passed the comparison
against the previous kernel.

| Experiment | Observation |
|---|---|
| Rearrange packed gate/up weights into tiles spanning two, four or eight rows | Best INT5 group-128 tile took 2.44 / 2.48 vs 2.07 / 2.09 ms, even excluding repack cost. Keep the original storage. |
| Reorder gate/up blocks to visit both halves closer together | A group of 16 shortened one INT5 test, but INT4 results were inconsistent. Keep the existing launch. |
| Read one to three groups of four attention values ahead | Best 6.44 / 6.84 vs 6.15 / 6.35 ms. Keep the previous grouped value kernel. |
| Compute three fragments per warp in the fused score kernel | 5.33 / 5.35 vs 5.89 / 5.94 ms. At 24 warps the outer loop now covers up to 2,304 keys in two iterations. |

In a second score sweep, unrolling the inner K loop twice instead of
expanding all eight iterations gave **4.91 / 4.98 ms** vs 5.96 / 5.95
for the original two-fragment kernel in the same run. Rechecking the
warp count and fragment count at this unroll factor gave 4.93 / 5.24
for three fragments. Four fragments changed that to 5.02 / 5.20.
The three-fragment choice remains within the original shared memory
budget. The maximum, sequential FP32 denominator and division are unchanged.

An initial weight-layout test lacked a destination allocation. The next
version used the wrong input stride and failed the output check. Only
the corrected runs with all outputs matching are included here.

#### Shared expert work

The old implementation ran the shared expert on both devices for
every row. Only the GPU combining the eight routed results needs its
output. To use regular dense matrix products at half the batch size,
each rank independently assigns the same rows to the same devices.

1. Pair 128 rows in the first half with 128 in the second half. Count
   how many of each row's eight experts live on GPU 1.
2. Sort the 256 rows by this count with original row as the tie breaker.
   GPU 0 takes the first 128 and GPU 1 takes the remainder. This minimizes
   remote expert vectors under the equal-work constraint within each group.
3. Gather the assigned activations into the now-unused attention output
   buffer. Run the shared expert on just these rows. The original input
   stays in place for the routed experts.
4. Use the inverse permutation when adding the shared result. The eight
   routed contributions are still added in the same order.

This only runs on batches of at least 1,024 rows divisible by 256.
Other batch shapes keep the old route ownership and shared expert path.
No checkpoint data, quantization or KV capacity changes. The sorting
metadata adds 48 KiB within already allocated scratch on each card.

#### Paired prefill results

We ran three varied 16,384-token inputs with staged speculative decoding
and 16 outputs. The 512 MiB host cache, seed 42 and disabled prefix reuse
match the [previous run](#wider-expert-tiles-and-fused-hyper-connections--2026-12-27).
Each build ran first, second and third once. We pooled 49,152 input
tokens across the three prompts in each pass and excluded first-use
timings. The timing includes host work through the first output.

| Trial | Warm pass 1 | Warm pass 2 | Warm pass 3 | Median tokens/s |
|---|---:|---:|---:|---:|
| Previous private binary | 11,216 | 11,218 | 11,187 | 11,216 |
| Three score fragments, pipelined next dot and one fewer join | 11,259 | 11,254 | 11,215 | 11,254 |
| Same changes plus one shared result per token | 11,480 | 11,510 | 11,434 | 11,480 |

Computing the shared output once improved throughput by 2.0% over the
intermediate version. The complete change improved it by 2.35% over
the starting binary. The intermediate change alone was within typical
run-to-run noise. The three builds generated identical IDs per input.
The two cards peaked at 57 / 66 °C in the periodic samples and the
guard reported no memory events.

The next-dot change computes the next recurrent dot product while
forming this token's output. It preserves each FP32 sum order and
flushes the last token before any additional decay. In layers 2–39 of
split prefill, each GPU projects its own rows. After the attention join
it can start mixing those rows as soon as its own projection completes.
The join after mixing remains necessary before either GPU reads the
other GPU's published activations.

#### Recurrence and attention follow-up

The two cards each have 82 SMs. The recurrence has 512 warps of work
and adjacent warps read the same query and key. Grouping seven in
one block covered all 512 in 74 blocks. The last block runs one
active warp. At 8,192 rows the seven-warp layout took **2.40 / 2.48 ms**
compared with 2.76 / 2.80 for the original single-warp blocks. A sweep
redistributing the warps into 74, 80 or 82 more evenly sized blocks
could not reproduce that gain. Six warps per block required 86 blocks
and performed poorly.

The follow-up also aligned attention probabilities on 16-byte
boundaries. Each group of four values gets four FP32 probabilities in
a single load, with scalar reads on the incomplete causal tail. With
256-position tiles and two loop iterations unrolled, this took 5.98 /
6.21 ms against 6.51 / 6.91 for the previous kernel on the same padded
workspace. This includes neither score production nor other effects of
the new row stride. Full-model timings determine the choice.

We repeated the full rotation with the additional two changes. We use
this comparison for the final rate since each build saw the same
inputs and ran in each of the three positions once.

| Trial | Warm pass 1 | Warm pass 2 | Warm pass 3 | Median tokens/s |
|---|---:|---:|---:|---:|
| Previous private binary | 11,167 | 11,090 | 10,988 | 11,090 |
| Through shared expert scheduling | 11,463 | 11,357 | 11,279 | 11,357 |
| Add seven-warp blocks and aligned probability loads | 11,557 | 11,454 | 11,367 | 11,454 |

The final two changes together gave **0.85%** in this comparison.
The medians on the three individual inputs rose from 11,396, 11,310 and
11,366 to 11,516, 11,392 and 11,453 respectively. The original control
moved by 1.1% between rotations, so do not compare the two new builds
across separate runs. The larger row stride adds 1 MiB per GPU at 8,192 rows. Sampled
free memory fell by 2 MiB on each GPU. The minimum was 7,021 / 7,020 MiB across the
second trial. Peak temperatures were 57 / 66 °C with no memory events.
All three builds agreed on the generated IDs for each input.

#### Correctness and remaining costs

We compared 32 teacher-forced steps after each of 2,113, 2,304, 16,384
and 32,833 input tokens against the starting private binary. All
**31,784,960 finite FP32 logits matched bit for bit**. The new 2,304
case exercises shared scheduling on a partial graph. The 2,113 case
exercises the fallback and a scalar tail. A dedicated test on each GPU
checks the assignment, gather, inverse mapping, and local and remote
stores with a sentinel for unwanted writes. It includes ties and groups
where all eight experts are on one card. The direct recurrence, expert,
selection and fusion checks passed. The rebuilt GPU instruction listings
matched the timed build. All comparison inputs are synthetic. These
results cannot resolve quality differences between scalar and Tensor
Core inference.

Nsight Systems recorded the last of four 16K passes without speculative
decoding. The interval from first embedding to last kernel shrank from
1,390 to 1,375 ms. CLI times for these passes were 1.415 and 1.398 s.
This improved less than staged prefill. Kernel durations below are in
milliseconds per card and overlap between devices.

| Kernel group | Before GPU 0 | After GPU 0 | Before GPU 1 | After GPU 1 |
|---|---:|---:|---:|---:|
| Dense matrix products | 357 | 327 | 371 | 355 |
| Shared expert assignment and gather | 0 | 4 | 0 | 4 |
| Routed expert matrix products | 295 | 287 | 295 | 292 |
| Recurrent state update | 172 | 171 | 180 | 187 |
| Score, softmax and values | 201 | 188 | 206 | 200 |
| Total coverage of all kernels | 1,304 | 1,248 | 1,334 | 1,319 |

Only 7.8 ms passed with neither device executing a kernel in the last
trace. The isolated recurrence win did not carry over to the slower
card in that trace. In samples above 85% device utilization, median
SM clocks moved from 1,380 / 1,350 to 1,418 / 1,305 MHz between traces.
These samples cover all passes and cannot assign causality to a specific
kernel. They are a reason to repeat comparisons in alternating order.
Clock settings were unchanged. The biggest remaining targets
are the dense and routed matrix products. The combined 647 ms of these
products on GPU 1 is less than twice the 338 ms still needed for 15K.

#### Chat and context checks

With staged rejection sampling on the same 16K notebook fixtures, the
generated ID digests matched the previous private run. The historical
comparison uses the previous version's measurements on these same
inputs. The warm columns are medians after excluding the first pass.

| Fixture | Prior warm prefill | New warm prefill | Prior warm decode | New warm decode | First pass decode |
|---|---:|---:|---:|---:|---:|
| Writing, 1,600 outputs | 10,716 | 11,108 | 193.38 | 192.79 | 111.32 |
| Python, 2,048 outputs | 10,442 | 10,860 | 306.10 | 305.96 | 279.61 |

These tests use the 512 MiB host cache, with lookahead on full
8,192-row batches. They do not use the server's VRAM row cache.
Fetch and input preparation for writing cost 4.17 ms per output token
on the first pass and 0.004–0.016 ms on the repeats. The OS page cache
was uncontrolled. The warm decode rates changed by less than 0.4%.
Mean verification lengths stayed at 1.83 for writing and 3.84 for Python.

The BF16 boundary check used 262,112 input tokens and 32 greedy outputs.
On the same synthetic retrieval input the starting and revised builds
returned identical IDs at **7,205 and 7,389 prefill tokens/s**. Time to
first token was 36.382 and 35.475 s respectively. The lowest sampled
free memory across the pair was 4,215 / 4,214 MiB. Peak temperatures
were 62 / 76 °C and the scope recorded no memory events. This is a
single run per build. It does not exercise the server's million-token
reservation.

### How much of the BF16 table fits · 2026-12-27

The original checkpoint headers describe 128 BF16 tensors of shape
1,250,028 by 128. At 256 bytes per row the 160,003,584 rows occupy
40,960,917,504 bytes, or **38.148 GiB**. A token references 16 rows.
The CPU cache in this trial held 24 GiB of row payload.
The former tag layout cost another 480 MiB at that setting.
The [current layout](ARCHITECTURE.md) reduces that to 96 MiB. Increasing the container budget on paper does not change
the process guard or the cache limit.

The server now accepts **3,341 MiB per GPU** with long KV enabled.
The previous cap was 3,072 MiB. This is the maximum whole-MiB payload
after reserving both prefetch windows for eight slots and the upload
buffer inside the existing pool. The hot tags cost about 104 MiB of
host memory. In the default mirrored mode both GPUs cache the same
rows. A GPU miss reads through the CPU cache, so all three copies can
overlap.

| Hypothetical layout with 30 GiB of host payload | Upper bound on unique GiB | Shortfall |
|---|---:|---:|
| Mirrored 3,341 MiB per rank, no CPU overlap | 33.263 | 4.885 GiB |
| Fully disjoint host and two GPU shards of 3,341 MiB each | 36.525 | 1.622 GiB |

Neither row is a supported configuration. With the measured 569 / 1,466
MiB free on the cards, the second layout could cover the remaining
1,661.375 MiB in arithmetic alone. That leaves just 373.625 MiB across
both devices. It would require static partitioning, remote access or
redistribution of the needed rows, a different host memory budget, and
a fallback when long KV needs those 6,682 MiB. Graphs are instantiated
again when switching tiers. A free-memory snapshot cannot guarantee
headroom for all requests. No extra permanent allocation was made.

A separate **scalar server** smoke test with 128 MiB of host rows and
3,341 MiB of mirrored GPU rows passed inline images, JSON and streaming,
tool calls, constraints, eight concurrent requests, cancellation and a
full long-KV reservation with early stop followed by a return to BF16.
The test checked the active cache size before and after the switch.
Server RSS was 993 MiB with 702 MiB anonymous after concurrency.
Subtracting the small host payload, its tags and hot tags leaves about
467 MiB of other anonymous memory in that sample. The test scope
reported no high, hard-limit or OOM events. Arbitrary inputs can require more memory than this synthetic test.

In the reverse-order synthetic test (seed 871), warm median scalar
prefill was 767.4 tokens/s with 3,341 MiB, 764.1 with 1,024 MiB, and
759.5 with the hot tier disabled. At the new limit only 68 of 32,768
rows required upload per warm pass, compared with 255 at 1,024 MiB.
All 21 full-vocabulary buffers per setting matched the no-cache bytes.
This repeated 2,048-token input fits easily in the host cache and says
little about first-use latency or the working set of a real request.

See [engram storage](SERVING.md#engram-storage) for configuration and
the [earlier combined trial](#combined-memory-and-serving-trial) for
a 24 GiB prewarmed host cache.

### Wider expert tiles and fused hyper-connections · 2026-12-27

This round starts from the private 10,657 tokens/s build. The workload
uses two SM86 cards connected over NVLink. It retains the existing
INT4/INT5 checkpoint, BF16 inputs, FP32 accumulators and BF16 engrams
and KV. All changes remain confined to the experimental CLI.

The best pooled warm prefill median reached **11,184 tokens/s**, up
4.3% over a fresh run of the previous binary. At 16,384 tokens, average
time to first token in the median pass fell from 1.528 to 1.465 s.
The 15K target requires a further 373 ms reduction.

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

The numerical comparison uses the previous Tensor Core build on the
same checkpoint. All 23,838,720 FP32 logits matched bit for bit across
three 32-token forced continuations after 2,113, 16,384 and 32,833
prompt tokens. The rebuilt CLI's GPU instruction listing also matched
the timed build. These tests leave the original differences from
scalar prefill unresolved.

Both GPUs passed direct comparisons covering the projection against
cuBLAS, local and peer writes against the original normalization, and
attention lengths 1 through 4,096. For every visible position the
fused probabilities matched the split kernels at FP32 bit precision.
The BF16 value outputs matched a sequential reference. The recurrence,
expert and stable selection suites passed as well.

#### Replaying the two 16K notebook chats

The earlier column uses the saved runs from the previous round with
the same settings and fixtures. Each figure is a warm median of three
passes with staged rejection. The generated ID digests matched for both
chats. These are individual examples, separate from the HTTP suite.

| Chat | Earlier prefill | New prefill | Change | Earlier decode | New decode | Output tokens |
|---|---:|---:|---:|---:|---:|---:|
| Writing | 10,079 | 10,716 | +6.3% | 192.50 | 193.38 | 1,600 |
| Python | 9,901 | 10,442 | +5.5% | 305.79 | 306.10 | 2,048 |

Mean accepted lengths remained 1.83 and 3.84. Both decode changes
are under half a percent. The measurements support a prefill improvement.

At the private CLI's BF16 limit, a single comparison used 262,112
input tokens plus 32 greedy outputs. The repeated-word prompt took
37.535 s on the control and 36.535 s on the new build to the first
token (6,983 vs 7,174 tokens/s). Output IDs matched. The minimum
sampled free VRAM across the pair was 4,217 and 4,216 MiB. Peak
temperatures were 62 and 75 °C. The memory guard recorded no high,
hard-limit or OOM events. The repeated word makes host row reuse
unusually high. This checks the capacity boundary on one request.

#### Kernel experiments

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
| Fuse sparse attention scores with softmax | 24 warps with two fragments gave 5.90 and 5.94 ms, split control medians 6.38 and 6.67 ms | Requires 65,664 bytes of dynamic shared memory per block. An initial 1,024-thread variant exceeded its register budget. Discarded invalid timings, added explicit launch bounds and checked the repeat. |
| Form the next recurrent dot product alongside the current output | Best medians 2.68 and 2.75 ms, versus 2.78 and 2.87 ms with the existing pipeline | The first controls were faster at 2.31 and 2.39 ms. Left this isolated pending a more stable gain. |

Synthetic per-kernel timings use CUDA events and device-side comparisons.
Clock and cache conditions vary across a sweep. Only end-to-end trials
include both peers working together, all graph dependencies, and host
engram reads. Never extrapolate the isolated percentages to the model.

#### What changed in the projection

For large split batches, four adjacent lanes load two consecutive
Tensor Core K fragments in one 16-byte read each. A small kernel repacks
the 4 MiB projection into existing scratch for that layer. The fused
projection computes 32 rows by 64 channels per block. It preserves
BF16 rounding after projection, sigmoid and multiplication, then adds
the four residual contributions in order. A shared-memory transpose
lets each block publish the same vectors to both GPUs. Smaller batches,
partial tiles, unsplit layers and decode keep their previous path.

On the three varied 16K prompts, the wider tile, grouped values and
packed projection together gave 10,989, 10,959 and 10,911 tokens/s in
three warm passes. The corresponding control rates were 10,632,
10,725 and 10,693. The median gain was 2.5%. Each build ran first on
at least one prompt. The first-use results depended on filesystem state.
Both builds agreed on generated IDs and on all 23,838,720 FP32 logits
in the [matched checks](#matched-16k-runs).

#### GPU time remaining

The final target-only Nsight Systems trace used the first varied input,
one output, and three passes. On the last pass, CLI time to first token
was 1.477 s. The interval from the first embedding launch through the last
kernel fell from 1,528 to 1,453 ms. Dense products and mixing are grouped
because fusion moved work between those two categories.

| Kernel time in ms | Previous GPU 0 | New GPU 0 | Previous GPU 1 | New GPU 1 |
|---|---:|---:|---:|---:|
| Dense projections, residual and mixing | 492 | 477 | 548 | 531 |
| Routed matrix products | 305 | 290 | 328 | 313 |
| Sparse attention | 224 | 198 | 245 | 217 |
| Recurrence and preparation | 197 | 198 | 227 | 225 |
| Index and selection | 42 | 42 | 49 | 48 |
| Other kernels | 86 | 79 | 86 | 78 |

The ranks overlap. GPU 0 ran kernels for 1,284 ms and GPU 1 for
1,412 ms. Only 8 ms passed with neither executing kernels. The consistent
gap between cards makes the distribution of work worth measuring next.
These single traces cannot establish the cause. The previous comparison
used the same tracing method in the earlier round.

### Aiming for 15,000 prefill tokens/s · 2026-12-27

The private NVLink CLI uses the same BF16 embedding rows, BF16 KV,
packed INT4/INT5 expert checkpoint and FP32 accumulators as the earlier
Tensor Core experiment. A 16,384-token prefill needs to finish in 1.092 s
to reach 15K. The old private path took roughly 1.6 s after warmup.
The timings below do not apply to the public scalar server.

| Private experiment | Observation | Decision |
|---|---|---|
| One warp per four DeltaNet value channels | 3.16–3.18 ms vs 3.53–3.57 ms in the same 8,192-row sweep | Refine the layout |
| Rearrange Q and K for contiguous four-float reads, look ahead three steps, unroll six | 2.82 ms vs 3.53–3.71 ms, all checked BF16 outputs and final FP32 states identical | Combine with convolution |
| cuBLASLt heuristics for eight actual strided shapes, excluding split K | No stable gain on the largest combined QKV projection | Keep cuBLAS |
| Reuse queries across multiple key tiles and transpose scores through shared memory | Best 4.57 ms vs 4.47–4.80 ms, no score errors | Keep original |
| Warp broadcasts of attention probabilities, 24 configurations | Best 6.58 ms, then 7.07 ms, vs 6.81 and 7.08 ms | Keep original |
| Expert gate/up warp counts, tile widths, register limits and unroll factors | Winners varied with bit width and group size. The existing 64-position tile remained competitive | Keep original |

The recurrence keeps the eight partial dot products in their original
order. Instead of eight warps exchanging them via shared memory and block
barriers, eight lanes of a warp own a column. The warp handles four such
columns and publishes the previous result during the next update. The
combined version computes the convolution in the same kernel as input
normalization, retaining the BF16 rounding after SiLU. It also uses the
existing stable histogram selector for eligible batched index scores.

#### Matched 16K runs

**This earlier round reached 10,657 tokens/s with draft preparation.**
The 15K goal remains open. The last paired run reduced time per prompt
from 1.607 to 1.537 s. This is 4.5% faster and leaves 445 ms to save,
or 29% of elapsed time. The fastest individual pooled pass was 10,733.

These measurements include staged draft preparation. Each column pools
three 16,384-token synthetic inputs, dividing 49,152 by the sum of the
three times to first token. Each process loads weights once, captures
graphs, then repeats its prompt four times with a 512 MiB host row cache
and no prefix reuse. Build order by input was AB, BA, AB. The first pass
depends heavily on the filesystem cache and is excluded from the median.

| Private CLI | Warm 1 | Warm 2 | Warm 3 | Median tokens/s |
|---|---:|---:|---:|---:|
| First control | 10,101 | 10,083 | 10,167 | 10,101 |
| Warp recurrence, fused preparation, stable selection and smaller workspace | 10,330 | 10,359 | 10,292 | 10,330 |
| Same control repeated | 10,252 | 10,198 | 10,167 | 10,198 |
| Above changes plus shared Q/K preparation and bounded scratch | 10,733 | 10,657 | 10,560 | 10,657 |

The first pair improved 2.3%, from 1.622 to 1.586 seconds per prompt. A separate
test without the workspace change went from 10,285 to 10,383 tokens/s.
The variation between runs is large enough to treat small gains cautiously.
On the final paired run the two cards peaked at 58 and 69 °C in five-second
samples. The test scope recorded no hard memory limit or OOM events.

In the final version each pair of value heads shares a single normalized
query and key. Each head still has its own value vector, decay, update
gate and FP32 state. Aligning the new record to 128 bytes keeps every
vector group on a cache-line boundary. Across six alternating trials per
layout, preparation and recurrence for 8,192 rows took a median 3.34 ms
versus 3.66 ms. Each trial timed 20 iterations with CUDA events.

The last repeat of each input produced identical sampled IDs at seed 42.
With MTP off, we forced 32 continuation tokens after each of 2,113,
16,384 and 32,833 prompt tokens. All **23,838,720** finite FP32 logits
in the final trial matched bit for bit against the previous private build.
These are synthetic ID arrays. Their prefix lengths exercise a partial
graph plus a tail, two complete graphs and the first scratch split.
They do not measure reasoning quality. Separate checks
compared the BF16 recurrence outputs and FP32 state after 256, 2,112 and
8,192 rows with nonzero initial history. Both cards passed 144 stable
selection cases each and all 12 expert configurations passed. These
checks isolate this change. The [earlier scalar differences](#private-tensor-core-recheck--2026-12-27)
remain unresolved.

#### Where the time goes

Nsight Systems recorded the last repeat of the first 16K input with
MTP off and one output. These are summed kernel durations in milliseconds
per device. The ranks run concurrently, so their times cannot be added.

| Kernel family | Previous GPU 0 | Final GPU 0 | Previous GPU 1 | Final GPU 1 |
|---|---:|---:|---:|---:|
| Dense matrix products | 384 | 384 | 395 | 441 |
| Routed expert matrix products | 308 | 305 | 305 | 328 |
| Sparse scores, softmax and values | 219 | 224 | 222 | 245 |
| DeltaNet recurrence | 253 | 168 | 262 | 194 |
| Recurrence preparation and history | 45 | 28 | 45 | 33 |
| Residual and mixing | 107 | 108 | 107 | 107 |
| Index and selection | 50 | 42 | 51 | 49 |
| Other kernels | 90 | 86 | 88 | 86 |

The isolated recurrence win only partly carried over. The second card
spent longer on dense products, experts and attention in the final trace.
The first embedding through the last kernel took 1,534 ms before and
1,528 ms after. CLI time to first token including host work was 1.560
and 1.549 seconds, a smaller gain than in the paired MTP trials. These
single traces cannot establish the cause of the variation between cards.

Only 9.6 ms of the final 1,528 ms had no kernel executing on either card.
GPU 0 had 1,344 ms of kernel activity and GPU 1 had 1,483 ms. An earlier
intermediate build had 8 ms of joint inactivity. Reducing host launch
latency alone offers little here. Even eliminating the remaining recurrence
on both cards would leave a gap of roughly a quarter second. The next
experiments should measure both ranks, especially the cost of dense
projections, unpacking expert weights and the sparse value reduction.
Keep the FP32 probability and summation checks when testing fusion.

An extra gate/up experiment copied activations to consecutive rows, to
expert order or to interleaved 32-row tiles. Including the copy, compact
rows with a three-block occupancy target improved the INT4 group-128
microbenchmark from 2.92 to 2.00–2.02 ms. Only 10 of 80 gate/up launches
use that format. The other 70 showed inconsistent gains or a slowdown.
The first interleaved version allowed a short last tile to overwrite its
neighbor. After separating 32-row groups all three layouts passed, but
the extra copy remains outside the candidate.

#### Longer writing and Python chats

These are separate runs of the same two 16,384-token notebook prompts
used in the previous release check. They use temperature 1, top-k 20,
top-p 0.95, seed 42 and staged rejection sampling. Each rate is the median
of three repeats after the first pass. The previous column is historical.

| Chat | Previous prefill | Final prefill | Previous decode | Final decode | Generated tokens |
|---|---:|---:|---:|---:|---:|
| Writing | 9,843 | 10,079 | 192.75 | 192.50 | 1,600 |
| Python | 9,791 | 9,901 | 305.54 | 305.79 | 2,048 |

The emitted ID digests matched the previous runs for both chats. The
verifier still advanced by 1.83 tokens per round for writing and 3.84
for code. Both decode changes were below 0.2%. The Python sample still
clears 300. Neither fixture represents sustained HTTP traffic.

#### Bounded scratch at long context

Retain eight score channels per rank. Reuse temporary attention storage
for the draft MLP after attention completes. Place index relevance scores
in the existing matrix multiplication scratch until selection has copied
the winning IDs. Each query needs one FP32 score per four KV positions.
The first attempt allocated this for all 8,192 queries at once. That
used 2 GiB of scratch at 262,144 positions, a net **226 MiB increase**
per GPU despite the smaller per-row record.

The revised version selects one band of queries at a time. At most
256 MiB of the existing 288 MiB scratch is borrowed. At 16K the entire
batch fits. At 262,144 it takes eight bands of 1,024 rows. No KV entries
or experts are dropped. At full batch width the allocation now saves
**1,534 MiB per GPU** at either length. This is an allocation difference
for the private CLI, separate from the public server's VRAM budget.

Before sharing Q/K preparation, one run with 262,112 input positions
plus 32 greedy outputs took 36.624 s to first token with bounded scratch
versus 39.366 s in the old build (7,157 vs 6,658 tokens/s). All generated
IDs matched. Decode was 152 vs 159 tokens/s in this short sample. The
input repeats a single word after a color clue. It tests capacity and
boundary behavior with unusually high engram reuse. A 32,833-token
varied input crossing the first band split also matched all 7,946,240
logits in a 32-position forced continuation.

Repeating the 262,112 + 32 check with the final build and the old
control in reverse order gave **37.528 vs 39.269 seconds** (6,984 vs
6,675 tokens/s), again with identical generated IDs. This single pair
measures parity and speed. It does not establish successful retrieval
on arbitrary long documents. Sampled free VRAM during the final run
was 4,219 and 4,218 MiB versus 2,685 and 2,684 on the control. The
cards peaked at 62 and 75 °C in five-second samples across the pair.
The guarded scope reported no high, hard-limit or OOM events.

### Release harness · 2026-12-27

The [release checks](RELEASE_CHECKS.md) now cover sustained HTTP speed,
SDK parsing, mixed traffic, exact-length retrieval and paired numerical
traces. They operate on the standalone binary in an isolated window.

| HTTP decode | Pass 1 | Pass 2 | Pass 3 | Median | Target |
|---|---:|---:|---:|---:|---:|
| Writing | 188.10 | 191.70 | 202.43 | 191.70 | 200 |
| Code | 300.85 | 294.52 | 297.89 | 297.89 | 300 |

The server generated 98,304 measured output tokens across 48 requests.
Rates exclude the first 128 tokens per request. All three writing passes
had median TTFT between 68 and 70 ms. Code was 59–70 ms. The p95 interval
between stream events was 12.7–13.3 ms for writing and 14.0–14.3 ms for
code. Both median targets were missed. Earlier 384-token probes on one
prompt per category overestimated performance across the full suite.

These results use a 1,024 MiB on-demand host table, 1,024 MiB mirrored
hot tier, both KV layouts, eight slots and vision. The benchmark warmed
the model with 96 tokens. Compilation of validation executables overlapped
part of the benchmark. It was not a fully isolated host throughput run.
Across 88 samples, peak temperatures were 62 and 77 °C, minimum free
memory 571 and 1,466 MiB. No memory guard limit or OOM events occurred.

The OpenAI 2.8.0 and Anthropic 2.23.0 SDKs reconstructed streams and
completed three synthetic tool round trips. The Anthropic client required
temperature in extra_body. The clients correctly reported left and right
colors for JPEG, PNG and WebP. This uses the actual SDKs against loopback.
Home Assistant, Open WebUI and Claude Code themselves were not exercised.

The short retrieval check consumed all 4,096 uncached tokens on BF16 KV,
found the correct record at offset 2,037 among distractors and returned
to a short chat. TTFT was 5.39 s. The full-window test is implemented.
A later [full-window run](BENCHMARKS.md#full-window-retrieval) tested this separately.

The mixed test ran 29 bursts in 78 seconds. All 19,392 checked output
IDs matched isolated replays. Of 214 requests, six were cancelled and
six carried an image. The largest observed batch was eight. The scheduler
reported zero errors, 7,808 reused prefix tokens and 198 prefetched chunks.
With 128 MiB of host rows and 1,024 MiB of mirrored hot rows, sampled
server RSS went from 853 to 865 MiB. Across the SDK, retrieval and stress
checks the minimum observed free VRAM was 569 and 1,466 MiB. Temperatures
peaked at 63 and 78 °C. There were no OOM or memory limit events. This
short run cannot bound long-term memory growth.

### Private Tensor Core recheck · 2026-12-27

Both builds used the same packed expert weights, BF16 engrams and BF16
KV. The private path uses BF16 Tensor Core operands with FP32 accumulators.
Different addition order and rounding can change which experts are used.
The [paired test](RELEASE_CHECKS.md) scored 128 known next tokens from
each of two sources at each length, without speculation. Both 128-token
prefix controls matched bitwise across 63,569,920 FP32 logits. The longer
prefixes failed the bitwise gate. We discarded two early prose cases
that cycled back through the document and reran them with distinct text.
The harness now rejects a short source.

| Prefix | Scalar tokens/s | Private tokens/s | Changed winners / 256 | Scalar hits | Private hits | Mean TV |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 | 681 | 8,228 | 5 | 188 | 191 | 0.0225 |
| 4,096 | 685 | 9,768 | 8 | 198 | 198 | 0.0248 |
| 8,192 | 706 | 9,684 | 10 | 174 | 176 | 0.0313 |

The six longer cases pooled 26,624 input tokens across the two sources.
Prompt tokens divided by time to first prediction rose from 697 to
9,579 tokens/s (13.74×). This is one timed pass per fixture, scalar
first, excluding model upload and graph capture. Filesystem cache state
was uncontrolled. Builds overlapped some early measurements.

On those cases, 23 of 768 winners changed (3.0%). Exact next-token
hits rose from 560 to 565. Mean total variation was 0.0262 and mean
KL divergence from scalar to private was 0.00711 nats. Full-vocabulary
loss fell from 1.16438 to 1.15628 nats/token (0.81% lower perplexity).
An earlier 3,072-position test on different text found 0.85% higher
perplexity. Neither result establishes a consistent advantage. A changed
winner can alter everything that follows in free generation.

#### Does a single 16K graph help?

We doubled the private 8,192-row prefill graph, enlarged the pending
index ring to 32,768 positions and increased recurrence scratch from
288 to 448 MiB. A 16,384-token seed-zero input followed by 32 forced
tokens produced identical FP32 bits for all 7,946,240 logits between
the two private builds. This checked graph width alone, with MTP off.

The speed runs enabled staged MTP with the same three varied 16K ID
arrays, a 512 MiB host row cache, 16 outputs and no KV reuse. Each pass
pools all three seeds and excludes upload and graph capture.

| Graph rows | First tokens/s | Warm 1 | Warm 2 | Warm 3 | Warm median | Sampled free MiB on busier card |
|---|---:|---:|---:|---:|---:|---:|
| 8,192 | 4,742 | 10,202 | 10,121 | 10,087 | 10,121 | 5,488 |
| 16,384 | 3,367 | 9,928 | 9,920 | 9,879 | 9,920 | 1,666 |

Keep the 8,192-row private configuration. The wider graph lost 2%
warm and used roughly 3.7 GiB more per card. It also lost the chance
to overlap the next half of a 16K prompt's row lookups with the current
graph. First-pass rates vary greatly with filesystem cache state. The
VRAM readings are individual samples during a CLI run with short KV.
The public server reserves memory for vision, eight slots and long KV.
Neither private graph can simply be added on top of that allocation.

On the separate 16K chat recheck the 8,192-row build reached 9,843
prefill and 192.75 decode tokens/s for writing, then 9,791 and 305.54
for Python. These are warm medians of three repeats after one cold
pass per fixture. The story stopped at 1,600 tokens, the Python answer
hit the 2,048-token limit. The staged rejection verifier emitted 1.83 and
3.84 tokens per round respectively. A fast prefill does little to address
low draft acceptance during writing.

### Same workload as the historical serving fork · 2026-12-27

The [historical workload](RELEASE_CHECKS.md#historical-workload) uses
the same synthetic inputs, output lengths, sampling settings, two linked
cards, 18 GiB warmed host cache and BF16 KV for these short requests.
The native server also had 1 GiB of mirrored hot rows. Both servers
support eight slots and vision. The SGLang column is the archived startup
warmup table from the dual-3090 fork, rounded to integer rates. The new
run used the public scalar server. All rates are tokens/s.

| Workload | Historical SGLang | Native | Relative change |
|---|---:|---:|---:|
| First three 16K inputs | 5,951 | 718 | −87.9% |
| Same inputs, fresh salts | 8,597 | 712 | −91.7% |
| Sampled writing, two passes pooled | 169 | 156.2 | −7.6% |
| Sampled code, two passes pooled | 261 | 242.6 | −7.1% |
| Greedy writing | 177 | 180.6 | +2.0% |
| Greedy code | 331 | 330.9 | approximately even |

Native writing rose from 131.8 to 191.8 on repeat and code from
204.2 to 298.8. Each sampled pass covered eight prompts per category.
There was no shared random seed or control over storage cache state.
The earlier client measured server prefill latency, the new one uses
time to first token. The native run sampled up to 19,247 MiB of scope
anonymous RAM and 64 / 79 °C with no hard-limit or OOM events. Do not
substitute the private CLI's 10,121 for the server's 712. Integrating
the faster arithmetic into the service would require a memory plan,
validation of the full feature set and approval of the numerical change.

### Original model and checkpoint comparison · 2026-12-27

The downloaded [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
and [cyankiwi QAT-HAWQ card](https://huggingface.co/cyankiwi/Qwen4-35B-A3B-QAT-HAWQ)
link the same [benchmark image](https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png).
It cannot quantify the effect of switching weights. We used the actual
local checkpoints with the [original checkpoint test](RELEASE_CHECKS.md#original-checkpoint-comparison).
The original language tensors alone occupy 65.26 GiB, excluding 38.15 GiB
of n-gram data, vision and MTP. The scorer streams one layer at a time.
This is a practical way to evaluate a checkpoint too large to serve here.

Both tokenizer files were byte-identical across the two checkpoints.
The only text configuration difference was the embedding table dtype.
All tests used original BF16 rows, including the QAT reference. This
measures the actual hybrid setup. It cannot isolate the effect of
switching from the quantized checkpoint's bundled FP8 table. Transformers
5.19.0 with PyTorch 2.14.1 and safetensors 0.8.0 used eager attention,
eager experts and reference PyTorch convolution and DeltaNet. The QAT
reference unpacks the INT4/5 experts and restores BF16 weights per layer.
The native path consumes the packed weights directly.

#### First 100 ARC-Challenge test questions

The [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)
comparison ranks four letter logits at the first answer position,
with reasoning off. All inputs were 62–166 tokens long, below the
private Tensor Core dispatch threshold. This tests the public native
scheduler and two reference checkpoints. The dataset response SHA256
was `18c49fd189c54486efafc617bcff900a8157c213a0cc5c25cda45a21e1a12e48`.

| Path | Four-choice hits | Unrestricted first token correct | First token outside A–D |
|---|---:|---:|---:|
| Original BF16 in Transformers | 92 | 27 | 72 |
| QAT in Transformers | 96 | 24 | 75 |
| Native QAT | 95 | 27 | 72 |

Native and original disagreed on three answers, all correct in native.
Native and the QAT reference disagreed on one, correct in Transformers.
The unconstrained check counts a leading newline or any other nonletter
as a miss. It says little about the complete answer. This small ordered
subset cannot resolve a one-point quality difference.

#### Fixed continuation comparison

We scored two non-overlapping suffixes per source, 128 tokens after
1,024 and 256 after 1,536. Both sources went through every path. This
is a different set of 768 positions from the earlier prefill recheck.
We pooled by position. Negative log likelihood is in nats per token.
The last two columns compare against the same QAT reference in
Transformers. TV is mean total variation between distributions.

| Path | Correct next tokens | Mean NLL | Changed winners vs QAT | TV vs QAT |
|---|---:|---:|---:|---:|
| Original BF16 in Transformers | 538 | 1.39264 | 63 | 0.0672 |
| QAT in Transformers | 541 | 1.36169 | 0 | 0 |
| Native scalar QAT | 542 | 1.37350 | 38 | 0.0378 |
| Private Tensor Core QAT | 541 | 1.36559 | 40 | 0.0384 |

Relative to Transformers QAT, native scalar perplexity was 1.19%
higher and private Tensor Core perplexity 0.39% higher. Relative to
original BF16, native scalar changed 59 winners (47 prose and 12 code)
and private Tensor Core changed 58. Their sample perplexities were
1.90% and 2.67% lower than original. These are local next-token
diagnostics. They cannot demonstrate an improvement in creative writing,
agent behavior, code execution or reasoning. The QAT model also differs
from original by training. Differences across frameworks include BF16
versus FP32 output head rounding and batch versus incremental arithmetic.

The second run peaked at 7,137 MiB of PyTorch allocations and 3,306 MiB
of sampled anonymous scope memory. Both runs encountered soft file-cache
reclaim under the guard. Neither hit the hard limit or an OOM event.
The 72-file source-only archive rebuilt on SM86 with the pinned dependencies
and passed CTest, the protocol check and eight CPU release tests.

The SGLang comparison above covers speed. There is no SGLang output
trace for the identical questions and continuations. A previous SGLang
BF16 trial with Stream-K disabled changed 72–89 of 3,072 top choices
across repeated scoring passes on other inputs. That variability includes
the serving configuration and cannot be used as a tolerance for the new
test or a direct comparison of model quality.

### Native serving and engram prefetch · 2026-12-27

The new [native server](SERVING.md) keeps the target and draft resident, with
eight independent recurrent states, four snapshots per slot, whole-request KV
tiers and shared CUDA graphs. It preserves the scalar language model prefill
order. The isolated prototype with a different addition order is still excluded.
The learned vision encoder uses its own BF16 cuBLAS operations with FP32
accumulation. No further quantization is used.

In the first GPU test, 26 seeded repeats across batch sizes 8, 2, 5, 3, 7
and 1 restored 96 prefix tokens each. Every generated 64-token sequence
matched its isolated result. The two additional mixed-path runs exercise
presence and frequency penalties, top-k 64, cancellation and reuse after a
full-capacity reservation. They use target-draw verification so scheduling
does not change the random stream. These checks cover selected workloads.
They do not certify every scheduling interleaving.

The full-logit server managed 387 and 397 aggregate tokens/s on eight
simultaneous requests, each generating 96 tokens after a short Python
prefix, including prefill. Reusing the CLI's exact tile shortlist for
eligible rows raised one 128 MiB trial to 452 aggregate tokens/s. It cost
about 62–64 MiB more VRAM per rank for extra graphs. Each tile retains its
best 32 scores with deterministic ID ties. Penalties, constraints and
top-k above 32 require all scores. Mixed batches use full logits for
the whole group. These short HTTP probes are separate from the CLI's
2,048-token decode suite.

The independent CPU vision calculation checked a synthetic 256 × 320
RGB pattern after all 27 layers and the spatial merger. All 80 vectors
were finite. Mean cosine similarity was 0.999727, minimum 0.997491 and
relative L2 error 0.022499. The CPU and GPU reductions differ. This is
a focused regression check, not a quality evaluation. The service answered
the basic PNG, JPEG and two-image WebP/PNG color tests. More demanding
resizes, fine text and actual client workloads still need testing.

#### VRAM staging and hot row cache

The server can use the inactive tail of the long-context KV allocation
during short BF16 requests. This leaves the GPU memory reserve intact.
The hot rows on both cards have identical direct-mapped tags on the CPU.
The first 32-token window is staged before launch. The next 512 row
lookups, missing-row reads and copies run during the current CUDA graph.
The test verified 63 lookaheads per 64 chunks. Each active slot gets
two independent assembled windows. Replacing a tagged row cannot corrupt
another slot's pending window. Switching to long KV drops all tags.

Each run below used an empty 128 MiB host cache at startup. The 2,048
synthetic token IDs are reproducible from the seeds. No prefix reuse.
The numbers exclude model upload, graph capture and decoding. Warm is
the median of three repeats after the first pass. The tests did not
flush the OS file cache. Each setting loaded the model in a fresh process.

| Order and seed | Hot MiB per rank | First tokens/s | Warm tokens/s | Warm rows supplied without upload |
|---|---:|---:|---:|---:|
| First, 617 | 0 | 421.4 | 780.4 | 0 |
| Second, 617 | 1 | 782.3 | 779.8 | 9 / 32,768 |
| Third, 617 | 1,024 | 779.3 | 777.0 | 32,558 / 32,768 |
| First, 871 | 1,024 | 776.7 | 782.6 | 32,513 / 32,768 |
| Second, 871 | 0 | 771.0 | 776.4 | 0 |

The two 1 GiB warm cases avoided over 99% of row payload uploads. The
first comparison was strongly affected by file residency. Reversing order
with a new fixture shrank the first-pass gap to under 1%. The warm rates
also differed by less than 1% in either direction. The current scalar
language model spends most of its time in GPU computation. Keep the
option available for latency-sensitive storage tests. A faster prefill
kernel could change the balance. These data do not justify promising
a large general throughput gain.

For each seed and setting, the test also interleaved eight 256-token
sequences with repeated spans, discarded the cache for long KV, returned
to BF16 and processed a final 256-token sequence. All 21 final-position
buffers per comparison, each containing 248,320 FP32 logits, matched
the corresponding no-cache bytes. This includes the collision-heavy 1 MiB
test and a fresh-seed reverse-order comparison.

#### Combined memory and serving trial

Two RTX 3090s, NVLink, eight slots, vision, full-vocabulary MTP, both
shortlist and full-logit graphs, the 1,048,576-position allocation, 24 GiB
of host rows loaded before serving and a 3,072 MiB hot tier per GPU.
The request sequence used private loopback with ephemeral authentication.
It tested JSON and streaming for all five generation routes, inline images,
a repeated image hit and a changed-image miss, tool use, JSON constraints,
prefix restoration, eight simultaneous requests, explicit cancellation,
disconnect cleanup, a full reservation with forced first-token stop,
and a return to BF16. The full reservation is a memory and state check.
It does not process a million input tokens.

| Measurement | Result |
|---|---:|
| Startup including warmup | 97.18 s |
| Process GPU memory after the test, first / second | 23,548 / 22,650 MiB |
| Free memory at that sample, first / second | 569 / 1,466 MiB |
| Server RSS / anonymous RSS | 25,952 / 25,722 MiB |
| Host row payload / host tags / hot tags | 24,576 / 480 / 96 MiB |
| Other process anonymous memory by subtraction | 570 MiB |
| Test scope anonymous / file / kernel | 25,754 / 2,756 / 157 MiB |
| Scope hard-limit events / OOMs | 0 / 0 |
| Eight requests including prefill | 501.0 tokens/s combined |
| First writing fixture, cold / repeated decode | 233.11 / 247.92 tokens/s |
| First Python fixture, cold / repeated decode | 301.69 / 325.16 tokens/s |

The single-request probes used native /generate with the first fixture
from each category in scripts/baseline.py, 384 forced tokens, seed 42,
temperature 1, top-p 0.95, top-k 20, no prefix reuse and rejection
sampling. Repeated TTFTs were 51.0 and 57.1 ms. The rate excludes the
first token. These probes do not replace the sustained 16-fixture suite.
The eight-request run used 96 outputs per client. No causal speedup can
be assigned to the hot tier by comparing separate service launches.

An earlier SGLang run used 26,610 MiB of scope anonymous memory with
18,432 MiB of host rows. Under these different workloads, the native
trial held 6 GiB more rows while using 856 MiB less scope anonymous RAM.
Subtracting just the row payload gives 8,178 versus 1,178 MiB for all
other anonymous allocations, including metadata and test helpers. The
difference reflects cache layout, worker count and runtime differences.
It cannot be attributed solely to the implementation language.

The 29 GiB hard limit and 28 GiB high watermark were active with swap
disabled. Soft reclaim occurred. The figures above are snapshots, not
guaranteed minimum headroom under other workloads. A separate test
with a 128 MiB host cache and the same graphs observed the same free GPU
memory without hot staging. Keep the remaining space for runtime and
driver allocations.

### Earlier CLI measurements

| Test | Earlier native | Current scalar CLI | Private experiment | Historical SGLang |
|---|---:|---:|---:|---:|
| Warm raw writing, eight prompts | 227.01 | 237.35 | 236.48 | — |
| Warm raw code, eight prompts | 301.88 | 315.73 | 315.74 | — |
| Warm chat story, first fixture | 148.9 | 202.6–203.7 | 202.1 | — |
| Warm chat Python, first fixture | 231.6 | 311.1–311.9 | 311.4 | — |
| Warm 16K repeated-word retrieval | 602 | 735 | 10,618 target only | — |
| Warm 16K varied IDs, three inputs | — | — | 10,127 with MTP | 8,597 |

Rates are tokens/s. Raw continuation forces 2,048 outputs, excludes the
batch containing token 128 and uses the median of three warm pooled runs.
Chat stops normally. The first two samples used adaptive rejection and the
new ones use staged rejection. Their texts can differ even at the same seed.
See the detailed tables below for individual fixtures and test conditions.

The historical SGLang test uses three 16,384-ID arrays from
`benchmark/dual_3090.py`. Input ID at position i is
`1000 + (i * 7919 + seed) % 30001`, for seeds 0, 1 and 2.
The private CLI uses those IDs, a 512 MiB row cache, no KV reuse,
temperature 1, top-k 20 and top-p 0.95, with up to 16 outputs. Rates
divide prompt length by time to first token after loading and graph
capture. SGLang reported server prefill latency with an 18 GiB cache.
This checks the input workload. There is no matched server comparison yet.

After adding the scoring command and rebuilding the private candidate,
the same varied-ID test gave 6,973 tokens/s on the first pooled pass,
then 10,183, 10,182 and 10,163 warm. The filesystem cache was uncontrolled.
Each number pools the three seeds. No previously computed KV was reused.
After both sparse decode improvements, a fresh build measured 6,159 on
the first pass, then 10,024, 10,156 and 10,127. The table uses the final
warm median. The small change from 10,182 is within the observed variation.

### Full private decode recheck

The experiment used the private executable from the 10,182 prefill run,
before the final sparse decode work. These short sequences never reach
the new sparse selector or grouped address loop.
The 16 public fixtures have 24–36 input tokens, so this tests short-prompt
decode on that build. It cannot establish the speed of a 2,048-token
continuation following a 16K prefill. Inputs were raw text with no stop,
2,048 outputs each, a 64 MiB engram cache, staged rejection sampling at
temperature 1, top-k 20, top-p 0.95 and seed 42. Each fixture loaded weights
once and used four independent generations with fresh KV. The first
128 tokens through the end of their verification round were excluded.

| Pooled sustained tokens/s | First pass | Warm 1 | Warm 2 | Warm 3 | Warm median |
|---|---:|---:|---:|---:|---:|
| Writing | 198.20 | 236.94 | 236.48 | 236.06 | 236.48 |
| Code | 292.52 | 316.29 | 315.74 | 314.93 | 315.74 |

Each of the eight code fixtures had a warm median over 300, ranging from
303.70 to 345.95. Writing ranged from 201.13 to 326.23. Raw writing can be
repetitive. Normal-stop chat is the better interactive indicator. Weight
upload took 8.80–12.87 seconds (median 9.28) and graph capture took
64–74 ms (median 68). Temperature samples at 50-second intervals reached
61°C and 75°C on the two cards.

### Combined long chat measurements

The short suite does not measure long-context decoding. Two more
synthetic chats used exactly 16,384 input IDs and up to 2,048 generated
IDs. The writing prompt uses a generated lighthouse log followed by the
first story instruction. The code prompt uses generated queue tests
followed by the first Python task. Both use ordinary stopping, staged
rejection sampling, a 512 MiB engram cache, a first pass and three warm
passes. Warm medians include decode after the first token. No KV reuse.

| Long chat | Generated IDs | Initial prefill | Warm prefill | Initial decode | Warm decode |
|---|---:|---:|---:|---:|---:|
| Writing | 1,600 | 8,732 | 10,028 | 157.5 | 185.3 |
| Python | 2,048 | 9,244 | 9,984 | 271.6 | 293.5 |

The QSA selector merges another tile when the number of complete groups
exceeds 4,096. At 4,608 groups the old merge took 34.8 microseconds
with varied scores. Sorting 5,120 elements at once took 20.2 microseconds.
A histogram that filters out scores below the winning bucket took
11.2 microseconds. It preserves the complete bucket, gathers in input
order and sorts the survivors by the original FP32 scores. A wide cutoff
bucket falls back to a full sort. The integrated variant uses the old
merge as fallback and shares temporary sort storage to fit SM86. Two
devices each matched stable CPU ordering on 144 cases including ties,
all-zero rows and sizes on either side of tile boundaries.

On the same two inputs the integrated selector reproduced all 1,600
story IDs and all 2,048 Python IDs. It uses the original arithmetic,
including tie order. The changes below are relative to the same private
Tensor Core path. This comparison does not resolve differences between
scalar and Tensor Core prefill. Prefill runs on the original large graphs,
so small differences there should be treated as run-to-run variation.

| Long chat after selector change | Warm prefill | Warm decode trials | Median decode | Gain |
|---|---:|---|---:|---:|
| Writing | 10,059 | 191.52, 190.13, 189.70 | 190.13 | 2.6% |
| Python | 9,984 | 301.98, 300.40, 300.27 | 300.40 | 2.3% |

The new path applies to small decode graphs for reservations of 4,097
through 20,480 tokens. It is also in the scalar CLI. On a separate
16,408-token repeated-word plus Python test, all 192 IDs matched the
old scalar selector under staged rejection. The two first passes had
different I/O costs, so those decode speeds are not a controlled pair.
The 16-fixture raw suite uses smaller reservations and never calls this
kernel. The short and long results are separate measurements.

### Head and address reuse in decode

An 18,432-position synthetic workload checked every generated score
and value against the existing CUDA kernel for one, three and five
rows. One warp can reuse a key across multiple query heads. Sharing
between two heads with 96 blocks along the key dimension cut the second
pass from 5.62 to 4.42 microseconds for one row and from 20.22 to 13.39
for five. Four or eight heads had no consistent advantage. Changing
only CTA size and unrolling slowed the value kernel. Exploiting four
consecutive positions per selected block while retaining the original
FP32 addition order cut one row from 42.69 to 34.08 and five rows
from 44.96 to 38.45 microseconds. These are device microbenchmarks.

The integrated build uses two query heads per warp for short verification
batches on a long reservation. The four-value loop runs only when at least
2,048 positions are visible. Dense tails use their own positions. The same
two normal-stop 16K chat fixtures produced byte-identical output ID streams
before and after both optimizations, including the selector. The full runs
gave the following results on the private path.

| Long chat | Warm prefill | Three warm decode rates | Median decode | Gain vs original |
|---|---:|---|---:|---:|
| Writing | 10,195 | 195.72, 195.29, 194.32 | 195.29 | 5.4% |
| Python | 9,960 | 307.64, 307.62, 306.20 | 307.62 | 4.8% |

The story still falls short of 200 in this longer context. The code
prompt falls slightly short of 10,000 on prefill. These two chats do
not estimate a full suite of long prompts. Both exact sparse changes
also apply to the public scalar engine, independently of Tensor Core
prefill. The 262,145-token run below preceded the final address change.

### Scalar runtime checks

The reference build now accepts multi-turn text and handles thinking
boundaries by ID. The checkpoint comparison checked off, low, high and
xhigh against independent BPE encoding of separate data and control spans.
It covered Unicode trimming of assistant history, a developer instruction,
fake control text, unexpected and reopened reasoning, early truncation
and a stop token followed by extra IDs. All passed. The regular chat
interface hides reasoning. JSON exposes it only with reasoning enabled.

A live four-message synthetic conversation exercised a developer
instruction, an assistant turn with its own reasoning, and a follow-up
question. With both off and low effort the answer was correct. On each
of the two runs the exact repeat reused 64 positions, the switched salt
reused none, and all three responses matched including any reasoning.
Off generated two IDs, low generated nine. This checks native text
generation and parsing, independent of any external client.

The first sequential cache implementation retains four snapshots in
device memory while sharing the existing KV pool. Each contains
DeltaNet, convolution history and uncommitted sparse index keys.
The last token of a cached chunk depends on its successor for MTP.
A branch invalidates checkpoints at or beyond the common length,
even if a shorter prefix was selected. No snapshot crosses a changed salt.
The private Tensor Core graphs do not use this cache. Their arithmetic
can vary with prefill shape.

A CPU test compared the planner to a full token history across 3,000
randomized branches. Four checkpoints add 124.0625 MiB per card. Each mode processed 20
requests and reused 6,688 tokens across repeated inputs and branches.
Changed, missing and empty salts all missed as expected. All 60 outputs
matched a fresh run in their own mode. Seeded verification with prompt
lookup also matched the target-only generation. The test used a 128 MiB
engram row cache, seed 42, temperature 1 and up to 96 outputs. With a
2,113-token varied input, 2,112 tokens were reusable. Times below include
the restore or reset and stop at the first token within the loaded process.
This does not include JSON parsing, load, graph capture or time to deliver
the whole batch. Two cache hits per mode are a small sample.

| Mode | Initial TTFT | Exact repeat | Return after extension | Salt removed |
|---|---:|---:|---:|---:|
| Target only | 2.669 s | 6.81 ms | 6.88 ms | 2.671 s |
| Staged with lookup | 2.730 s | 7.09 ms | 7.03 ms | 2.737 s |
| Staged rejection | 2.743 s | 6.93 ms | 7.01 ms | 2.743 s |

### Long KV experiment on the scalar build

Whole-request reservation includes the maximum completion. The ordinary
cap remains 262,144 BF16 tokens. Opting into --long-kv permits up to
1,048,576, storing only the K and V planes in E5M2 above the ordinary cap.
This mirrors the long-context storage format of the original serving
profile. It is lossy relative to BF16 KV. The BF16 QSA index, recurrent
precision, weights, engrams and accumulator formats are unchanged. There
is no automatic migration, no mixed-precision prefill and no sharing
between tiers. The MTP layer follows the target tier.

| Reservation | K/V | Device subtotal per card (bytes) | Actual prompt | Result |
|---|---|---:|---:|---|
| 262,144 | BF16 | 17,636,205,184 | 34 | Correct capital and normal stop |
| 1,048,576 | E5M2 | 21,142,643,328 | 34 | Correct capital and normal stop |

These are successful allocation, model, graph and short-generation tests
using staged MTP. They exclude CUDA runtime overhead. Separately, both
devices passed stable sparse selection through 1,048,576 and an attention
test addressing the final position. A host reference rounds K/V to E5M2
and stores the results in BF16. Its 16,384 scores and 2,048 output values
matched the compressed path exactly per device. This does not test the
quality of a full-length prompt, the time to process it or eight slots.

A separate scalar test processed a real 262,145-token prompt plus
32 generated tokens, using --long-kv, --staged, greedy selection and
a 128 MiB BF16 engram cache. The answer contained the requested color.
Upload took 9.00 seconds and capture took 76 ms. TTFT after those steps
was **443.983 seconds (590.44 tokens/s)**. Decode excluding the first
token measured 218.05 tokens/s. The input mostly repeats one word
and needed just 200 uncached engram rows. All six complete verification
rounds accepted the maximum five tokens, so this gives an optimistic
decode rate. During prefill about 8,400 MiB remained free per device
and the highest sampled temperatures were 64°C and 79°C. This is
an end-to-end smoke test of the long tier on a prompt over the BF16
threshold. The million-token boundary above was tested separately.

### Private prefill experiments

Cumulative results below used the varied 2,113-token prompt with sampled
color words and a story instruction. The diagnostics record every routed
expert and all final logits for these synthetic tests. No private prompts
are used. The first series uses 512-row graphs. Lower times are better.

| Change | Warm seconds | Observation |
|---|---:|---|
| Original 32/8-row scalar arithmetic | 2.650 | Reference for the checks below |
| BF16 dense GEMMs with FP32 compute | 1.379 | cuBLAS, reduced-precision reductions disabled |
| Group by expert and use SM86 MMA | 1.141 | Same quantized codes and BF16 dequantization boundary |
| Parallel causal convolution and hoist DeltaNet normalization | 1.023 | Same recorded routes and logits as preceding row |
| Eight queries share KV reads, batched index scores | 0.972 | Next-token total variation 0.062 vs scalar |
| Align workspace and use paired FP32 stores | 0.571 | Different layout changes numerical results |
| Each rank combines half the prompt positions | 0.493 | Identical routes and logits vs 0.571 s control |
| Repeat that half-exchange test | 0.490 | Identical routes and logits |

The ownership change sends each FP32 expert partial to just the rank
combining that token. It publishes the completed BF16 result to its
partner after reduction. On the repeated-word 16K case the first version
achieved 3,979 warm tokens/s. Coalescing gated attention peer writes and
handling the last complete chunk without a 511-token scalar tail gave
4,931. Increasing to 1,024 positions gave 5,491. The three varied-ID warm
times with 1,024 rows were 3.089, 3.127 and 3.132 seconds. First passes
took 10.572, 6.266 and 6.167 seconds. Filesystem cache was uncontrolled.

| Warm 16K varied IDs, cumulative | Seed 0 seconds | Seed 1 | Seed 2 | Pooled tokens/s |
|---|---:|---:|---:|---:|
| 1,024 rows | 3.089 | 3.127 | 3.132 | 5,258 |
| Staged values, 512 positions | 2.805 | — | — | — |
| 64-position values, pipelined INT4 gate/up and DeltaNet | 2.664 | 2.642 | 2.645 | 6,182 |
| Fetch next engram batch during graph replay | 2.595 | 2.599 | 2.606 | 6,302 |
| 2,048 rows, double the index ring | 2.482 | 2.481 | 2.488 | 6,597 |
| Assign complete experts by parity and combine on the majority GPU | 2.275 | 2.279 | 2.293 | 7,178 |
| Fuse down projection, FP32 pair sum and coalesced peer write | 2.167 | 2.159 | 2.172 | 7,564 |
| Reuse workspace and coalesce residual writes | 2.160 | — | — | — |
| Split residual work after layer 2 | 1.993 | — | — | — |
| Fuse gate/up and SwiGLU on 32 positions at once | 1.902 | 1.906 | 1.918 | 8,584 |
| 4,096 rows and larger recurrence and index scratch | 1.840 | 1.848 | 1.858 | 8,862 |
| Combined dense projections, contiguous weights and deferred DeltaNet output | 1.805 | 1.791 | 1.808 | 9,095 |
| 8,192 rows, four-channel value loads, reuse expert tiles for 64 positions | 1.682 | 1.700 | 1.682 | 9,705 |
| Replicate attention output weights and send only needed rows | 1.619 | 1.646 | 1.611 | 10,080 |

Pooled rate uses total input tokens divided by total measured time.
The three first passes of the combined build took 3.478, 2.958 and
2.982 seconds. The combined change improved warm throughput by 17.6%.
The next change overlaps CPU reads of the next 1,024 embeddings with
the current graph. A separate 4 MiB buffer keeps the pinned input stable.
It gained another 1.9%. A same-binary seed 0 control with overlap disabled
took 2.810 s on first use and 2.667 s warm, versus 2.628 and 2.595 s with
overlap. All recorded routes and final logits matched the previous build
on 2,113 positions. The storage cache was uncontrolled throughout.

Doubling to 2,048 rows improved warm throughput by another 4.7% at a cost
of 1.20 GiB more per GPU including index and GEMM scratch at 16K. The
2,113-token check against scalar had 96.32% expert agreement, 0.99079
logit cosine, 19/20 top overlap and TV 0.128. Top ID matched.

Moving both halves of each expert to the same GPU increased prefill
throughput 8.8%. The loader swaps half of the existing shards across
NVLink after packing. Each expert still computes two independent FP32
products, adds them and rounds to BF16 at the original boundary.
The GPU owning more of a token's eight experts receives the remaining
BF16 vectors, combines them in original route order and publishes the
result. Ties alternate by token. On the first 16K input, every one of
5,242,880 ordered route IDs, all 248,320 final logits and the 16 emitted
IDs matched the 2,048-row tensor-parallel build byte for byte. The shorter
2,113-position mixed-tail test also matched. This still inherits the
earlier Tensor Core differences from scalar.

Fusing both down products and packing the BF16 results into 16-byte
stores saved another 5.4% in throughput terms. Both numerical checks
above matched again, including the 16 generated IDs on seed 0. This is
12.0% below historical SGLang throughput. Reaching that rate requires
another 13.7% gain over this build.

**Trade-off** — target-only decode over the 15 subsequent steps dropped
from about 144 to 135 tokens/s. This short diagnostic excludes MTP.
A production choice needs separate decode tuning and a longer sample.

The next diagnostic split the residual streams by position beginning at
layer index 2. The first warm 16K input improved from 2.160 s to 1.993 s.
Changing the GEMM batch size coincided with a new drift. Against the
previous private 2,048-row results, the 16K input kept 97.06% of expert
memberships, TV 0.030 and the same top ID. The 2,113-token check had
96.79% agreement and TV 0.081. The first routing differences begin at
layer index 2. Duplicating both half-sized GEMMs on both GPUs instead of
sending the results over NVLink reproduced all ordered routes, logits
and generated IDs on the first 16K input. This isolates the batch
shape change from the new transfers on that test.

The fused gate/up kernel amortizes each unpacked weight over two
16-row MMA tiles and feeds BF16-rounded results straight into SwiGLU.
Compared with the split build, the two route and logit checks and 16
generated IDs matched exactly. The first warm input improved 4.8%.
The three-input average was within 0.2% of historical SGLang, too
close to resolve a difference under these conditions.

At 4,096 rows, first passes took 1.925, 1.917 and 1.901 s with uncontrolled
filesystem cache. Warm throughput rose another 3.2%, about 3.1% above the
historical server measurement. Additional VRAM was approximately 1.55 GiB
per device over the compact 2,048-row build at 16K. Seed 0 compared with
that smaller graph showed 96.24% route membership agreement, cosine
0.99954, 19/20 top overlap and TV 0.030. The top ID was unchanged.
A 4,096-row graph only helps long prompts and amplifies slow tails on
lengths just below a multiple. Use multiple graph sizes before considering
general workloads.

At 4,096 rows the combined dense and recurrent changes reached 9,095.
First passes took 1.938, 1.924 and 2.114 seconds. Each rank now places
related weights contiguously at load time while maintaining file read
order. This uses an extra 8 MiB arena allowance and avoids copying the
residual projection weights on every invocation. A GPU 0 trace on the
repeated input attributed 245 ms to recurrence, 209 ms to gate/up,
153 ms to attention values and 139 ms to the expert down projection.

The next test shared sparse scratch between the index and attention
phases and put the single-row output head in its own allocation.
An initial 8,192-row timing of 1.769 seconds is excluded. A full-logit
diagnostic caught a stale 2D source pitch after the allocation change.
Correcting the pitch allowed the 8,192-row diagnostic to finish. On
seed 0 both warm timings with full-logit output were 1.810 and 1.774 s.
All final logits and ordered routes matched the combined 4,096-row build.

Splitting that graph's linear attention into 1,024, 2,048 or 4,096 rows
and overlapping projection, recurrence and publication on three streams
took 2.013–2.041, 1.984–1.990 and 1.930–1.950 seconds. The serial
2,048-row control took 1.800–1.803. The concurrent and serial 2,048-row
results disagreed on expert IDs and logits. Reject the concurrent version.
Its cause remains unresolved. Interleaving previous-row projection and
current-row recurrence within one kernel matched state and outputs, but
the best trial took 3,436 µs against a 3,385–3,530 µs control. Keep the
simpler delayed-output version.

The next private build removed that experiment. A 24-point value-kernel
sweep on each of two context sizes favored 64 threads computing four
channels each, staging 32 positions at a time. All checked outputs matched.
Reusing expert weights for 64 hits instead of 32 helped INT5 the most
in isolation. On seed 0, widening only INT5 and changing the value kernel
gave 1.717 and 1.695 s warm. Widening both formats gave 1.701 and 1.678 s.
These checks included full logit transport. Both changes matched the
previous 8,192-row control on every recorded route and final logit.
Each run also replayed all 16 sampled outputs twice without a change.
The regular three-input run took 1.800, 1.816 and 1.878 s on first pass.
Doubling the graph size and reusing sparse and logit scratch together
cost approximately 1.17 GiB more per GPU at 16K than the 4,096-row run.


Replicating the attention output weights costs 320 MiB per card.
From layer index 2 each card computes complete projections on its own
half of the prompt. Attention publishes remote values only to the card
that consumes them. First passes took 1.723, 1.720 and 1.719 seconds.
On a separate launch in reverse input order the three warm pooled
rates were 9,990, 9,984 and 10,011 tokens/s. The first pass on that
repeat pooled 8,775 tokens/s. Treat 10K as a boundary. The 10,080
measurement is the first run, not a sustained minimum. The first input
matched all 5,242,880 ordered routes, 248,320 final logits and 16 output
IDs byte for byte against the preceding build. No speculative draft
was active. These runs include actual prompt processing without prefix
reuse, exclude startup and use a 512 MiB BF16 row cache.

The first 16K input ran through the same private binary with scalar
32/8-row prefill as an additional reference. All of these tests had
top ID 13. No cache reuse across builds.

| Private variant | Route membership vs scalar | Cosine | Top 20 overlap | TV |
|---|---:|---:|---:|---:|
| Tensor parallel 2,048 | 96.29% | 0.99988 | 20/20 | 0.0165 |
| Split residual and fused gate/up 2,048 | 96.31% | 0.99952 | 19/20 | 0.0309 |
| Split residual and fused gate/up 4,096 | 96.24% | 0.99988 | 19/20 | 0.0162 |
| Combined projections and deferred DeltaNet output 4,096 | 96.31% | 0.99954 | 19/20 | 0.0299 |
| Replicated attention projection 8,192 | 96.31% | 0.99954 | 19/20 | 0.0299 |

### Numerical checks on the private build

| Synthetic input | Positions | Expert membership agreement | Logit cosine | Top 20 overlap | Next-token TV |
|---|---:|---:|---:|---:|---:|
| Varied sparse input | 2,113 | 96.44% | 0.99637 | 19/20 | 0.058 |
| Repeated writing instructions | 1,025 | 86.51% | 0.93303 | 16/20 | 0.309 |
| Repeated coding instructions | 1,235 | 89.02% | 0.99270 | 18/20 | 0.086 |

These 512-row tests compare with scalar prefill on the same input.
Total variation is half the sum of absolute differences of the unfiltered
softmax probabilities at temperature 1. All three top IDs matched.
The writing and code inputs repeat the eight public prompts five times.
They are sensitive diagnostics, not representative quality scores.

On the writing input, keeping scalar expert, recurrence and attention math
while switching dense products gave TV 0.305. Recomputing all those dense
outputs in the original scalar order inside the larger graph restored
every recorded expert ID and every final logit. Changing the expert
products and recurrence with dense results restored gave TV 0.140.
An independent recurrence comparison had identical outputs and state.
The observations implicate reduction order. They do not say which
ordering agrees better with the serving model. Teacher-forced validation
against SGLang remains necessary.

With 1,024 rows and the combined kernel changes the same checks against
scalar gave these results. The first token still matched in each case.

| Synthetic input | Expert membership agreement | Logit cosine | Top 20 overlap | Next-token TV |
|---|---:|---:|---:|---:|
| Varied sparse input | 96.42% | 0.99279 | 18/20 | 0.113 |
| Repeated writing instructions | 86.58% | 0.95577 | 17/20 | 0.113 |
| Repeated coding instructions | 89.75% | 0.99655 | 19/20 | 0.077 |

Against the 1,024-row build with 512-position staged values, the smaller
tile and the asynchronous kernels produced identical recorded routes and
final logits on the sparse and writing fixtures.

On the independent one-token CPU probe the first different expert set
was at layer index 29. The CPU placed expert 192 eighth and 252 ninth,
0.01154 apart. CUDA selected 252. A CPU diagnostic emulating the native
warp tree on projections and TP reductions reduced residual RMS error
through layer index 2 to below 1e-7. At index 3 the error reached
3.85e-5. Later routing changed again, showing that matching GEMM order
alone does not reproduce the complete execution.

**Scalar probe resolved.** Feeding matching inputs to each stage isolated
four discrepancies in 655,360 normalized BF16 values. The first occurred
at layer index 3, branch 3, channel 1,524. A small device experiment on
the 320 FP32 norm arguments found 118 reciprocal square roots different
from CPU PyTorch. Computing the reciprocal square root in double and
rounding back to float still left 81 different results and three BF16
mismatches. Using SM86 rsqrtf reproduced all 655,360 values.

The optional `tests/reference.py --match-sm86` evaluation keeps matrix
products, bit unpacking, recurrence and routing on CPU. It uses the
native reduction order and PyTorch CUDA for reciprocal square root,
sigmoid and exponentiation. Starting from the checkpoint alone this
matched all 320 ordered experts and 248,320 final logits exactly on
token 760. The maximum reported residual RMS difference was 1.01e-7
relative. The default CPU evaluation remains a mathematically independent
control. This isolates scalar rounding effects on one token. It leaves
the larger Tensor Core prefill differences open.

A second test evaluates a four-token sequence with the same independent
implementation. It computes causal attention over prior K/V, rotary
embeddings, recurrent decay and readout, the four-tap convolution and
the first delayed PLE contribution. The oracle keeps explicit input lists
instead of the engine's history rings. On the final token it matched all
320 ordered experts and all 248,320 logits exactly, with maximum reported
relative RMS error 1.17e-7. This comparison uses SM86 elementary functions
including the trigonometric functions. The trace checks only the final
position. To repeat it pass --count 4 to both probe and tests/reference.py
with --match-sm86.

### Combining prefill and speculative decode

The private graph now keeps the BF16 draft experts tensor parallel. Both
cards receive the final residuals for all committed positions. A separate
output buffer holds up to five rows of vocabulary logits and candidates.
The final complete chunk saves its last target state before constructing
draft KV. A parallel PLE convolution uses the prior nine inputs and
updates history only after all positions finish. At 16K this build
reported 18,867,777,152 bytes per rank before auxiliary allocations.
Seed 0 matched the target-only routes, logits and 16 sampled IDs, with
two replays using seeded verification.

| First chat fixture, staged rejection | Writing | Code |
|---|---:|---:|
| Majority GPU combines both halves for decode | 197.44 | 301.43 |
| Paired gate and up projections, fused down projection and peer store | 205.09 | 313.39 |

Each number is a single warm trial in tokens/s, with normal stopping.
Both versions had 1,036 verification rounds and 1,885 outputs on writing,
546 rounds and 2,048 outputs on code. The second version computes both
halves of each selected expert on one card, sums the FP32 results before
the BF16 boundary and sends a copy to the other card. Both cards combine
the eight results in route order. The same 16K seeded check passed.
The three-input 10,080 result above excludes draft preparation.

### Warm 16K with draft preparation enabled

The next build scored only causal blocks, sharing 16 index keys across
four query positions in one warp. It sums the four positive head scores
in FP32 and writes relevance directly. Removing the intermediate matrix
saves 512.5 MiB per GPU at 16,400 positions and avoids scratch growing
with the context limit. The host also prefetches row tags and payloads.
This combination reached 9,822, 10,036 and 9,975 tokens/s, including
draft setup. First passes varied between 1.74 and 4.31 seconds.

The final change in this series reuses each unpacked down-projection
weight across 32 expert hits instead of 16. The two FP32 reductions
are still independent until their sum is rounded to BF16. The compact
job list also halves the maximum launch grid. The draft keeps its
checkpoint BF16 head. No vocabulary screening or added quantization.

| Pass | Seed 0 seconds | Seed 1 seconds | Seed 2 seconds | Pooled tokens/s |
|---|---:|---:|---:|---:|
| First | 1.71639 | 1.97558 | 1.96955 | 8,682 |
| Warm 1 | 1.62490 | 1.60638 | 1.64773 | 10,074 |
| Warm 2 | 1.59142 | 1.59387 | 1.59820 | 10,275 |
| Warm 3 | 1.60436 | 1.60609 | 1.59655 | 10,225 |

The warm median is 10,225 tokens/s. All three passes exceeded 10K.
The corresponding first-seed diagnostic reproduced all route IDs,
logits and 16 output IDs of the replicated projection build. A separate
synthetic test used 257 rows, eight routes, uneven expert counts,
both rank assignments and all three INT4/INT5 group formats. It
independently decoded weights from the logical bitstream and compared
every activated gate and down output for prefill and decode. All twelve
cases passed. Integer inputs and power-of-two scales keep products and
sums exactly representable. This checks placement, unpacking and
rounding boundaries separately from realistic floating-point drift.
The synthetic test substitutes device memory for the remote destination.
The full-model tests exercise actual NVLink.

### Fixed continuation comparison

For each fixture, feed the first 8,192 tokens, then score the next
64 fixed tokens one at a time, always using the same history on both
paths. The code input concatenated native model and GPU sources. The
documentation input used this log and the plan as they stood during
testing. Compare scalar and Tensor Core prefill in the same binary with
the causal index kernel, before the 32-hit down projection. No drafting.
These statistics use all 248,320 logits at temperature one before top-k
and top-p. Negative log likelihood is in nats per token.

| Input | Top ID matches | Mean shared top 20 | Mean TV | p95 TV | Maximum TV | Scalar NLL | Fast NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++ / CUDA | 64/64 | 18.80 | 0.01565 | 0.06915 | 0.12194 | 0.57595 | 0.60967 |
| Markdown | 58/64 | 18.73 | 0.03879 | 0.11191 | 0.18551 | 2.41707 | 2.40951 |

The six different top choices had scalar first-to-second margins
between 0.040 and 0.113 logits. Mean KL from scalar to fast was 0.00382
and 0.00985 nats respectively. These two short continuations cannot
establish quality parity. The fast arithmetic can change generated text.
A matched comparison to the serving fork remains outstanding.

The 32-hit kernel also reproduced all 31,784,960 logits in those two
continuations byte for byte against its 16-hit predecessor. An additional
diagnostic kept the large-batch graph, split residuals, expert placement,
NVLink transfers, parallel PLE convolution and pipelined DeltaNet. It
recomputed dense outputs with scalar warp reductions, ran scalar expert
products and reverted index and attention scoring to the scalar order.
**Every logit then matched the scalar control** across both continuations.
That diagnostic took 24.36 and 24.62 seconds to prefill each 8,192-token
prefix because it computed dense results twice. This localizes the observed
drift to the changed arithmetic paths. It does not establish identical
generated text or independently validate each Tensor Core operation.

### Variable prefill and context capacity

A fixed 8,192-row graph left up to 8,191 positions to scalar execution.
The new path captures one additional prompt-specific graph for the
largest remaining multiple of 32 at least 256. Up to 31 positions
after that use the existing smaller graphs. A residual chunk shorter
than 256 runs entirely on those small graphs. No padding tokens are
written to the recurrent state or KV. The input length can change
the reduction shape. Reuse of an arbitrary prefix across graph shapes
needs a separate equivalence check.

| Prompt | Target only warm tokens/s | With MTP warm tokens/s | Seeded IDs matched |
|---|---:|---:|---:|
| 2,113 varied tokens | 10,274 | 10,253 | 192/192 |
| 12,288 repeated word | 10,658 | 10,417 | 192/192 |
| 12,319 repeated word | 9,874 | 9,721 | 192/192 |

The private standalone candidate drops diagnostic outputs and allocates
workspace for at most the prompt length with a 32-row floor and 8,192-row
ceiling. The 50-token chat case saved 3.40 GiB per card, from 18,696,634,752
to 15,044,850,048 bytes in the reported arena subtotal. The earlier
full-size build at 16K returned the correct color at 10,618 tokens/s warm
on the original target-only repeated-word retrieval fixture.

Three repeated varied-ID 16K measurements on the standalone candidate
with MTP produced 10,114, 10,157 and 10,087 tokens/s after a first
pass of 8,543. The two warm first-fixture chat repeats gave 202.47 and
201.73 for writing and 311.69 and 311.17 for Python. First passes were
187.69 and 264.39. Acceptance and output counts were unchanged. These
chat prompts are short enough to use scalar prefill. Code throughput
after a long prompt and full-suite chat throughput are separate tests.

Longer repeated-word retrieval, one pass each with staged MTP,
BF16 KV and 32 greedy output tokens. Both answers contained the target
color. The first pass is after weight upload and graph capture.

| Prompt tokens | TTFT seconds | Prefill tokens/s | Decode tokens/s | Free MiB per card during run |
|---|---:|---:|---:|---:|
| 65,536 | 6.663 | 9,836 | 241.1 | 4,926–4,927 |
| 262,112 | 38.249 | 6,853 | 154.8 | 2,684–2,685 |

The final test filled the configured 262,144-token request budget.
These memory observations are samples. Low-diversity inputs cost
only 216 and 512 engram misses respectively. Retrieval of one value
cannot certify arbitrary long-context quality. The standalone build
still lacks the million-token tier and concurrent slots.

### Teacher forcing across six prefixes

A wider check scored the last 512 tokens of each sequence at total
lengths 1,024, 4,096 and 8,192. There were two text sources. One was the
public Qwen4 implementation in the serving fork, the other the native
README, plan and research notes concatenated in that order. These are
different fixtures from the 64-position check. Run the target once on
the prefix then feed one correct token back after each prediction. Use
the same checkpoint, BF16 engrams and BF16 KV. Disable speculation.
The paired comparison used the variable-size graph build with and
without Tensor Core prefill. The negative log likelihood (NLL) covers the
full vocabulary without sampling filters. Lower is better.

| Source | Length | Scalar NLL | Fast NLL | Scalar hits | Fast hits | Different top choices |
|---|---:|---:|---:|---:|---:|---:|
| Docs | 1,024 | 1.79292 | 1.80422 | 298 | 300 | 31 |
| Docs | 4,096 | 1.76445 | 1.76038 | 300 | 300 | 23 |
| Docs | 8,192 | 2.04760 | 2.06344 | 260 | 262 | 22 |
| Code | 1,024 | 1.38106 | 1.39795 | 391 | 390 | 6 |
| Code | 4,096 | 1.05447 | 1.06073 | 389 | 392 | 17 |
| Code | 8,192 | 0.59082 | 0.59540 | 439 | 445 | 12 |
| All 3,072 | | 1.43855 | 1.44702 | 2,077 | 2,089 | 111 |

The experimental path picked a different most likely token 3.61% of
the time. It gained 12 top-one hits but lost 0.00847 nats per token,
equivalent to about 0.85% higher perplexity on this sample. This is not
a task-quality verdict. The earlier serving measurements used different
sequences, so they cannot define an acceptance threshold for this sample.
A matched serving reference and an explicit decision about the numerical
change are still needed before treating this as a release candidate.

The standalone `score` command now supports aggregate checks of the final
N positions of text from stdin. Text and predictions stay in memory.
The diagnostic comparison used a private harness for per-position
disagreements. Only aggregate statistics are published.

### NUMA placement and direct I/O on the native path

A single socket exposes two NUMA nodes, six physical cores per node,
two SMT threads per core. The GPUs are on opposite nodes with a direct
NVLink connection. The active BF16 files are on a local ext4 NVMe on the
second node. This placement matters for storage reads and host staging.
The GPU peer stores in these tests do not pass through system RAM.

The native CLI uses buffered pread on cache misses. The separate SGLang
SSD reader already uses direct asynchronous reads aligned to 4 KiB.
All 11 files holding 128 BF16 tables opened with O_DIRECT. A probe of
one shard accepted 512 and 4,096 bytes at offset zero and rejected 256.
A 256-byte row can straddle a boundary, so read one or two aligned units
and extract the exact bytes. This is CPU storage I/O, separate from
GPUDirect Storage.

| Tokens per gather | First buffered | Direct 512 B | Direct 4 KiB | Repeated buffered |
|---:|---:|---:|---:|---:|
| 1 | 1,006 µs | 889 µs | 955 µs | 45 µs |
| 3 | 1,540 µs | 1,649 µs | 1,649 µs | 67 µs |
| 32 | 43.68 ms | 60.31 ms | 61.86 ms | 0.384 ms |

These are medians of four per-seed batch medians. Each pass created a
fresh 32 MiB engine cache. The native 12-reader pool fetched the same
seeded random ID sequences with 16 lookups per token. Each seed used
384 gathers for widths 1 and 3 or 96 for width 32. All outputs matched
byte for byte. The first buffered pass read about 4 KiB per miss according
to Linux process I/O accounting. Direct 512 averaged about 768 bytes and
direct 4 KiB about 4,352. Repeating the buffered pass usually issued no
storage reads. These counters measure kernel-accounted bytes, not NAND
operations. No page cache was dropped. Storage latency varied sharply,
including 14–59 ms across first-buffered 32-token batches by seed.
Ratios across those runs are unstable. Keep buffered reads by default.

Reproduce on Linux with the SM86 build and GNU linker. Set MODEL and
ENGRAMS to the checkpoint directories. The test compares identical
synthetic rows without modifying either file set. It prints memory and
offset alignment, file count, thread count, then width, seed, alignment
(0 means buffered), cache misses, OS read bytes, median, p95 and mean
microseconds. The fourth row for each seed repeats buffered reads.

~~~sh
g++ -std=c++20 -O3 -Isrc tests/engram_io.cpp build/sm86/libruntime.a \
    -pthread -Wl,--wrap=pread -o build/engram_io
build/engram_io "$MODEL" "$ENGRAMS"
~~~

Both GPUs received identical 4 KiB rows from pinned host buffers.
First-touch placement was verified from the process NUMA maps. Medians
from 101 synchronized copy pairs using strided destinations follow.
Ranges cover launching from each CPU node. No transfer includes the
time to duplicate data on the CPU.

| Tokens | One buffer on node 0 | One on node 1 | One local buffer per GPU |
|---|---:|---:|---:|
| 3 | 8.7–9.5 µs | 8.8–9.2 µs | 9.0–9.3 µs |
| 32 | 19.4–19.7 µs | 18.4–18.5 µs | 18.2–18.4 µs |
| 2,048 | 693–755 µs | 645–647 µs | 645–649 µs |

Even saving 110 µs eight times per 16K prefill is under 1 ms. A second
pinned buffer per GPU offers little here. Evaluate row locality separately.

The reader-affinity check used eight additional seeds, rotating and
reversing CPU sets. It recreated the native reader pool under each
affinity mask. Times below are medians of per-seed medians, with 64
gathers per seed at width 3 and eight at width 32. Warm buffered tests
used fresh engine caches after a page-warming pass. Linux reported
zero median storage bytes for those reads. All compared embeddings matched.

| 12 readers allowed on | Direct 512 B, 3 tokens | Direct 512 B, 32 tokens | Warm buffered, 3 tokens | Warm buffered, 32 tokens |
|---|---:|---:|---:|---:|
| Node 0 | 1.732 ms | 15.659 ms | 85 µs | 552 µs |
| Node 1, local to NVMe | 1.707 ms | 15.558 ms | 83 µs | 539 µs |
| One logical CPU per physical core | 1.735 ms | 15.681 ms | 95 µs | 627 µs |
| Both nodes unrestricted | 1.702 ms | 15.626 ms | 89 µs | 564 µs |

Allow both nodes. Confining the pool to node 1 saved little and leaves
fewer cores for other work. The storage phase of this sweep was faster
than the sustained 32-token run above. Compare within each sweep.


### Hardware measurements and kernel trials

Both SM86 cards report 82 SMs, 6 MiB L2, 100 KiB shared memory per SM,
65,536 registers per SM and a maximum 1,536 resident threads per SM.
Host cache sizes are 32 KiB L1 data and 512 KiB L2 per core, with four
8 MiB L3 domains. Do not assume one shared 32 MiB cache.

| Trial | Measured effect | Decision |
|---|---|---|
| INT5 vs INT4, group 128, 512 rows | Gate/up 213 vs 176 µs, down 479 vs 484 µs | Keep all 14 INT5 layers. The measured difference is under 1% of the full run |
| Shared probability tiles, 16K value kernel | 2,769 to 1,033 µs for 512 positions per tile, exact test outputs | Private. First warm varied-ID input improved from 3.089 to 2.805 s |
| 45 tile and unroll settings | 64 positions with unroll 8 took 1,166 µs vs 1,308 for 512 in the same sweep | Used in the combined test. 6,400 bytes shared and 70 registers per thread, three blocks per SM |
| Async activation staging, INT4 | Group 64 gate/up 581 to 537 µs, group 128 about 750 to 541 µs | Used in the combined test |
| Same staging for INT5 and down | INT5 gate/up 941 to 1,082 µs. All three down kernels slowed | Rejected |
| Warp shuffles for DeltaNet | 935 to 895 µs in isolation | Superseded |
| Six-stage asynchronous DeltaNet loads | 934 to 431 µs with 11,360 shared bytes, 55 registers per thread | Used in the combined test. All synthetic BF16 outputs and final FP32 state matched |
| Ping-pong DeltaNet output buffers, delay the last reduction one step | 1,686 µs vs 1,849 µs initially and 1,757 µs on recheck at 4,096 rows. BF16 output and FP32 state matched. | Test in full graph |
| Combine QKV, Z and two small projections in one 6,176-row weight matrix | 1.802 s on seed 0 vs 1.840 s. Adding a per-layer copy to combine the residual gates took 1.809 s | Try contiguous weight placement instead. Initial shared projection layout assertion caught noncontiguous tensors before execution |
| Smaller DeltaNet blocks with 4, 8 or 16 output columns | 972 µs best against 926 µs at 32 columns on 2,048 rows, all outputs and state matched | Keep 32 columns. Higher occupancy alone did not help |
| Overlap scratch allocations across phases and transpose HC outputs via shared memory | 1.13 GiB less per GPU, 2.160 s vs 2.167 s on the first 16K input | Memory win. No clear speed change. Identical outputs on both 2,113- and 16,384-token checks |

Isolated timings are CUDA event measurements. Frequencies, memory traffic
and compiler allocation vary between trials. Compare within each sweep.
A separate GPU 0 trace of the fused expert build on repeated 16K filler
spent about 265 ms in DeltaNet recurrence, 168 ms on attention values,
150 ms on INT4 gate/up, 95 ms on INT5 gate/up and 146 ms on down
projections. The largest cuBLAS kernel families together consumed over
550 ms. This breakdown uses summed device durations from a traced run,
not a time-to-first-token comparison.

The grouped expert test uses exact small integers and power-of-two scales,
and checks gate/up, down and peer writes for all three checkpoint formats.

The local [Humming kernels](https://github.com/vllm-project/humming)
separate global-to-shared staging, register loads and the MMA loop.
[vLLM Marlin](https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/marlin_template.h)
pipelines asynchronous loads and reuses scale information within groups.
[FlashInfer prefill](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/prefill.cuh)
stages KV tiles for reuse. The private tests adapt these ideas to the
checkpoint layout and keep the attention probabilities in FP32. No
third-party kernel source is included in the CLI.

## Earlier measurements and implementation history

## 2026-12-27 — first native TP2 path

Two RTX 3090s with NVLink, SM86, one peer-capable GPU per NUMA node,
24 logical CPUs and 32 GiB of guest RAM. All GPU trials ran in isolation.
The cgroup used 29 GiB memory.max, 28 GiB memory.high and zero swap.
There was no service or host tuning. These sections describe successive builds. See the [live BF16 sweep](BENCHMARKS.md#live-bf16-throughput) for more recent rates.

### First implementation

- One process, two CUDA devices. Eager mode uses one worker per rank.
  The optional two-device graph is launched from one thread. Placement is
  reported by the hardware command. Thread affinity tuning is pending.
- Packed gate and up projections are sharded by matching intermediate
  rows, down projections by intermediate columns. Packed zero points
  follow the output dimension. The LM head is split by vocabulary.
  Other dense weights and recurrent state were initially replicated. Per-rank
  checkpoint weight storage is 14,385,080,576 bytes with the indexer.
- Twenty-one layers use asymmetric INT4/g64, five use INT4/g128 and
  fourteen use INT5/g128. The loader reads safetensors in bounded chunks
  and preserves packed integers and BF16 scales. Products are accumulated
  in FP32 with BF16 inputs and explicit BF16 rounding at layer boundaries.
  Logits, routing scores and recurrent state use FP32. No further checkpoint
  quantization, reduced draft vocabulary or relaxed acceptance is used.
- The BF16 engram cache reads 16 rows of 128 elements per token from a
  second checkpoint. It verifies hash metadata against the primary model.
  It uses eight ways and LRU within each set. A miss performs a buffered
  positional read. Consecutive warmup rows fill every set. Storage reads
  can hit the OS page cache. No direct I/O or background lookahead yet.
- Full attention projects four learned index queries and one key per
  token for longer sequences. It averages complete groups of four keys,
  applies normalization and text RoPE, selects 512 blocks and appends
  up to three uncompressed tail tokens. BF16 KV allocation follows the
  requested length. The selector has a synthetic test at the 262,144
  token cap. The largest end-to-end test reached 2,067 prompt tokens at that stage.

### Correctness evidence

| Check | Result |
|---|---|
| Native tokenizer vs checkpoint pattern and tiktoken | 105 IDs matched, including Unicode and controls |
| Bigram and trigram addresses | 1,680 IDs matched, including an EOS boundary |
| BF16 bytes | 16,384 warm rows and 4,096 requested rows matched raw bytes |
| INT4 and INT5 device unpacking | Both GPUs passed cross-word and strided synthetic tests |
| Synthetic top-eight tie rule | Both GPUs selected 0 through 7 with equal weight |
| Five-step DeltaNet vs double reference | Max absolute state error 6.16e-8, BF16 output error 6.10e-5 |
| Sparse selection vs stable CPU sort | Both cards passed 2,047 through 2,055 boundary cases, 4,099, 262,143 and 262,144 |
| Independent CPU calculation for synthetic ID 760 | CPU and GPU top ID 2614, cosine 0.99998128, max absolute logit difference 0.08699 |
| Layer RMS and routing on that token | Max relative RMS error 0.001486, 305/320 matched by position, 319/320 by membership |
| Eager peer and forced host fixed probe | Byte-identical layer RMS, routes and full logits |
| Seeded code continuation | All 96 IDs through EOS matched across eager peer, graph peer and graph host |
| Sparse path smoke test | A repeated synthetic 2,067-token prompt recovered the requested color |

The CPU reference uses PyTorch to evaluate the first position with
independent integer unpacking, dense contractions and an analytic
zero-state recurrence. Its top-one test passed. Fourteen positions differed by ordering and one selected expert differed
by membership. The route change needs investigation before claiming
numerical parity.
No SGLang teacher-forced comparison has established a tolerance yet.
One successful retrieval does not establish long-context quality.

### Development timings

These are short, single-run measurements taken at different stages.
Loading time is excluded from generation rates. The first token is
excluded from decode timing. No performance target had passed at this stage.

| Stage and fixture | Observation |
|---|---|
| Initial greedy completion, five input tokens, 16 generated | 53.8 tokens/s |
| Seeded code, 11 input tokens, 96 generated, eager NVLink | 70.7 tokens/s |
| Same code, graph NVLink | 62.9 tokens/s |
| Same code, graph pinned host on the NVLink machine | 72.0 tokens/s |
| Sparse graph, 2,067 prompt tokens and 12 generated | 26.17 s to first token, 64.2 decode tokens/s |

The peer memcpy API failed during capture. Direct peer reads inside the
combine kernel worked after both ranks published their partial results.
Two alternating partial buffers avoid a read/write race across layers.
A later clean source build with the indexer enabled repeated the code
fixture at 60.3 eager, 78.8 graph peer and 74.3 graph host tokens/s.
All three continuations matched. The ranking changed between builds
and trials. Forcing host
copies on a bridged machine does not measure a physical unbridged rig.

### Cache sizing

The initial 18 GiB warm run used 18.65 GiB peak RSS. A later 22 GiB run
used 22.72 GiB. Both reached the reclaim threshold while streaming the
model. Live counter checks showed zero max and OOM events. Reclaimable
file pages count against the cgroup and are absent from these process RSS
figures. Read-block accounting alone cannot establish physical SSD traffic.

A second pair used the same build with sparse attention support, eager
peer execution and the first synthetic writing fixture. Temperature was
1.0, top-p 0.95, top-k 20 and seed 42. Both runs filled the row cache
before uploading model weights. The prompt was 27 tokens. The generated
256-token ID streams had identical digests.

| Cache | Peak RSS | Hits / lookups | Hit rate | TTFT after upload | Decode | Total process time |
|---|---:|---:|---:|---:|---:|---:|
| 18 GiB | 18.65 GiB | 2,227 / 4,512 | 49.4% | 403 ms | 64.5 t/s | 84.58 s |
| 22 GiB | 22.72 GiB | 2,660 / 4,512 | 59.0% | 343 ms | 70.8 t/s | 109.95 s |

The larger cache avoided 433 row misses and showed 9.8% higher decode
throughput in this pair. Startup cost increased. Filesystem cache state
and load time varied, and the runs were consecutive. Do not extrapolate
a causal speedup from one pair. Retain 18 GiB for the private profile
until concurrent and vision memory pressure can be tested.

## 2026-12-27 — graph, transport and speculation experiments

### Decode speed

These development comparisons use the first lighthouse and Python fixtures
from scripts/baseline.py, a 64 MiB BF16 engram cache, NVLink, temperature
1, top-p 0.95, top-k 20 and seed 42. Each produced 256 tokens. Rates exclude
upload, graph capture and the first token. Warm trials reset state and the
random number stream, keeping the row cache. The original runs were single
passes. The improvement includes differences in cache state. These two
prompts cannot establish performance on the full 16-prompt release suite.

| Native path | Writing tokens/s | Code tokens/s |
|---|---:|---:|
| Original graph, single pass | 73.5 | 62.7 |
| Fixed depth 3, seeded verification, warm | 158.5 | 245.0 |
| Adaptive, seeded verification, warm | 168.7 | 238.7 |
| Fixed depth 3, rejection, warm | 181.9 | 258.0 |
| Adaptive, rejection, first pass | 177.2 | 246.4 |
| Adaptive, rejection, warm | 187.2 | 259.9 |

Both seeded modes reproduced the original 256 IDs for each prompt.
Rejection mode produced different text. The adaptive rejection run tested
four proposals for 24 verification rounds. Writing used three for the
remaining 71 rounds and code used four for all 60. The mean number of
tokens emitted per round including the target token was 2.65 and 4.18
respectively. A high acceptance rate alone cannot predict throughput.
The CLI defaults to fixed depth three with seeded verification to preserve
replay and avoid capturing four verification graphs for every process.

### Identical-output chat comparison

A separate comparison fed the original binary the manually rendered chat
turn and the tuned one the same token sequence via --chat. Both used the
same sampling parameters, an initially empty 64 MiB row cache and a
256-token limit. The original used target-only graphs, the new executable
used --adaptive with seeded verification. SHA-256 digests of the printed
ID sequences matched on both prompts. Rates exclude the first token.

| Chat task | Original first pass | Tuned first pass | Tuned warm repeat |
|---|---:|---:|---:|
| Writing | 66.4 | 140.7 | 148.8 |
| Python | 72.1 | 211.5 | 218.2 |

First-pass speedups were 2.12× and 2.93×. This comparison measures the
whole native path. The filesystem cache was uncontrolled and the original
binary ran first. The tuned build reached first token in 105 and 112 ms
after model load and graph capture versus 566 and 576 ms originally.

### Sustained decode and prompt format

The longer test uses the first two fixtures above and adaptive rejection
sampling. Both raw and chat inputs generated 2,048 tokens. The first pass
starts with an empty 64 MiB engram cache. The filesystem cache is uncontrolled.
The second pass shares the engram cache and resets sequence state. These
measurements exclude model load, graph capture and prefill.

| Prompt format | Writing first / warm | Code first / warm | Timing |
|---|---:|---:|---|
| One Qwen4 user turn, reasoning off | 131.2 / 148.9 | 219.1 / 231.6 | Tokens/s after the first token |
| Raw text continuation | 200.5 / 207.5 | 213.7 / 227.4 | Tokens/s after the batch containing token 128 |

Use the chat numbers to estimate interactive speed. The fast raw writing
continuation repeated the request instead of directly answering it. Its
2,048 tokens contained 246 distinct IDs versus 666 with chat formatting.
One 512-token section had only 57% distinct eight-token spans. All four
sections in the chat output had 100% distinct spans within each section.
These counts measure repetition only. Generating with
normal stop tokens also reached 2,048 tokens on both raw prompts.

The chat runs averaged 1.91 emitted tokens per verification round for
writing and 4.14 for code. Writing spent 1,048 of 1,072 rounds at two
drafts, while code spent all 494 at four. Warm engram waits were 0.012
and 0.008 ms per emitted token. Warm GPU replay and coordination accounted
for 6.67 and 4.28 ms respectively. On the first pass the engram waits
were 1.12 and 0.35 ms. More row cache alone has little room to improve
these warm results. The larger local cache remains untested with this build.

The CLI option --chat reproduces the checkpoint's one-turn system, user
and assistant delimiters with an empty thinking block. The user text is
encoded separately so literal control tags cannot become protocol tokens.
The two fixtures matched the manually rendered token sequences (50 and
51 IDs). Use scripts/native.py --chat for the first row and scripts/native.py
for the second. Neither row establishes a release score. A full suite and
a fresh SGLang baseline are still required.

### Prefill

A synthetic 2,067-token retrieval request took 26.17 seconds to first token
on the initial graph, 6.20 seconds with eight-position prefill and 4.35
seconds after projection and attention tuning. A target-only trial after
sharding the output projection reached 4.24 seconds. Including the first
decode, that last figure is about 488 input tokens/s. The repeated input
has very few distinct engram keys. This is far below the 9,000 tokens/s
goal on a different 16K workload. Model upload is separate and generally
took 8 to 12 seconds in the last trials. These tests did not prewarm GiBs
of engrams or flush the operating system's file cache.

### Changes and checks

- SM86 kernels transpose packed INT4 and INT5 values in place at upload.
  Each lane reads eight values at a time. Integer zero points and BF16
  scales are unchanged. BF16 pairs accelerate dequantization. Dense
  matrices and their inputs use matching 128-bit loads. FP32 dot products
  retain the previous lane ownership and accumulation order. The fixed
  full-logit probe was byte-identical across the layout changes.
- Both ranks own half the attention heads, DeltaNet state and attention
  output rows. Complete BF16 outputs are gathered before residual updates.
  Each device still computes all four residual streams. Rank weight bytes
  fell from 14,385,080,576 to 13,100,900,736. Including the BF16 MTP layer
  and its sparse indexer brings that to 13,985,580,928. KV, workspaces and
  recurrent snapshots cost extra.
- Prompt rows reuse weights in groups of eight. The recurrent kernels
  consume rows in order. Attention evaluates exponentials and divides in
  parallel and retains the serial FP32 denominator sum. A pool of at most
  11 helpers plus the caller issues independent positional reads. Duplicate
  rows in a chunk share a read. Only the caller updates set-local LRU.
  Speculative cache lookups include rejected tokens. The hit count is
  therefore a measure of attempted work.
- Every target and draft head still scores the full vocabulary. For
  top-k up to 32 each device sends its 32 best entries per 1,024-token
  tile. Stable ties use ascending IDs. Wider sampling copies full logits.
  Rejection uses the filtered target and draft probabilities. The accepted
  mass is their pointwise minimum and rejection draws from the normalized
  positive difference. The unit test enumerates a small distribution.
- Verification snapshots convolution and FP32 recurrent state after each
  prefix. KV and index keys are addressed by position. A 16-position ring
  preserves any unfinished group of four across speculative rollback.
  An early restore cleared the index ring along with the recurrent
  snapshots. The corrected restore copies only the recurrent fields.
  All 192 seeded IDs agreed with target-only generation after a varied
  2,113-token prompt. First token took 4.47 seconds with speculation.
  Warm decode measured 138.2 tokens/s on that specific request. The target and draft
  indexers each use their own checkpoint tensors.
- The two-GPU suite checked packed layout, tied shortlists, routing,
  recurrence and sparse selection. A seeded 96-ID completion matched across
  eager, target graph, pinned staging, adaptive MTP and host depth one.
  The independent CPU first-token comparison retained the same discrepancy
  in one routed expert. Numerical parity with SGLang remains unverified.

### Packaging

A separate extraction of the allowlisted archive built for SM86 with
the same dependency headers, passed CTest and inspected the real MTP
catalog. Independent builds produced different executable digests.
Byte-reproducible binary packaging remains open.

### Remaining work at the end of the first tuning pass

1. Locate the first altered routing cutoff against a serving reference.
   Independently verify multi-position logits and the draft distribution.
2. Optimize prefill. The serial recurrence and scalar FP32 matrix paths
   remain expensive. Validate any change to reduction order separately.
3. Measure all 16 fixtures with fresh comparable baselines, long-context
   behavior, concurrent traffic, CPU affinity and cache pressure. The
   initial 18 and 22 GiB numbers above predate the faster graph path.
4. Keep the production launcher separate. The native engine still lacks
   the eight-slot scheduler, shared prefix cache, million-token FP8 backing,
   multimodal encoder, API service and release packaging.

### Design references

- [Strata](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md)
  motivates testing verified prompt lookup and avoiding redundant verification.
- [Strata dual-3090](https://github.com/q8atnight/strata-dual-3090/blob/main/dual3090/README.md)
  suggests recurrent prefill parallelism and topology-aware splitting.
- [Basalt](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md)
  suggests measuring compact row caches and asynchronous loading.
- [Dual-3090 vLLM work](https://github.com/lulakien/qwen4-35b-a3b-2x3090)
  suggests small GEMMs, routing fusion and overlapping communication.
- [NInfer](https://github.com/ashalliants/ninfer-3090/blob/master/docs/maintainer/qwen4-exp-model.md)
  motivates independent arithmetic checks and a separate checkpoint layout.

These are leads for experiments. No throughput comparison against other
engines has been established under the same precision, prompt and timing rules.

## 2026-12-27 — second tuning pass on SM86

The private tests again used the 29 GiB scope, zero swap, an empty 64 MiB
engram cache per process, and no active serving instance.

### Research leads and rejected alternatives

- [Strata](https://github.com/Niko1221/Strata/blob/master/docs/HOW_IT_WORKS.md)
  uses verified predictions for repeated spans. In a 384-token chat sample,
  four-token matches occurred at 49 candidate code positions and zero story
  positions. Only two code matches predicted the next six tokens. A short
  match alone gives a poor signal to skip the learned drafter.
- [Strata dual-3090](https://github.com/q8atnight/strata-dual-3090) uses
  peer memory for experts. Our two cards already hold every expert.
  We tested publishing completed attention channels to the peer while
  writing the local result, keeping the pinned-host fallback.
- [Basalt](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md)
  and [NInfer](https://github.com/ashalliants/ninfer-3090/blob/master/docs/maintainer/qwen4-exp-model.md)
  motivated experiments with register reuse, expert layouts and staged drafts.
  Fusing gate/up activation and interleaving down-projection tiles together
  lost about 1% on both short prompts. We kept separate activation.
- [The dual-3090 vLLM recipe](https://github.com/lulakien/qwen4-35b-a3b-2x3090)
  uses INT8 for several dense projections and draft weights by default.
  Those measurements use different precision. We kept the BF16 tensors.
- The local SGLang fork uses grouped normalization, specialized
  hyper-connection combination, and a request-local accepted-token window.
  The native engine fuses residual injection and RMS normalization with an
  explicit BF16 round in between. The reference SGLang serving path and
  launch script are unchanged.

### Short chat experiments

First writing and Python fixtures, 384 output tokens, warm second pass,
seed 42, temperature 1, top-p 0.95 and top-k 20. Adaptive rejection mode.
All variants in the table matched both original ID streams. Run-to-run
variation matters for differences around 1%.

| Cumulative change | Writing tokens/s | Python tokens/s |
|---|---:|---:|
| Previous native build | 154.0 | 248.3 |
| One-warp expert selection and vectorized draft projections | 156.8 | 252.6 |
| Precompute paired zero points and scales | 163.8 | 266.9 |
| Reuse arena space and reduce down projections in eight-lane groups | 166.0 | 271.8 |
| Fuse residual injection and norm, retain recurrent columns across rows | 167.2 | 272.0 |
| One warp per attention score and stable block ranking | 168.7 | 276.1 |
| Wider hyper-connection blocks and direct peer stores | 171.1 | 280.8 |

The first prototype retained the checkpoint metadata in a second buffer.
Reusing its arena saved 462.75 MiB per GPU compared with that prototype.
The recurrent state allocation serves as temporary storage only during
upload and is cleared before use. A 2,067-token repeated retrieval input
took 3.43 seconds to first token after the attention changes.

With four proposals and 1,024 output tokens, the mean first-draft overlap
(sum of per-token minima of the filtered probabilities) was 0.596 for
writing and 0.889 for Python. Raising the draft probabilities to a power
between 0.5 and 1.7 and renormalizing improved this by less than 0.002
on the first proposal. We kept the original sampling temperatures.

### Lossless layout and speculative execution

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
The checkpoint probe matched the previous binary byte for byte. At 384
tokens, the layout plus the preceding kernel changes reached 179.6 writing
and 297.1 Python with unchanged output IDs. The additional metadata and
layout changes raised MTP weights from 13,985,580,928 to 14,269,350,528
bytes per device, about 271 MiB extra. State, graph, workspace, KV and
CUDA context memory are separate.

With `--staged`, the first 24 verification rounds use four drafts each.
After that, a sampled proposal whose filtered draft probability is below
0.8 ends the current chain. It stays in the batch for target verification.
For example, a weak second proposal still gets checked. Only the cost of
the third and fourth proposals is avoided. Only full-depth rounds update
the adaptive ceiling. The ceiling uses accepted draft counts and can
change after each 128 such rounds. This is per generation. It does not
select a policy by prompt, language or benchmark category.

The deterministic path reuses the target random stream. The rejection
path accepts with probability min(1, p/q), with p and q computed after
filtering, and samples from normalized positive p minus q on rejection.
Shortening a chain can change which random draws are consumed under
rejection sampling. Compare generated IDs across kernel builds with the
same policy. Compare the rejection law separately. Raw repetition,
forced continuation after EOS and very predictable code all affect
throughput substantially.

### Tracking the remaining decode cost

First chat fixtures, 1,024 generated tokens, second pass, same sampler and
seed as above, now using `--staged --rejection`. Every row matched both
1,024-ID streams from the staged prototype.

| Cumulative change | Story tokens/s | Python tokens/s |
|---|---:|---:|
| Staged drafts and selective BF16 loads | 189.9 | 297.6 |
| Split attention value channels and tune expert launch sizes | 191.5 | 299.6 |
| Publish expert partials to peer memory in the down projection | 193.0 | 303.4 |
| Publish output channels to peer and use eight-lane mixing | 194.3 | 307.8 |
| Tune projection and hyper-connection blocks | 195.9 | 306.5 |
| Read accepted recurrent state directly | 196.7 | 306.7 |

The new peer writes carry BF16 activations or FP32 expert partials.
Captured cross-device events separate producers from consumers. The
pinned-host path remains available. A rejected suffix previously required
a copy of approximately 31 MiB per rank before the next step. Now the
first convolution and DeltaNet operations read the selected prefix slot.
KV positions and the index ring continue to use position-based rollback.

### Full continuation suite on the direct rollback build

Eight writing and eight coding prompts, each with a fresh process, a
first pass and three warm repeats. NVLink, 64 MiB of BF16 engram rows,
temperature 1.0, top-k 20, top-p 0.95, seed 42, staged rejection, raw
text, forced 2,048 tokens, no prompt lookup. Each repeat resets sequence
state and reuses only the weights and engram cache. Exclude the entire
batch containing token 128. Pool the remaining tokens over elapsed seconds
within each category and take the median of the three warm rates. The
model upload took 8.59–12.17 seconds outside timing.

| Workload | First pass | Warm 1 | Warm 2 | Warm 3 | Warm median | Goal |
|---|---:|---:|---:|---:|---:|---:|
| Writing | 207.87 | 227.48 | 227.01 | 226.59 | 227.01 | 200 |
| Code | 279.20 | 302.30 | 301.88 | 301.12 | 301.88 | 300 |

Per-fixture warm medians follow script order, in tokens/s.

| Fixture | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Writing | 297.0 | 311.9 | 193.1 | 221.1 | 211.1 | 199.2 | 229.7 | 206.0 |
| Code | 305.5 | 291.3 | 304.7 | 307.9 | 294.9 | 330.8 | 293.8 | 290.2 |

This clears the two CLI continuation rate thresholds. The benchmark
ignores stop tokens and does not inspect generated text. The first two
writing prompts are particularly fast. Raw prompts can induce repeated
instructions and should not be used to predict chat speed. Removing the
first two writing fixtures puts the remaining six near 209 tokens/s.
There is no matched SGLang HTTP run or release-quality claim here.

### Follow-up after the continuation suite

These changes were measured separately from the full-suite table.

- The shared expert computes matching gate and up rows in the same block,
  rounds them to BF16 and applies SwiGLU. The router can run alongside
  the independent shared down projection. Draft input matrices are reused
  across verification rows. Draft experts now publish their FP32 partials
  directly to the peer as well.
- Each vocabulary tile emits a sorted run. The CPU merges the heads of
  244 runs to obtain up to 32 global candidates before applying the
  existing sampling function. On synthetic runs at k=20, this took
  3.5–3.8 microseconds versus 22–23 for the previous partial sort.
  The test compares IDs and cumulative probabilities, including ties.
  The unfiltered path remains available for larger k.
- Vectorized residual updates use shared memory to restore the precise
  pre-existing order of the FP32 sum of squares. A synthetic two-row
  kernel test took 2.75 microseconds versus 3.62.
- The query and key rotation and KV stores share one launch. Larger index
  selections merge up to 4,096 scored groups at once. The isolated
  selector at 16,384 positions took 19.46 microseconds versus 53.07,
  and at 262,144 it took 328 versus 926. Just above the switch at 4,100
  positions it cost 17.44 versus 16.51. All selected IDs matched.
  These are selector timings only.

Warm one-turn chat, normal EOS, the first story and Python fixtures,
temperature 1.0, top-k 20, top-p 0.95, seed 42. Rates exclude the first
token. Both runs used the original QAT expert types and BF16 engrams.

| Fixture | Previous native adaptive rejection, max 2,048 | Updated staged rejection first pass | Warm 1 | Warm 2 | Updated output length |
|---|---:|---:|---:|---:|---:|
| Story | 148.9 | 191.4 | 202.8 | 201.8 | 1,885 |
| Python | 231.6 | 301.1 | 310.7 | 310.0 | 2,048 |

The prior adaptive policy used a different random stream. The complete
updated chat output IDs matched the earlier staged build on both prompts.
The story stopped early. The Python run reached the cap. This pair is
a focused test of interactive behavior and cannot represent all chats.

For an optional copy path, we measured how often matching a recent
four-token span would have predicted the next three tokens. On the
long Python continuation, only 71 of 361 matches did. On the story
it was one of 22. The opt-in `--lookup` path only considers exact matches
of 16 tokens in the original prompt. A hash collision can lose a match.
The final equality check prevents a collision from selecting a different
span. After the first MTP draw, a match may supply the remaining proposals.
Each copied token is verified as a point distribution, including the
usual residual correction in rejection mode. None of the throughput
tables use prompt lookup.

### Prefill test

The separate target-only `--prefill-16k` test reads 16,384 prompt tokens
and generates 12 greedy tokens. It puts a color in the first line,
repeats a filler word and asks for the color in the last line. Prompt
length divided by time to first token was 608.12 tokens/s on the first
pass and 601.56 warm with eight-row graphs. The final answer contained
the expected color. First-token times were 26.942 and 27.236 seconds
excluding upload and graph capture. This is a cache-friendly synthetic
input. Across both runs only 200 of 524,640 engram addresses missed.
The 64 MiB cache and this input tell us little about a real document.

The initial Nsight trace on the short chat prompt showed approximately
19 ms in expert kernels, 18 ms in hyper-connection projections and 10 ms
in the attention input projections on GPU 0 before the first token.
This earlier trace cannot explain all long-context costs. In particular
the short prompt did not exercise sparse selection. Even with the faster
selector, these small matrix-vector groups do not approach 9,000 tokens/s.

### Wider prefill and chat recheck

We tested the same varied 2,113-token prompt with target-only graphs and
32 sampled continuation tokens. The 32 IDs were identical for all three
builds. Warm times to first token were 3.270 seconds with eight rows,
2.776 with 16 and 2.656 with 32. The 32-row build also repeated the 16K
retrieval test at 757 first and 745 warm tokens/s, recovering the color.
Wider projections reuse more weights without changing the order of the
within-row FP32 reductions.

The combined build dispatches 32 rows, then groups of eight and then
individual steps. It captures only the required prefill widths, apart
from the existing single-token paths. The ring holds 64 positions to
protect the preceding three keys while staging a chunk. On the same chat
workload the wider per-rank workspace and rollback allocations cost about
30.5 MiB more per device.

| Chat fixture | First pass | Warm 1 | Warm 2 | Warm TTFT after loading | Distinct 8-token spans |
|---|---:|---:|---:|---:|---:|
| Story, 1,885 tokens | 187.4 | 203.7 | 202.6 | 76 ms | 100% |
| Python, 2,048 tokens | 303.5 | 311.9 | 311.1 | 83 ms | 97.65% |

The two complete output ID sequences again matched the earlier staged
build. The distinct-span statistic is a repetition check only. It cannot
assess the story or determine whether the generated Python works.

### Validation after combining the prefill paths

- Both CMake presets passed CTest. An independent extraction of the
  source archive also built for SM86 and passed CTest with the pinned
  dependency tree. The source list excludes local configuration, weights,
  binaries, traces, generated IDs and timing logs.
- The CPU comparisons checked 105 tokenizer IDs, 1,680 row addresses,
  16,384 warmed and 4,096 requested BF16 rows, and 32-row versus
  single-token lookups. The invalid UTF-8, oversized cache and truncated
  checkpoint cases failed as expected.
- Both cards passed BF16 layout round trips and the cross-word INT4 and
  INT5 tests. The full packed-tile test matched per-lane FP32 results
  for INT4 groups of 64 and 128, and INT5 groups of 128. Signed score
  ordering, ties, recurrence and sparse selection also passed.
- A sampled 96-token sequence matched on eager, graphs, forced host
  transfers, fixed host MTP and the two adaptive paths. With a varied
  2,113-token prompt the target-only path produced the same 192 sampled
  tokens as staged verification. The copy test generated 256 identical
  greedy tokens with target-only and prompt lookup, and checked that
  some proposals really came from the prompt.
- The independent CPU probe still matched the top ID with cosine
  similarity 0.99998128 and maximum logit difference 0.08699. Expert
  membership matched in 319 of 320 selections. This difference predates
  the tuning pass. The tests cannot establish equivalence to SGLang.

### Combined scalar build, continuation rerun

Same 16-fixture procedure with the 32/8-row prefill graphs and the
follow-up decode kernels. These are single-request raw continuation
measurements. They do not include a server, client latency, natural
stopping, prefix reuse or a matched SGLang baseline.

| Workload | First pass | Warm 1 | Warm 2 | Warm 3 | Warm median |
|---|---:|---:|---:|---:|---:|
| Writing | 223.04 | 237.81 | 237.35 | 236.97 | 237.35 |
| Code | 302.00 | 316.31 | 315.73 | 314.80 | 315.73 |

| Fixture | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Writing | 310.6 | 326.0 | 201.9 | 231.3 | 220.7 | 208.2 | 240.0 | 215.4 |
| Code | 319.7 | 304.5 | 318.9 | 321.7 | 308.9 | 345.9 | 306.9 | 303.6 |

The two decode thresholds are met on this workload. The scalar CLI is still
far behind the historical serving system for prefill. Service parity,
long context, concurrency and numerical validation remain open.

### 2026-12-28 · Sampling parity

The generation CLI and native server share the [model-card presets](SERVING.md#sampling-and-controls).
With a fixed seed, omitting the sampling fields matched supplying all six
explicitly for thinking and non-thinking requests on each of the five
generation routes. On one synthetic prompt, speculative CLI generation
matched all 48 target-only token IDs in each mode. The target-only runs
used explicit presets. A separate check covered rejected draft histories.

Non-thinking generation now uses a presence penalty of 1.5 by default on
the CLI. Penalties require full logits. The historical CLI benchmark script
sets presence to zero explicitly so its workloads remain comparable.
Use the [CLI guide](CLI.md) to reproduce earlier greedy behavior.

### Larger host engram cache · 2026-12-28

This experiment predates the [full lossless cache](BENCHMARKS.md#lossless-bf16-cache).
The [packed metadata](ARCHITECTURE.md) keeps the eight-way LRU order
and original 256-byte BF16 rows. A randomized 100,000-access CPU test
compared victim selection and hits with a reference LRU. The checkpoint
test matched 16,384 warmed and 4,096 requested BF16 rows on a small
cache. The full-size private server ran at 27,136 MiB with vision, MTP,
eight slots, 8,192-row Tensor Core prefill, long KV and no GPU row cache.

| Host payload | Row capacity | Metadata | Table coverage by capacity |
|---|---:|---:|---:|
| Previous 24 GiB | 100,663,296 | 480 MiB | 62.91% |
| Packed metadata, 24 GiB | 100,663,296 | 96 MiB | 62.91% |
| Packed metadata, 26.5 GiB | 111,149,056 | 106 MiB | 69.47% |

Readiness took 106.78 s. In 33.49 seconds of mixed bursts, 11,232
generated tokens matched isolated controls. The test included 124 jobs,
four visual requests, three cancellations and bursts of ten clients.
Peak sampled anonymous, kernel and shared memory combined was 28,185 MiB,
487 MiB below the 28 GiB soft threshold. File cache triggered soft reclaim.
The 29 GiB cap and zero swap were unchanged. No hard-limit or OOM events.
This short run cannot establish worst-case memory use.

First and repeated 384-token native requests measured 232.86 and 244.58
decode tokens/s for writing, 304.50 and 319.55 for code. These are
single observations on the first benchmark fixtures. No paired speedup
claim. To repeat the stress portion use the guarded test below.

~~~sh
scripts/guarded.sh python3 tests/release.py stress --config local.toml --cache-mib 27136 --warm --hot-mib 0 --seconds 32
~~~

### Engram precision and host memory · 2026-12-30

The [paired accuracy measurements](BENCHMARKS.md#what-changes-with-the-engram-table)
hold the packed experts and scorers fixed. Original BF16 rows reduced
mean forward KL against Transformers BF16 from 0.05401 to 0.05270.
Across the complete MMLU-Pro split, 1,525 answer letters changed while
the total correct differed by only seven. The two sampled BFCL runs
also differed in serving configuration and draws.

The [host memory comparison](BENCHMARKS.md#host-ram-and-engram-speed)
separates first encounters with new text from repeated prompts. Lowering
the entire BF16 workload's hard limit from 29 to 13 GiB, with the same
headroom for engine allocations, increased mean process storage reads
from 187 to 412 MiB per fresh request. Repeating the same text required
no additional host cache fills in either setup. An inventory sweep alone
would miss much of the storage cost. The next test for capacity planning
is interleaving unrelated documents under multiple active clients.

### Can a page hold all the rows for a token? · 2026-12-30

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
321,705 distinct rows touched 327,442 file pages in the original
combined export, counting both pages for a straddling row. Covering each
such row independently with 512-byte sectors would request 218,215,424
bytes before grouping. These are layout estimates. They omit eviction,
chat wrapping, file cache hits and storage scheduling.

The [exporter](../scripts/stitch_engrams.py) now separates the engram
tensors from other weights and aligns each engram shard's payload to
4 KiB. The 256-byte rows then fit inside individual 512-byte sectors
and 4 KiB pages. Padding costs at most 4,095 bytes per engram file.
The [prefill trials](BENCHMARKS.md#bf16-prefill-read-experiments)
used the existing unaligned files. The reader handles boundary crossings
without a second copy of the weights or a dedicated filesystem.
