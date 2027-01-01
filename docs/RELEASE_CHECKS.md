# Native release checks

| Environment | Start here | What you can establish |
|---|---|---|
| No GPU or checkpoint | [CPU tests](../CONTRIBUTING.md) and [packaging](PACKAGING.md) | Core behavior, harness checks and consistency of the published tables |
| Local checkpoint, CPU only | [Engram source](#checking-the-engram-source) | Tokenization, storage, row decoding and protocol handling |
| Server already online | [Speed](#live-speed-checks) and [accuracy](#accuracy-checks-on-a-running-service) | Serial and concurrent timings, served answers and response formats |
| Dedicated GPU pair | [Release suite](#running-the-checks) and [context sweep](#context-and-verification-profiling) | Throughput, capacity, behavior under load and regressions |
| Independent reference | [Numerical tests](#numerical-comparison) and [original weights](#original-checkpoint-comparison) | Layer, logit and distribution comparisons |

Record the checkpoint, engram source and execution settings before
comparing results. See the [warm BF16 profile](DEPLOYMENT.md#warm-bf16-profile),
the [measured FP8 profile](DEPLOYMENT.md#measured-fp8-profile)
and [BF16 engram quality results](BENCHMARKS.md#quality-and-agent-results).

For checks that start a GPU model, use an authorized idle window with the
other server stopped. Do not interrupt an active server. Use one GPU
workload at a time. The [build instructions](../README.md)
and [serving guide](SERVING.md) describe the checkpoint and memory requirements.

## Live speed checks

Use one warm loopback server and a quiet window. The [benchmark client](../tests/live_speed.py)
requires Python 3.11+ and no model files. Set `CORDITE_API_KEY` in its
environment for an authenticated service. Verify the [BF16 profile](DEPLOYMENT.md#warm-bf16-profile)
first. Confirm `draft_vocab = "adaptive"` in `/server_info` and enable
`presence_top` and `group_decode` in the server configuration. Confirm
`draft_projection=balanced` in startup logs for a matching layout.
Use deltas of the [projection counters](SERVING.md#decode-scheduling)
to distinguish adaptive eligibility from actual reduced-head use. Leave
`batch_pair` and request-level copying off. Do not start a second server. Running the three commands sequentially
reproduces the workload behind the [headline results](BENCHMARKS.md#live-bf16-throughput).

~~~sh
mkdir -p build
python3 tests/live_speed.py --max-length 261120 --repeats 3 > build/context-bf16.jsonl
python3 tests/live_speed.py --answers --repeats 3 > build/answers-bf16.jsonl
python3 tests/live_speed.py --answers --direct --repeats 3 > build/direct-bf16.jsonl
~~~

Use `python3 scripts/benchmark_summary.py --check` to validate
the published tables and README against the [aggregate records](3090-nvlink.json)
offline. The commands above collect a separate run.

The first command sends 45 requests. Omit `--max-length` for a shorter
run through 16,384. The second sends six requests using the first two
1K cases with a 4,096-token budget and xhigh. The third repeats those
six requests with explicit `reasoning_effort: "off"`. All three use the
[same prompt generator](../tests/workloads.py), seed 42, mode-specific
sampling defaults and an empty cache salt. The client
checks idleness and stable request counts before each request. It retries
overlaps up to twice and requires a stable reported profile. Another
client can still arrive during a long generation. Expect minutes of GPU
work and possible prefix eviction. No prompt text or generated text is
saved. Response digests exclude random tool IDs. Require a final
`complete` record and report any overlaps when comparing runs. For a second
traffic check on systemd, sum the aggregate `Inference` log entries over
the test interval. With these one-pass requests, `finished` and
`prefix_bypasses` should equal the request count, `prefilled` should
match the sum of input tokens and `decoded` should equal the sum of
generated tokens minus one per request. Include the last reporting
interval. Reject the comparison if other callers contributed work.

### Live concurrent throughput

Reserve all eight slots for the [concurrency measurements](BENCHMARKS.md#eight-clients-on-the-live-bf16-service).
Each command uses the existing server, rejects unexpected request
counts and stops on non-idle boundaries. A burst can still delay a
client who arrives after the check. Use a quiet server. The client
saves counters and timing only.

~~~sh
python3 tests/live_throughput.py > build/eight.jsonl
python3 tests/live_throughput.py --widths > build/widths.jsonl
~~~

The first command primes the 16 [prompt fixtures](../scripts/baseline.py)
with 96 tokens each, then times three bursts per workload at 384
tokens per stream. The second sends 256 tokens per stream at each
width, first ascending, then descending, then ascending again. Each
lane uses the first code prompt and seed 42 plus its zero-based index.
Both use the [stream timing code](../tests/concurrency.py), native
`/generate`, an empty cache salt, temperature 1, top-p 0.95, top-k 20
and `ignore_eos=true`. Require a final `complete` record and repeat
the log reconciliation above, including the 16 priming requests in
the first check. The client stops starting bursts after 105 seconds.
A slower machine may need a longer reserved window and a higher
deadline in [the client](../tests/live_throughput.py).

### Sustained decode with adaptive drafts

Run the [original sustained workload](BENCHMARKS.md#sustained-single-stream-decode)
on the same warm, idle server. For an authenticated endpoint the
baseline script reads `SGLANG_BENCH_KEY`. It sends one warmup, then
48 serial native requests. Allow several minutes without other clients.

~~~sh
python3 scripts/baseline.py --port 5000 > build/sustained-bf16.jsonl
~~~

Require six suite rows and a final pair of medians. Omit `--historical`
to generate 2,048 tokens per prompt. Timing starts after the update
containing token 128. The script rejects prefix hits and retractions.
It uses fresh cache salts and no fixed seed. Expect some run-to-run
variation. Keep these rates separate from chat decode and burst timing.

## Accuracy checks on a running service

The [live runner](../tests/live_accuracy.py) sends synthetic and benchmark
requests to an existing Cordite server over loopback. It requires no
GPU access or restart. The examples below use the default port. Pass
`--port` to change it. If the server requires authentication, set
`CORDITE_API_KEY` in the client environment. Use Pillow for image
fixtures and PyArrow for the GSM8K sample. Use Python 3.11+. The
first command runs standalone. The last requires both datasets linked
below. Run each group separately to control the amount of traffic.

~~~sh
python3 tests/live_accuracy.py --fixtures
python3 tests/live_accuracy.py --reasoning
python3 tests/live_accuracy.py --reasoning-depth
mkdir -p build
python3 scripts/benchmark_summary.py --bf16-reference > build/context.json
python3 tests/live_accuracy.py --reference build/context.json
python3 tests/live_accuracy.py --arc build/arc100.json --gsm8k build/gsm8k.parquet
~~~

The runner waits for BF16 KV, empty active, paused and waiting queues
and a stable admission counter for half a second before each generation.
Increase `--quiet` for a busier service. It gives up after ten minutes
without an opening. This is a client-side check. A request can arrive
during generation and share compute or KV capacity. The client never
cancels another request. It excludes overlapping counters and treats
an unverifiable replay as a failed comparison. Watch the pause and
overlap counters in the summary. Normal cache eviction remains possible.

The runner uses xhigh and the configured sampling defaults with fixed
seeds. The depth comparison also tests high. Only the repeat and depth
tests use private cache salts. The other requests
use an empty salt to bypass prefix reuse. No prompt or generated text
is written to the report. The runner does not execute functions or
request built-in search.

- `--reasoning` compares a tool-enabled follow-up across four seeds and
  four history representations. It checks that historical text, the
  `reasoning` alias and text parts produce identical input IDs. For each
  of seven pairs it compares the raw token sequence from `/generate` with
  streamed Chat Completions text and usage. A zero-length thought is
  valid when the raw tokens also show an immediate close. Extra thinking
  spans or a tool call are outside this fixture. Run it on an idle server.
- `--reasoning-depth` sends four requests on an idle service with prefix
  caching enabled. A synthetic coding session includes a large tool result
  and a new question about a Python queue. For each effort it compares
  cold raw generation with a cached Chat stream at seed 131, about 63K
  input tokens and an 8,192-token cap. The reasoning block must close
  and an answer must follow. The test reports normalized repeated lines
  and a small set of English phrases about composing an answer. The
  density measure counts phrase starts in a sliding 512-character window.
  These counts are diagnostic only. Repeated code can inflate them and
  paraphrases can escape detection. The runner neither executes the
  generated code nor scores its correctness.
- `--fixtures` checks identical answers and nonzero prefix reuse, six
  spatial color pairs across PNG, JPEG and WebP, nine streamed function
  cases with typed arguments and progress labels, two synthetic result
  turns, and nine retrievals near 8K, 16K and 32K tokens. The requested
  record changes value and appears at 10%, 50% or 90% of the filler.
- `--reference` accepts JSON lines from an isolated
  [context_http run](#context-and-verification-profiling) or a JSON
  array of those records. The example extracts the synthetic reference
  from the compressed BF16 run with adaptive drafts.
  Match the draft policy and isolate requests for a seeded replay.
  Switching to full drafts can change both the digest and MTP counters.
  For the FP8 profile use `scripts/benchmark_summary.py --reference` and the matching FP8
  checkpoint and [profile](DEPLOYMENT.md#measured-fp8-profile) with
  full drafts, `presence_top = false` and `group_decode = false`.
  Different hardware, kernels or sampling defaults can change answers.
  The client compares the nine 1K, 8K and 16K cases,
  checking message digests, token counts and MTP counters. Tool IDs
  are excluded. A match checks repeatability on these fixtures.
- `--arc` uses [ARC-Challenge rows 0–99](#arc-and-continuation-comparison)
  with a 1,536-token cap. `--gsm8k` uses the first 25 rows of the
  [GSM8K main test split](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet)
  with a 2,048-token cap. File checksums pin both inputs. The runner
  scores the final answer after whitespace trimming. The `exact` score
  requires just the correct capital letter or integer. The `correct`
  score also accepts the same answer surrounded by one pair of Markdown
  bold markers. Extra explanations, incomplete responses and ambiguous
  answers get no credit. Scores are descriptive. Only fixture errors,
  reference mismatches and execution failures produce a failing exit.

Use these samples to check the deployed generation path. They do not
measure full benchmark accuracy, perplexity or numerical parity with
another checkpoint.

## Checking the engram source

For embedded BF16, use the [single-directory configuration](../README.md#build-a-single-bf16-engram-checkpoint)
in `combined.toml`. After the CPU build below, verify the export without GPUs.

~~~sh
python3 tests/stitch_engrams.py
build/cpu/cordite inspect --config combined.toml --mtp
build/cpu/check_cache data/combined data/combined
python3 tests/checkpoint.py build/cpu/cordite combined.toml
~~~

To verify a [second-drive copy](../README.md#copy-the-bf16-table-to-a-second-drive),
keep the original `model` path and set `engrams = "data/fast/table"` in
`split.toml`. Check both configurations independently.

~~~sh
build/cpu/cordite inspect --config split.toml --mtp
build/cpu/check_cache data/combined data/fast/table
~~~

The default is BF16. To test the bundled FP8 rows with a CPU build,
set `engram_format = "fp8"` in the root of a separate configuration
file. Keep the server configuration unchanged. The CPU test can
omit `engrams` entirely. Substitute the directory containing the
QAT checkpoint for `data/qat` below.

~~~sh
cmake --preset cpu
cmake --build --preset cpu --target cordite unit check_automatic check_hub check_compression check_cache check_protocol -j 1
ctest --preset cpu --output-on-failure
python3 tests/api_contracts.py build/cpu/check_protocol --strict
build/cpu/cordite inspect --config fp8.toml
build/cpu/check_cache data/qat --fp8
build/cpu/check_protocol fp8.toml
python3 tests/api_contracts.py build/cpu/check_protocol fp8.toml --strict
python3 tests/checkpoint.py build/cpu/cordite fp8.toml
~~~

The [API regression suite](API_COMPATIBILITY.md#regression-tests) runs
offline with a temporary byte vocabulary in CI. Repeat it with the checkpoint
configuration to test the real tokenizer before deploying parser changes.

CTest checks [Hub cache handling](../tests/hub.cpp), all three image decoders
and [automatic placement](../tests/automatic.cpp) offline.
It exercises nested cgroups, swap and memory limits, cache metadata,
display reservations, vision placement, explicit overrides and the
two-slot fallback. The hardware inputs in those tests are simulated.

The unit tests cover E4M3FN spacing, signed zero, both NaN encodings,
invalid scales, nearest-even rounding, row capacity, read failures
and LRU eviction. The real checkpoint test warms a 4 MiB payload,
then compares scalar and batched lookups, skipped IDs, shard boundaries,
same-set collisions and GPU-only staging on the host. Run
`build/cpu/check_cache data/qat data/bf16` to exercise the original
rows with both directories available.

For a separate arithmetic check, interpret each byte using
`torch.float8_e4m3fn`, cast to FP32, multiply by the checkpoint's
BF16 scale promoted to FP32 and cast the result to BF16. Compare
the 16-bit patterns of finite results. For the two NaN encodings,
compare classifications. Check the first and last rows of every shard.
The [CPU measurements](BENCHMARKS.md#bundled-fp8-engram-reconstruction)
cover the full table and report error relative to the original rows.

For GPU validation in a separate idle window, build the SM86 test
executables and use the same workloads, prompts, cache settings and
sampling in both modes. Record `engram_format` and
`engram_host_capacity_rows` from `/server_info`. A fixed MiB budget
holds twice as many FP8 rows until the table fits. For a separate
equal-row comparison, use half the BF16 MiB setting for FP8.
Include cold and warm lookups, long-context transitions, speculative
decoding, vision and tool calls. A pure weight comparison cannot
establish any change in token throughput or model quality.

The layer, distribution and complete-choice comparisons with
Transformers still require the original checkpoint path in `engrams`
for the baseline model and its configuration. When testing FP8, set
both paths and `engram_format = "fp8"`. The native engine reads only
the QAT directory. The Python QAT reference decodes the bundled FP8
rows independently, while the original reference stays BF16.

## Scheduler pressure tests

Use the SM86 build and two idle NVLink peers.
Run each command separately with the production server stopped.
The synthetic server binds to loopback and uses an ephemeral
key. The Python pressure tests use a 512 MiB host row payload by default.
The [measured run](BENCHMARKS.md#shared-context-under-load) used a
larger warmed cache. Allow several minutes per long test.

~~~sh
cmake --build --preset sm86 --target unit check_automatic check_hub check_compression check_protocol cordite check_device check_resident
ctest --preset sm86 --output-on-failure
build/sm86/check_protocol local.toml
scripts/guarded.sh build/sm86/check_device
scripts/guarded.sh build/sm86/check_resident local.toml --growth
scripts/guarded.sh build/sm86/check_resident local.toml --inference
scripts/guarded.sh build/sm86/check_resident local.toml --local-draft
scripts/guarded.sh python3 tests/api.py build/sm86/cordite local.toml 128 0
scripts/guarded.sh python3 tests/pressure.py build/sm86/cordite local.toml
scripts/guarded.sh python3 tests/pressure.py build/sm86/cordite local.toml --overflow
~~~

- CPU checks cover explicit and omitted output limits, pausing,
  resumption and cancellation in both pool sizes with two slots.
- The resident check compares 315 full target vectors per precision
  at widths two through eight after overlapping and disjoint moves, then
  compares a live BF16 crossing with a fresh E5M2 continuation.
- The separate `--inference` run checks 13 synthetic prompts around
  sparse attention and prefill boundaries. It compares every FP32
  vocabulary score for 13 forced steps before and after prefix reuse.
  Then it checks 128 sampled IDs against target-only decoding with
  identical target draws. The latter comparison disables speculative
  rejection because that policy consumes different random draws.
- With adaptive drafts enabled, `--inference` compares reduced proposal
  IDs and cumulative probabilities against masking a full projection
  in both KV layouts. `--local-draft` forces the layout without a middle
  weight copy using host transport. Run these tests separately.
- The HTTP test fills the active and waiting slots, checks HTTP 429
  and drops connections during queueing and active generation.
- Both pressure tests check six active plus two queued 150K requests,
  cancel them and check idle recovery. The normal test completes
  eight 100K prompts. The overflow test fills the pool after four
  generated tokens per request and checks the final token counts,
  moves, pauses and replay. Both verify a subsequent BF16 request.

## Running the checks

From the engine directory, build the sm86 preset including check_teacher. Use
a Python 3.11+ validation environment with NumPy, Pillow, openai and anthropic.
Python is only needed for the tests. The server is native.

~~~sh
python3 tests/release_unit.py
scripts/guarded.sh python3 tests/release.py clients tool_inference stress retrieval --seconds 60 --length 4096
~~~

The second command starts a single authenticated server on a random loopback
port, runs four workloads and reaps that process on exit. It requires vision,
eight slots, the long-context allocation and the configured hot tier. The
runner disables built-in search credentials in the child, uses synthetic
inputs and prints aggregate JSON lines. Check the exit status. A successful
short check does not establish long-context quality or stability over hours.

Resource checks sample GPU temperature, GPU free memory and scope anonymous
RAM every five seconds. A hard-limit event, OOM, failed monitor, scheduler
error or lingering request fails the check. Short peaks between samples may
be missed. The guard sets a 29 GiB hard limit, a 28 GiB high watermark and
zero swap. The suite defaults to 128 MiB for host rows and a request for 1,024 MiB of
mirrored hot rows, capped at 670 MiB with the default Tensor Core plan. Increase only after checking available memory. The hot
tier borrows unused long KV storage. Set --hot-mib 0 for a control.

On NVLink, compare automatic GPU placement with host-only lookups.
The paired check loads vision, runs Tensor Core prefill, exercises
eight lanes, switches to long KV and back, then compares 21 complete
final-position logit buffers byte for byte. Run under the usual guard.

~~~sh
cmake --build --preset sm86 --target check_hot -j1
scripts/guarded.sh python3 tests/hot.py build/sm86/check_hot local.toml --auto
~~~

For serving comparisons pass `--hot-mib auto` to `tests/release.py`.
Keep the same host budget and prompt set on both runs. Check the
per-card allocations and [cache counters](SERVING.md#automatic-gpu-row-cache).

To verify [device lookup](SERVING.md#gpu-lookup-for-a-full-fp8-table)
in one process, select the FP8 source, confirm enough RAM to pin the
full payload and run the service with these additional options.

~~~sh
scripts/guarded.sh build/sm86/cordite serve --config local.toml \
    --bind 127.0.0.1 --long-kv --warm --cache-mib 19532 --hot-mib device --verify-hot
~~~

The startup check runs automatic host lookup first and device lookup
second on the same weights. Each uses six passes over 1,024 fixed input
IDs followed by 32 teacher-forced tokens. The first and last passes
also exercise five-token verification and independent decode across
the configured slots. With eight slots this checks 45 full vocabulary
vectors per comparison against the first host pass. The middle four
passes report median prefill and decode rates without sampling or
comparing buffers inside the timed region. The check then switches
to long KV and back and clears the diagnostic counters before serving.
Scores describe this fixed sequence. Compare normal sampled generation
separately. A failed check exits before the HTTP listener starts.

### Single-stream execution check

Use a dedicated idle window with NVLink. The driver uses a 512 MiB
host row budget, no GPU engram cache, eight slots and the selected
engram format. Run it separately from any server.

~~~sh
cmake --build --preset sm86 --target check_device decode_profile -j1
scripts/guarded.sh build/sm86/check_device
scripts/guarded.sh build/sm86/decode_profile local.toml --solo
~~~

The first run stores a reference in memory. Every subsequent configuration
must reproduce 100 full FP32 vocabulary vectors and 96 compact shortlists
byte for byte. The cases include both sides of the vocabulary split,
both KV tiers, one to four draft steps, and two to five verification
positions. The long-tier fixture uses 1,024 tokens in the long layout.
It does not fill the million-token window.

For 1K, 8K and 16K histories, exclude ten initial rounds and average
32 fixed rounds. Each timed round uses four draft launches and one
five-position target launch. The sum of their wall times excludes
sampling and the separate state stash. Only the event run inserts
timing nodes. The head interval covers the rank-zero vocabulary
matrix projection. The graph interval includes the final two-device
join. Host overhead is the residual, which includes launch and input
preparation. First prefill includes graph capture and possibly cold
file access. Measure steady-state prefill at the HTTP layer.

To measure the sampled path in a separate idle window, run the
following command on each build with the same checkpoint and tokenizer.
Select the execution settings in the corresponding configuration first.
The following example uses a fully warmed FP8 table and device lookup.

~~~sh
scripts/guarded.sh python3 tests/release.py solo_http --config local.toml \
    --cache-mib 27136 --hot-mib device --warm
~~~

Compare the six measured request pairs by prompt length and seed.
The first seed 42 request at each length warms up the path. Check
the message digests and the three MTP counters before interpreting
rate differences. This uses xhigh and the default thinking sampler,
bypasses prefix reuse and requests 192 generated tokens.

### Context and verification profiling

Use the same idle machine, model, engram format and NVLink topology
for all passes. The offline driver hardcodes grouped verification,
sharded draft embeddings and prepared prefill weights for this comparison.
It uses a bounded, repeating 4,096-ID fixture, eight slots, a 512 MiB
host cache and no GPU row cache. Do not extrapolate this host hit rate
to natural prompts.

~~~sh
scripts/guarded.sh build/sm86/decode_profile local.toml --stages
scripts/guarded.sh build/sm86/decode_profile local.toml --tune
scripts/guarded.sh nsys profile --sample=none --cpuctxsw=none \
    --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop --kill=none --wait=all --output=build/stages-trace \
    build/sm86/decode_profile local.toml --trace-stages
nsys export --type=sqlite --output=build/stages-trace.sqlite build/stages-trace.nsys-rep
python3 scripts/decode_stats.py --stages build/stages-trace.sqlite
~~~

The two untraced sweeps restore the same prefix at every depth. Each
trial measures 16 full-acceptance rounds after four settling rounds.
The first two settling rounds compare all vocabulary logits and then
compact shortlists with the initial control, including the draft calls.
Each configuration checks 24 full and 24 compact vectors per history,
288 vectors in total. The final control must also match. No warmup
or graph capture time enters the timed rounds. The two time columns
are total draft time and target time per round. Add them once.

| Variant bit | Experiment |
|---:|---|
| 1 | Share mixer weights within a warp |
| 2 | Share compressed keys across queries |
| 4 | Assign separate warps in a block to positions using the same mixer weight |
| 8 | Keep the query in registers and interleave four head reductions |
| 16 | Fetch eight stripes of scores per selection loop |

Zero is the control. The first two bits are exclusive to `--stages`.
The second sweep uses all combinations of the last three bits. The
separate trace captures the control on the five BF16 histories. The
analysis requires all 210 synchronous NVTX ranges and one shortlist
per device per range. It reports milliseconds per call. See the
[trace interpretation](DECODE_PROFILE.md#where-verification-time-goes).
Keep raw traces and SQLite exports private.

To measure **sampled** throughput separately, run the following
workload with the [measured FP8 configuration](DEPLOYMENT.md#measured-fp8-profile).
For a control on the same binary, copy the file and set only
`stripe_mix`, `scan_index` and `batch_select` to `false`. The published
comparison used separate builds. For each configuration take the
median decode rate per task across the three passes. Use all nine
requests per length for median prefill and pooled decode.

~~~sh
scripts/guarded.sh python3 tests/release.py context_http --context-repeats 3 --config local-fp8.toml \
    --cache-mib 27136 --hot-mib device --warm
~~~

The prompt sizes include formatting and tool definitions. This workload
checks for zero reused prefix tokens, one admitted request per case
and active speculation. It uses xhigh, seed 42 and a 192-token cap,
with normal stopping and no external tools. The client function must
supply the expected numeric argument. Message digests exclude the
request-specific tool ID. Compare digests, token counts and MTP
counters before comparing rates.

### SDKs, tools and vision

Before live tests, run CTest and the offline protocol check. The unit
suite compares 4,096 filtered distributions with a separate full sort,
enumerates rejection sampling on 1,225 draft and target pairs and checks
full logits and shortlist transitions with a mock device. The protocol
suite uses the checkpoint tokenizer for 212 valid argument orders and
subsets, checks labels with leading underscores and injects invalid
completions to test the output validator separately. It checks guidance
selection for each API, mixed strict and best-effort calls in one
response and the merged newline token that represents an empty string.
It also compares Responses prompt tokens with omitted and false strict
flags, and checks that all three APIs preserve malformed best-effort
markup as text in both streaming and non-streaming responses.

~~~sh
scripts/guarded.sh python3 tests/release.py clients
~~~

OpenAI SDK checks cover model discovery, streamed and regular chat, stream
usage, completions, Responses and streamed function calls. Anthropic SDK
checks cover Messages, streaming and counting. All three tool-capable APIs
must reconstruct a function name and typed arguments, accept a synthetic
tool result in history and answer using that result. The clients also check
left/right color order in JPEG, PNG and WebP images. No real function or
search provider is invoked. A client SDK round trip does not certify the
deployment configuration of a particular UI or agent.

### Tool inference and numerical diagnostics

Run both checks before reporting a tool regression fixed. The first
checks what clients receive. The second bypasses tool decoding and
compares raw model predictions with identical token histories.

~~~sh
scripts/guarded.sh python3 tests/release.py tool_numerics tool_inference_strict
scripts/guarded.sh python3 tests/release.py tool_inference
~~~

`tool_inference` runs 24 streamed cases with synthetic search and URL
tools, three reasoning settings, default and explicit sampling, automatic
or disabled cache reuse and both speculative sampling policies. It checks
the finish reason, IDs, argument names, label structure, requested URLs
and optional count type. Two further turns require the model to use
distinct mock venues absent from the request. No tool is executed.

`tool_inference_strict` repeats these checks with explicit Chat
`strict: true`, closed objects and a required, nullable integer count on
search functions. This changes the rendered schema. Report the runs
separately. The original best-effort suite still fails if a generated
call violates the client contract.

`tool_numerics` checks two histories. The fixed [SM86 case](RESEARCH.md#tool-arguments-at-a-prefill-boundary)
must select the object opener (token 4754) for prefill lengths 892
through 900. This is a fixed regression expectation. The independent
[BF16 and QAT references](RESEARCH.md#numerical-agreement-with-transformers)
can disagree on that token. The second history comes from fresh
generation and can land at a different position. It must agree across
its own nine splits. Both checks reject divergence in preceding tokens.
Report raw inference separately from client conformance and throughput.

### Client concurrency and stream interference

~~~sh
scripts/guarded.sh python3 -u tests/release.py scaling interference --hot-mib 0
~~~

`scaling` starts 1, 2, 4, 8 or 10 simultaneous HTTP requests with
a barrier, reversing the sweep order on alternating trials. Each width
runs four times, alternating writing and code across the requests,
with fresh KV, a fixed seed per lane and trial, normal speculative
rejection and 256 forced output tokens each. Each burst's aggregate
rate divides all generated tokens by wall time from first send to last
completion. The report gives the median burst rate and the median of
individual request rates. Both include queueing, prefill and SSE.
First-token latency measures the first increase in the raw stream token
count. Gap samples measure adjacent increases. Tail percentiles use
nearest rank. In small samples p95 can be the maximum.

`interference` times a fresh 16K prompt before and after warming the
row cache, then submits that prompt during a 384-token writing stream.
It compares the largest gap and client duration with the same seed
in isolation. The prompt starts after at least 16 streamed tokens.
Different draft depths can change random draws. This checks delays,
while the following stress test compares exact generated IDs.

### Independent decode widths

~~~sh
scripts/guarded.sh python3 -u tests/release.py decode_widths --cache-mib 512 --hot-mib 0
~~~

Use `--binary` to run the same client against a saved executable.
The workload first compares 21 seeded 96-token outputs with isolated
controls using `speculative_rejection=false`. It then enables normal
sampling for three passes at 1, 6, 7 and 8 streams with 256 output
tokens per request. `total_tps` gives the median wall rate as in
`scaling`. `common_tps` pools tokens and seconds in the common decode
interval as in `eight_stream`. Queued bursts above capacity need a
wall-time metric because there might be no overlap.

### Eight-stream comparison with SGLang

~~~sh
scripts/guarded.sh python3 -u tests/release.py eight_stream --cache-mib 24576 --warm --hot-mib 0
~~~

Use a smaller host budget when needed and record it with the numbers.
The full workload uses the [same prompt strings](../scripts/baseline.py)
as the dual-3090 comparison. Each of the 16 prompts first generates
96 tokens to warm the server. The three groups are all eight stories,
the first four code prompts plus the last four stories, and all eight
code prompts. Each runs three bursts of eight simultaneous raw
completions, forcing 384 tokens at temperature 1, top-p 0.95, top-k 20
without a fixed seed. Fresh salts prevent KV reuse. Total measured
output is 27,648 tokens.

`overlap` counts cumulative token deltas from the last first-token
arrival to the first stream's final token. `wall` counts all output
from the earliest send to the last token arrival. Each rate divides
summed tokens by summed seconds across the three bursts. These
differ from the medians and 256-token streams of the scaling test.
The report also gives overlap divided by eight as an average per stream.

### Reasoning latency and branch reuse

~~~sh
scripts/guarded.sh python3 -u tests/release.py chat_timing prefix_timing --hot-mib 0
~~~

Four fixed one-line questions run once per reasoning effort with
temperature zero and a 2,048-token cap. Record the server's first
generated token and the first non-whitespace content observed over SSE
separately. The latter includes transport and any hidden reasoning.
A missing answer is counted and excluded from its latency median.
The strict answer check ignores case, surrounding whitespace and a
final period. This checks channel behavior and latency on simple tasks,
not reasoning quality. No generated text is stored.

The cache check uses an exact repeat of a 16K input, a one-token append
and a single-token change at position 12,000. For each case compare 32
seeded outputs against two controls with different salts. The report
contains the actual number of restored tokens and time to first token.
A fresh salt prevents prefix reuse but does not clear host or GPU rows.

### Terminal checkpoint verification

~~~sh
scripts/guarded.sh build/sm86/check_replay local.toml
scripts/guarded.sh python3 -u tests/release.py prefix_timing prefix_replay --hot-mib 0 --cache-mib 512
# This last check also requires prefix_cache = true on a trusted test server.
scripts/guarded.sh python3 -u tests/release.py prefix_cost --hot-mib 0 --cache-mib 512
~~~

`check_replay` compares raw FP32 scores in memory for the entire target
and draft vocabularies. It exercises nonzero slot and KV offsets, changes
the draft successor, replays saved state and compares the grouped short
path against single-token steps. Both KV tiers cover 64 rows, the
maximum graph width and a 32-row terminal graph after 64 and 2,048
tokens. The latter exercises sparse selection. No score trace is written.

`prefix_replay` checks 14 exact prompt lengths, plus five series of
appends and edits. Each request samples 32 tokens using seeded normal
rejection. The control bypasses caching. The five timed repeats use the
automatic namespace if enabled and a stable explicit salt otherwise.
Branch tests switch seeds between requests to exercise fresh sampling.
At 64 tokens, growing the prompt to 128 changes the first graph width
and must miss. The 16,383 to 16,385 case must restore 8,192 tokens and
produce the same 32 output IDs as a fresh control.

`prefix_cost` alternates six pairs of fresh 16K requests after priming
the engram rows. An empty salt bypasses reuse. A unique nonempty salt
per pair enables snapshot capture without any prefix hits. The test then
times seven exact repeats with the salt omitted. Client time covers JSON
serialization, loopback HTTP, generation of one token and response parsing.

### Sustained load

~~~sh
scripts/guarded.sh python3 tests/release.py stress --seconds 600
~~~

Every cycle mixes 8, 8, 8, 10 and 2 arrivals. It exercises a visual request,
a mid-stream cancellation and fresh salts that put pressure on the prefix
cache. Text lanes use distinct seeds, penalties and top-k settings. They
compare every token with isolated 96-token outputs using target-draw
verification. This keeps the sampling stream independent of speculative
depth. A complete cycle always runs. The requested duration excludes startup
and isolated reference generation. Inspect the checks on real batch width,
cancellations, cache hits, isolation and output equality, plus sampled memory
and temperature. Memory growth alone may reflect previously untouched cache
pages. Repeat with --warm to separate the two effects.

### Matched million-token comparison

Only run this on a dedicated idle loopback test server. It sends one
uncached request that occupies almost all KV capacity. Launch each
server separately and wait for readiness. Use the same native binary
and tokenizer config for both clients. If the server needs a key,
supply it privately via `SGLANG_BENCH_KEY`. Avoid request logging.

~~~sh
python3 tests/million.py --port "$TEST_PORT" --config local.toml
~~~

The [measurement client](../tests/million.py) hashes the one million
input IDs before sending them and reports only timing, counts and
whether the answer matched. Confirm the same hash for both servers.
The 128-token greedy completion ignores EOS. The client measures
time to first token from the start of the POST after JSON serialization,
then divides the change in cumulative completion tokens by the elapsed
time between the first and last token-bearing events. A speculative
server can send several tokens in one event.

The [full-window test](#full-window-retrieval) below uses a different
length and generation policy. In the SGLang configuration tested here
adaptive speculation reserved five additional token slots. The native
1,048,544 + 32 reservation therefore exceeded SGLang's input check by
five. The matched test leaves ample headroom in both servers.

### Full-window retrieval

~~~sh
scripts/guarded.sh python3 tests/release.py retrieval --length 1048544 --needle-percent 50
~~~

This sends 1,048,544 actual input IDs with room for 32 output tokens. The
test inserts one requested record among distractors at a chosen depth in
repeated filler. It checks the first answer word, zero cached input tokens,
the server-reported prompt length and actual KV tier, then issues a short
chat and checks that the hot tier returned. The 3-hour HTTP timeout allows for slow long-context prefill. Use 262112 and 262144 to guarantee BF16 and E5M2 respectively
for an isolated 32-token ceiling. An intermediate prompt can cross
during decode, depending on when generation stops. Depth is a percentage of available filler. The exact token offset
is printed. A single correct answer does not establish general retrieval
quality. Vary depth and run representative documents before deployment.

### Tensor Core HTTP prefill

~~~sh
scripts/guarded.sh python3 tests/prefill.py build/sm86/cordite local.toml
scripts/guarded.sh python3 tests/prefill.py build/sm86/cordite local.toml --hot-mib 3341 --shard-hot
~~~

Both tests require CUDA peers. The second also requires NVLink. The
oversized budget exercises automatic capping. Both runs launch an
authenticated loopback server with vision, long KV and eight slots.
Each round pools three 16,384-token inputs, with prefix reuse disabled.
Divide 49,152 by the sum of server-reported times to first token.
The first round includes graph capture and cache misses. The reported warm rate is
the median of the next three rounds. Check the separate replay,
interleaving, prefix and KV switch tests before accepting the result.
The switch check sends 262,144 actual input tokens and one output
token, then waits for idle BF16 before comparing the short answer.

### HTTP throughput

~~~sh
scripts/guarded.sh python3 tests/release.py throughput --cache-mib 1024
~~~

This uses scripts/baseline.py against the private server. It warms the model,
runs three full suites of eight writing and eight code prompts and forces
2,048 generated tokens per request. Each run excludes the initial 128 tokens
and any overlapping boundary chunk from sustained decode timing. The
benchmark pools tokens over time within each category, then uses the median
of three passes. It also reports TTFT and stream gap percentiles. The gate
returns status 2 below 200 writing or 300 code tokens/s after the
remaining suites and final health checks complete. Sampling is
stochastic. Record the cache sizes, machine load and warmup state with each run.

## Numerical comparison

Build the same tests/teacher.cpp driver in a separate candidate checkout,
linked against that candidate's model and device code. It accepts the config
path and an optional `--tensor-core` switch. Stdin supplies a prefix count, suffix count, then
integer token IDs for both. Stdout is exactly one little-endian FP32 vector
of 248,320 raw target logits per suffix token. Use only the Python harness
with synthetic fixtures. Do not print or persist binary traces. The
public test executable can compare both modes in one build.
The candidate gets the extra `--tensor-core` argument. The reference
keeps scalar arithmetic. The numerical harness intentionally returns
status 2 if any checked float differs. No model weights are distributed.

~~~sh
scripts/guarded.sh python3 tests/numerical.py --candidate ../candidate/build/sm86/check_teacher
scripts/guarded.sh python3 tests/numerical.py --candidate build/sm86/check_teacher --tensor-core --lengths 8192 --count 256
~~~

The default reference is build/sm86/check_teacher. A single tokenizer creates
matching inputs from src/kernels.cuh and a sequence of documents (PLAN,
SERVING, QENGINE, RELEASE_CHECKS). It rejects lengths beyond the source
instead of repeating the text. The 128-token control and
1,024, 4,096 and 8,192-token cases each score 64 known suffix tokens. Use
--count 512 for the larger suite. The two binaries run sequentially with
drafting disabled. Each step consumes the same ground-truth history even
after a top-choice mismatch. The report includes changed FP32 bit patterns,
top choices and hits, mean negative log likelihood, KL divergence, total
variation and maximum absolute logit difference. Metrics use the entire
vocabulary before filtering. Non-finite, missing or extra data fail the
check. Any bit change returns status 2 after reporting all fixtures.
A failing exact comparison does not by itself establish a task-quality
regression. The harness cannot enable a candidate.

### Separate SGLang reference

The optional comparison uses a saved, independently collected reference.
It never launches, modifies or contacts another service. Keep all fixture
artifacts private. To prepare inputs from the same source revision, run

~~~sh
python3 tests/numerical.py --export-sglang >build/sglang-requests.jsonl
~~~

Each line is a synthetic /generate request with a fresh salt and input
log probabilities. In an independently authorized SGLang window collect
one non-streaming JSON response per line in the same order. Stop that
workload before running the native comparison. Pass --sglang followed by
the response file to tests/numerical.py and use identical lengths, sources
and count. The loader checks row counts, input length, cache misses and
label alignment. It reports SGLang label loss and the number of top choices
that disagree with each native build. Top-one reference rows cannot provide
full-distribution KL or establish numerical equivalence. Keep the fixture
revision, model, precision settings and server version with the result.

## Fixed 384-token workload

~~~sh
scripts/guarded.sh python3 tests/release.py historical --cache-mib 18432 --hot-mib 1024 --warm
~~~

Use this profile only if 18 GiB of host rows plus overhead fit. Each of
two passes warms up with 96 tokens, then measures three 16,384-ID arrays,
eight writing prompts and eight code prompts. The six greedy requests
per category come last.
Each completion forces 384 tokens. The benchmark pools server decode time
for tokens 2–384. Fresh salts prevent KV reuse. The native prefill timer
measures time to first token. The SGLang client used prefill_latency.
This test does not start SGLang or evaluate answer quality.

## Original checkpoint comparison

### Per-layer inference comparison

Build the separate instrumented target. The service binary does not
capture hidden states. Use the same local configuration for all runs.
The checkpoint pair, PyTorch, Transformers and GPU requirements are
the same as for the original checkpoint test below.

~~~sh
cmake --build --preset sm86 --target cordite check_layers -j1
python3 tests/quality.py --layers --prepare-only
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/quality.py --layers
~~~

For a shorter development run, add `--qat-only` to skip the second
Transformers pass. The same-checkpoint comparison still requires the
original configuration and fails on any changed greedy prediction.
Use `--batch-tokens 4096` as a separate control for sensitivity to
reference batch shape. Keep the input fingerprint and batch size with
every result. The standard comparison uses 8,192 padded tokens.

For the checkpoint's full model forward, install Transformers 5.27.1
with Qwen4Moe support in a test environment. Use the original BF16
checkpoint directory for `engrams` and the serving weights for `model`.

~~~sh
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/quality.py --layers --model-forward --batch-tokens 32768
~~~

This mode creates the model from the original local config with
`AutoModelForMultimodalLM`. It runs text-only calls with eager experts
and attention, no past KV and a per-row last-position logits request.
The model constructs the masks, positions and residual streams. Hooks
load and release each layer once per batch and collect the same final
position samples. The embedding lookup reads the requested rows
from the selected shards. Smaller batches reduce peak GPU memory but
repeat the checkpoint reads. Keep the batch cap fixed across comparisons.
This checks model arithmetic independently of any serving API.

Add `--boundary-only` to score the label history by itself, without
padding or unrelated prompts. Use `--wide` separately to test shared
expert dispatch at 1,024 tokens and the fused residual projection at
2,048. That suite adds synthetic notes to a user message and scores
four stages of a client tool call at each width. For each history it
compares a full graph with a one-token teacher-forced tail. Use the
reported fingerprint to match runs of the same suite.

Use `--tails` for 32 distinct histories covering every remainder from
32 to 63 modulo 64. Sixteen short prompts serve as scalar controls.
Sixteen longer prompts include tools and incomplete tool calls after
832 tokens of wide prefill. Check each group's greedy disagreements
and mean total variation separately. No generated call runs.

The default suite includes the fixed 900-token label regression.
To substitute a freshly generated history, run the following commands
separately. Use a new output path for each run. The first command
writes only synthetic token IDs before checking numerical agreement.
It can fail while still producing a usable fixture for the second run.

~~~sh
scripts/guarded.sh python3 tests/release.py tool_numerics --export-boundary build/tool-boundary.json
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/quality.py --layers --boundary build/tool-boundary.json
~~~

The driver compares plain questions, tool prompts, partial function
calls and lengths near graph boundaries. Each case fixes the token IDs
and the number of tokens processed during prefill. Native scalar and
Tensor Core runs teacher-force any remaining tokens. Both paths run in
separate processes with prefix reuse and speculative decoding disabled.
The boundary fixture compares ten prefill splits of a single history.

Transformers groups unique histories into length buckets with at most
8,192 padded tokens per batch. Each layer is loaded once per checkpoint,
run over all buckets, then released. Both references read original BF16
engram rows by default. The QAT run restores packed expert weights to BF16. The
other run uses the original BF16 weights throughout.

The measurements cover the final real input position of each case.
For each of 40 layers the report gives relative L2 error across 8,192
residual values and the number of shared experts out of eight. It also
compares the complete 248,320-token logits, greedy token IDs and total
variation distance. Layer indices start at zero. Repeated split cases
count separately. Each mismatch records the case index, winning IDs,
the gap between those IDs on each path and the first change in expert
selection. A zero gap indicates a tie. The history-weighted mean first
averages distances for identical token histories across splits. The
report also counts histories with at least one changed prediction.
Numerical arrays stay in memory.

The command returns a failure for any greedy mismatch between the
native Tensor Core path and the restored QAT Transformers model.
Bitwise equality of the logits is reported separately. Floating-point
reduction order, expert routing and the output head can affect agreement.
The original BF16 run measures the combined effect of those differences
and checkpoint changes. Test these short dense contexts separately
from long-context sparse attention and vision.

### Identical inputs at layer zero

Use the full-forward Transformers environment above. The device test
reads the first attention rank of the fixed 900-token history. The
Python parent resupplies the reference activation at each boundary.
The CUDA child uses the native projection, normalization, convolution,
delta, injection and routing kernels. Both the scalar delta update and
the fused prefill convolution and delta start with an empty history.
The fused operation receives pre-convolution QKV. The scalar update
receives the reference convolution output. The router receives fresh
reference scores so selection can be checked separately from projection.
The test reports differences and fails on different expert IDs given
identical router scores. A successful run still allows numerical drift.

~~~sh
cmake --build --preset sm86 --target check_device check_layers check_teacher check_choices -j1
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/quality.py --operations
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/quality.py --distribution --prefix 1024 --count 256
~~~

The second command with Python scores 256 consecutive known tokens
from documentation and 256 from code. It compares all 248,320 logits
at each prediction. Each next step consumes the ground-truth token.
The first reference uses original BF16, the second uses restored QAT.
The native path uses Tensor Core prefill with packed QAT. The report
includes KL(reference || candidate) in nats per token, total variation
and perplexity computed by exponentiating the pooled mean negative
log likelihood. These source excerpts change with the working tree.
Keep the token fingerprint with the results.

### Reproducing the extended distribution sample

The [extended distribution protocol](BENCHMARKS.md#extended-distribution-protocol)
specifies the datasets, revisions, metrics and interpretation. Use
the same Qwen tokenizer once for all engines. The following selection
rules specify our sample. Ordering by hash means ascending SHA-256 of
the UTF-8 decimal zero-based index, or the literal BFCL case ID.
Selection does not depend on a model's output.

1. For WikiText-103 use the raw test Parquet file's text column in
   order, including empty rows. For C4 read the first 3,000 English
   validation records from shard 00000 and keep only their text.
   For Python use the following CPython 3.11.9 files under `Lib/`,
   in order, with `.py` appended to each name.

   ~~~text
   ast calendar collections/__init__ csv dataclasses decimal difflib
   fractions functools heapq inspect linecache operator pathlib pprint
   statistics string textwrap types typing
   ~~~

2. Within each of those three domains, join the records or files with
   two newlines. Encode as ordinary text without a chat prompt. Divide
   into successive nonoverlapping 512-token blocks, discarding any final
   partial block. Take the first 80 blocks by hash. Each uses the first
   256 tokens as prefix and the next 256 as labels. Blocks can cross
   document boundaries.
3. Pool the BFCL v4 `simple_python`, `multiple`, `parallel` and
   `parallel_multiple` non-live files from bfcl-eval 2026.3.23. Match
   the possible answers by ID. Use the first question turn with its
   function definitions in source order, wrapped as Chat functions.
   Convert schema types recursively (`dict` and `any` to object, `list`
   and `tuple` to array, `float` to number, `int` to integer, `bool`
   to boolean and `str` to string). Preserve all other fields.
4. Render one representative set of calls in ground-truth order.
   For each argument take the first listed alternative, omitting the
   argument if the list is empty or the first alternative is an empty
   string. Keep argument order via a JSON string. Render with
   `Chat::render` at xhigh using an assistant turn followed by a dummy
   user turn. Stop before the assistant end marker. Put the empty
   reasoning close in the prefix. Score from the first tool-call opener
   through the last call closer. This convention selects one history
   among potentially many valid ones.
5. For GSM8K render the question as the user message and the published
   answer as assistant reasoning with no visible content. Include the
   calculator expressions and final answer in the solution. Score the
   text between the thinking markers, excluding both markers.
6. Traverse each of the two chat datasets by hash. Keep histories of
   at most 2,048 total tokens including the reasoning close, and at most
   256 target tokens. Stop at 20,480 labels per domain, taking just the
   required leading labels of the final history.

Tag tool targets by byte overlap with the rendered function and
parameter names, value text and JSON punctuation. For values that
parse as objects or arrays, count structural braces, brackets, commas,
colons and unescaped string quotes as JSON punctuation. Other argument
text is a value. Assign each token once, resolving overlaps in the order
function name, argument name, value, JSON punctuation, markup. Markup
includes tag syntax and surrounding whitespace. JSON punctuation counts
can be small and are sensitive to token boundaries.

For a prefix of length P and N targets, the Transformers input is
`prefix + targets[:-1]`. Compute outputs for positions P−1 through
P+N−2 inclusive. Use `tests/hf_reference.py:model_forward` with
`teacher_lengths` containing N for each sample and `score_batch`
accepting the original sample index and an N × 248,320 FP32 matrix.
The forward buckets by input length and right-pads. It uses at most 40
histories per batch. Only real positions contribute scores. Set the
original checkpoint as both the weight and engram source for BF16.
For restored QAT, select the packed checkpoint, set `packed=True`
and keep the original engram source.

Build `check_teacher` as above. Under the guard, a parent can invoke
`check_teacher CONFIG --series` with pipes, wait for the ASCII line
`READY`, then send one line of space-separated integers per history.
Send P, N, P prefix IDs and N target IDs. Read exactly N × 248,320
native FP32 scores per request, in row-major order, before sending the
next request. Close stdin and require a successful exit. The test
records the unmodified row, then forces the known token. It checks
every committed ID, disables drafting and rejects prefix hits. This
mode is confined to the test executable.

Use the same prefixes and labels in the other engines. Compare each
matrix with its reference via `tests/numerical.py:compare`. Pool by
number of positions, including when splitting a history across target
groups. Temporary matrices contain information about the input.
Keep them private and discard them after verification.

#### Extended sample verification

The measured input digest was
`3ecf2339f12548eb98ae5400f2027492f288ce7c0f50b186cd6b68a3e5851470`.
Hash the compact JSON array of records with SHA-256. Each record is
`[domain, source_id, prefix_ids, target_ids, target_tags]`. Use Python
`json.dumps(records, separators=(",", ":")).encode()`. The domain order
is `wiki`, `c4`, `python`, `tools`, `gsm8k`. The first three use the
block number as the integer ID and the domain name as the target tag.
Tools use the BFCL string ID and the tags `function`, `argument`,
`value`, `json` or `markup`. GSM8K uses the integer row number and
`solution`. The [aggregate file](3090-nvlink.json) records component
digests, data versions and binary hashes in `extended_fidelity_2026_12_29`.

| Input | Histories | Total prefix tokens | Maximum prefix | Predicted tokens |
|---|---:|---:|---:|---:|
| WikiText | 80 | 20,480 | 256 | 20,480 |
| C4 | 80 | 20,480 | 256 | 20,480 |
| Python | 80 | 20,480 | 256 | 20,480 |
| BFCL calls | 217 | 81,415 | 937 | 20,480 |
| GSM8K | 178 | 14,534 | 148 | 20,480 |

The reference runs used a 24,576-token padded batch limit with
Transformers 5.27.1 eager attention and experts. We resumed the BF16
pass at a batch boundary after 293 histories. Each reference trace
occupied 50,855,936,000 bytes before checksum files. We verified that
all low 16 bits of each FP32 reference value were zero before storing
the high words, checked every history by SHA-256 and reconstructed the
exact values before comparison. Candidate scores stayed FP32.

Use the [pinned external engine revisions](BENCHMARKS.md#configurations-and-controls).
Both vocabularies matched the original tokenizer strings in ID order.
Both external drivers used 2,048-token contexts and no cross-history
reuse. llama.cpp cleared state per history and returned the last
`llama_get_logits_ith` row after the prefix and after each known input.
Strata used one `STRATA_FOLLOW` line per history with comma-separated
target IDs. Send one `GEN` request per prefix with the target length
and `logprobs=0`. Copy the entire verifier row at `print_lp_line`
before conversion. Verify every returned target ID and the number of
rows. Strata's own forced-token hit counts agreed on all 635 histories.
The external token drivers and temporary raw matrices are outside
the source archive.

An independent compiled scorer normalized each row with max-subtracted
exponentials and double-precision reductions. For every history and
pair, compare the first, middle and last positions against the NumPy
implementation, checking mean KL, TV and both losses with relative
tolerance 1e-10 and absolute tolerance 1e-11. Require exact hit and
argmax disagreement counts. Verify that all candidates give identical
reference losses and hit indicators at every position. Reconcile the
weighted totals across domains and tool tags. For the sensitivity
analysis, use NumPy `default_rng(1229)` with paired draws in domain
order, 10,000 replicates and within-domain token-weighted losses.

### Host RAM and engram speed

Use the [extended distribution sample](#reproducing-the-extended-distribution-sample)
to prepare the first 72 selected 512-token blocks in each of WikiText,
C4 and Python. Only these three domains are needed. Save a JSON list
of `[domain, index, first_256_ids, last_256_ids, []]` rows in the
selection order. Use domain keys `wiki`, `c4` and `python`.

[tests/ram_speed.py](../tests/ram_speed.py) takes three groups of 24
blocks per domain and concatenates their IDs. Decode each group with
the native CLI, replace incomplete UTF-8 sequences, append the same
summary instruction, then send it as one user turn. Chat wrapping and
retokenization change the final token count. Run the nine requests in
group order, rotating WikiText, C4 and Python. Repeat in the same order
on the same warm worker. Then run three passes over the 15
`context_cases` inventory prompts. Every request uses xhigh, seed 42,
a 192-token cap, default sampling and an empty prefix cache salt.
No tool executes and the output contains only counters and digests.

For the [RAM comparison](BENCHMARKS.md#host-ram-and-engram-speed), use
the same release binary and the [FP8 execution switches](DEPLOYMENT.md#measured-fp8-profile).
For the partial-cache BF16 trials set `engram_compress = false`
explicitly. Use the combined checkpoint, `engram_format = "bf16"`, no
`engrams` key, `hot_mib = 0` and `pool_only = false`. Use loopback,
no built-in search and no other clients. Keep eight slots, full context,
vision, MTP and `--warm`. Set the following cgroup v2 limits before
loading each model. The hard limit covers the benchmark process tree,
including the server, HTTP driver, kernel charges and file pages.

| Run order | Row budget in MiB | memory.high | memory.max | memory.swap.max |
|---|---:|---:|---:|---:|
| BF16, 16 GiB scenario | 10,752 | 12 GiB | 13 GiB | 0 |
| FP8, 32 GiB | 27,136 | 28 GiB | 29 GiB | 0 |
| BF16, 32 GiB | 27,136 | 28 GiB | 29 GiB | 0 |

A smaller cache alone cannot reproduce the smaller memory budget.
The 16 GiB scenario preserves the 3 GiB allowance outside the workload
and the 1 GiB gap between reclaim and the hard limit. We left the
container at 32 GiB. Other processes and the OS outside the workload
could still use more memory than in a resized container.

Use a guarded, isolated run for each row. Check that the actual cgroup
reports the requested limits and that no other GPU worker is active.
Before loading each offline checkpoint we requested eviction of its
indexed shards with per-file `POSIX_FADV_DONTNEED`. For the combined
checkpoint we also checked residency with `mincore`. Both BF16 starts
reported zero resident bytes. There was no system-wide eviction.
After the FP8 server stopped we released its file pages before
allocating the next BF16 cache. No pages were explicitly evicted
between requests.

The driver uses `tests/release.py:Trial` for the loopback HTTP client.
Call `ram_speed.run(trial, cases_path)` with the ready server process
at `trial.process_path` (its Linux procfs directory) and the binary and
config in `trial.args`. Poll memory every half second through shutdown,
record the change in `memory.events` and reject hard-limit or OOM events.
Capture each response's reported rates and time to first token and the
change in the server's `/proc/PID/io` read_bytes. Rates exclude startup.
Require zero cached prompt tokens and zero errors and check every
synthetic client call. Retain all 63 samples per profile, including
first passes. Compare paired digests and MTP counters across both BF16
runs before attributing time differences to memory pressure.

To replay the 32 GiB BF16 workload with the standard test guard, use
a local benchmark config and the JSON input described above. The
following example assumes the repository root and an idle GPU pair.

~~~sh
PYTHONPATH=tests scripts/guarded.sh python3 - <<'PY'
from types import SimpleNamespace
from release import Monitor, Trial
from ram_speed import run

args = SimpleNamespace(binary="build/sm86/cordite", config="combined.toml",
                       cache_mib=27136, hot_mib=0, warm=True, shard_hot=False)
trial = Trial(args)
with Monitor(), trial.running():
    run(trial, "blocks.json")
PY
~~~

For the 32 GiB FP8 profile, switch to its config and use
`hot_mib="device"`. The standard trial also runs a GPU lookup
self-check before timing requests in that mode. Our measured
processes used normal warm startup without the extra self-check.
The supplied guard is specific to the 28/29 GiB limits. To reproduce
the tighter run, provision the smaller cgroup and verify its 12/13 GiB
limits before running the same workload on an isolated worker.

### BF16 prefill read experiments

For the [shorter loader trials](BENCHMARKS.md#bf16-prefill-read-experiments),
use the BF16 settings, two memory budgets, cold file checks and driver
above. Use the original combined checkpoint for all trials. Record file
alignment when comparing exports. Build with liburing available and
check that the I/O counters increase together during wide prefill.
Compare each option with the standard loader from the same build.

In the example above replace `run` with `prefill_reads` in the import
and function call. This runs both nine-document passes, then just one
pass over the writing, code and tool fixtures at 1,024, 8,192 and 16,384
tokens. The last three requests use a shared fresh salt with the 8,192
writing fixture twice and the 16,384 writing fixture once. Compare
their digests with the uncached writing fixtures from the same process.
The two different lengths have a shared beginning. Their complete
prompts differ.

Use the [top-level loader options](SERVING.md#bf16-prefill-io) below.
Each trial starts a new worker. Omit all unlisted options.

| Label | Configuration |
|---|---|
| Standard | `engram_io = "legacy"` |
| Buffered batch | `engram_io = "batch"` |
| Direct batch | `engram_io = "direct"` |
| Direct + smaller graphs | Direct batch with `engram_first_rows = 1024` |
| Direct + protection + hints | Direct batch with `engram_protect = true` and `engram_profile = "public.ids"` |
| Standard + GPU rows | Standard with trial arguments `hot_mib=186, shard_hot=True` |

To regenerate the 17,434 hints, take the next eight 512-token blocks
in each of the three domains, indices 72 through 79 starting at zero.
Write one space-separated sequence per line, then run the following
on the same checkpoint. None of these blocks enter the timed documents.

~~~sh
python3 scripts/engram_profile.py --model data/combined --output public.ids < public-blocks.txt
~~~

The aggregate key `bf16_prefill_reads_2026_12_30` includes trial order,
memory and read counters, each timing sample and salted check.
`python3 scripts/benchmark_summary.py --check` recomputes the table,
including response and MTP comparisons.

### BF16 table on a second drive

For the [second-drive comparison](BENCHMARKS.md#bf16-table-on-a-second-drive),
start with the original combined export used for the loader trials.
Keep the full model on the first NVMe. Use `--engrams-only` as described
in the [export instructions](../README.md#copy-the-bf16-table-to-a-second-drive)
on a separate NVMe. Verify the combined and split configurations with
the [CPU checks](#checking-the-engram-source). Record both drive types,
filesystem block sizes and direct I/O alignment. The measured combined
export has unaligned payloads. The separate copy uses aligned payloads.

Repeat the 30-request `prefill_reads` trial above in the following order.
Keep all other settings fixed, including `hot_mib = 0`, standard graph
widths, original sampling and a fresh warm startup per profile.

| Budget | Reader | Source |
|---|---|---|
| 16 GiB scenario | Direct | Combined |
| 16 GiB scenario | Direct | Second drive |
| 32 GiB | Direct | Second drive |
| 32 GiB | Direct | Combined |
| 32 GiB | Standard | Combined |

For the second drive only, set the top-level `engrams` path. When
no server is running, check cold residency for the indexed files in
both directories before each trial. Verify the worker opened the
expected directories and a direct file descriptor for the second
drive after prefill. Compare each run with its same-budget combined
direct control. Check the response digests, lengths, MTP counters,
host hit and miss counts and all three salted prefix probes. See
`bf16_second_drive_2026_12_30` in the [aggregate data](3090-nvlink.json).

### Rolling prompt staging

Use the [second drive setup](#bf16-table-on-a-second-drive) and
`prefill_reads` with the same direct BF16 reader for every trial. Set
`engram_first_rows = 0`, `hot_mib = 0` and enable Tensor Core prefill
on peer GPUs. In separate guarded workers test both values of
`engram_stage` at `engram_read_depth = 256` and `1024` under both
memory budgets. Read depth is a ceiling on submitted block reads.
The loader waits for each batch to finish before reusing its scratch.
Keep the original graph widths, including the 8,192-token first graph
on these 12K documents.

Run `check_cache` on the two input directories first. It checks the
published rows against a reference reader, forces evictions, changes
the predecessor history and probes both ends of a maximum-length CPU
plan. For a fallback test, configure a separate CPU build with
`-DCORDITE_URING=OFF` and repeat. The fallback should report zero
asynchronous reads. For timing, require all planned reads to use the
ring. Confirm that staging and reuse counters increase on staged runs
only. Verify response, cache and MTP counters against the 256-depth
control within each memory budget.

### Continuous reads and early prefetch

Use one BF16 source throughout. Hold `engram_stage = true` and
`engram_read_depth = 1024` fixed. Run the same guarded
[`prefill_reads` trials](#rolling-prompt-staging) with `direct`, then
`stream`, then `stream` with `engram_prefetch = true`. Only the last
configuration should supply early rows. Compare both fresh and repeat
results, host hits and misses, generated lengths, digests, MTP counters
and salted prefix reuse at both memory budgets. Keep the graph widths
fixed. Report time to first token as well as prefill throughput so that
request preparation is included.

The CPU unit test exercises partial final groups, repeated slot reuse,
short reads and prefix-aware scheduling. Run `check_cache` with and
without liburing to verify the row bytes, eviction order, changed
predecessors and shutdown with an unused prefetch.

### Lossless BF16 cache

Build the CPU target `check_compression`. Running it without arguments
checks synthetic inputs. Supply the directory containing the original
BF16 table to time the shuffled row sample. Use `--scan` for a complete
read-only verification with bounded working memory.

~~~sh
cmake --build "$build" --target check_compression -j1
"$build/check_compression"
"$build/check_compression" "$bf16"
"$build/check_compression" --scan "$bf16"
~~~

Run the 32 GiB [continuous reader trial](#continuous-reads-and-early-prefetch)
with early prefetch enabled and `engram_compress = false` as the control.
Repeat with that key omitted. Both must start with `--warm`.
Compare readiness, host memory, fresh and warm timings, digests,
output lengths, MTP counters and the three salted prefix checks.
For the original table require 28,215,158,784 compressed bytes, a
capacity of 160,003,584 rows, zero host misses and zero planned disk
reads after warmup. Host hit counts will differ across modes.

#### CPU compression inference parity

Use a CUDA build and exclusive access to the two GPUs. Use the
[public text blocks](#host-ram-and-engram-speed) as `$cases`, install
Pillow for the two generated images and point `$config` at the warm
BF16 [deployment profile](DEPLOYMENT.md#warm-bf16-profile).
Omit `engram_compress`, set `cache_mib = 27136`
and use `hot_mib = 0` with no row profile or protection. Use the server
name `qwen4-35b-a3b`, peer access, eight slots, both context tiers,
vision, MTP and 8,192-row prefill. Disable built-in search. Use a
private directory on disk with at least 600 MiB free. The reference
contains raw scores and generated messages. Keep it out of releases.

~~~sh
set -eu
cmake --build "$build" --target cordite check_compression_parity -j1
tmp=$(mktemp -d "${TMPDIR:-/tmp}/parity.XXXXXXXX")
python3 tests/pack_cases.py --parity --binary "$build/cordite" \
  --config "$config" --dataset "$cases" --trace "$tmp/trace" \
  --output "$tmp/cases.json"
for mode in record compare; do
  scripts/guarded.sh "$build/check_compression_parity" "$config" \
    "$tmp/trace" "$tmp/cases.json" "--$mode" "$tmp/scores.bin"
done
~~~

Each run warms a separate process. Recording forces compression off
and refuses to overwrite a reference. Comparison uses the implicit
default. Keep both processes on the same build, hardware and fixtures.
Require both to exit successfully with `concurrent 8`, `million 8 vectors
559`, `requests 31 tools 3 images 2 prefix_hits 1` and a final `complete`
line. Its last field counts host misses and must fall to zero.

The [test](../tests/compression_parity.cpp) checks finite full-vocabulary
scores byte for byte before forcing any continuation token. It also
compares prefill, draft and verification scores directly. The short
perplexity sample covers the last 32 tokens of each of nine 12,288-token
histories. The eight simultaneous decodes and the synthetic million-token
prompt test execution paths separately. The final chat requests go through
the in-process API with ordinary sampling. Compare messages after removing
generated tool call IDs, finish reasons, token usage and MTP counters.
Check the two image answers and the three tool calls independently.

#### Automatic launch check

With both devices idle, use the same CUDA build for the following
commands. The first two preview the automatic and overridden choices.
Use an existing no-swap scope or the automatic user scope for serving.

~~~sh
"$build/cordite" serve --model "$combined" --plan
"$build/cordite" serve --model "$combined" --plan --slots 2 --host \
  --cache-mib 512 --port 18001 --effort off
"$build/cordite" serve --model "$combined"
~~~

On the idle 32 GiB NVLink reference setup expect eight slots, a
27,136 MiB cache, BF16 compression, vision, long KV and prepared
prefill. The forced host preview should disable peer-dependent
optimizations. After readiness check `/server_info` for the full table,
8,192-row prefill and 1,048,576 context. Replay the last tool case,
both images and the salted pair from the parity fixtures through
Chat Completions. Omit `reasoning_effort` to exercise the xhigh default.
Compare normalized messages, finish reasons, usage and MTP rounds
against the uncompressed run. Require zero host misses and prefill
reads. Run the HTTP checks without other clients, with search disabled
and no tool execution.

### GPU lookup of lossless rows

Use a CUDA build, the compressed 32 GiB profile above with staging,
and the same [public text blocks](#host-ram-and-engram-speed). The
fixture generator expects the server name `qwen4-35b-a3b` and creates
a new file. The offline executable needs exclusive use of both GPUs,
peer access, and permission to pin the entire 26.23 GiB slot array.
Keep the same whole-process memory limits in force. Run only after
the CPU round-trip tests pass.

~~~sh
cmake --build "$build" --target cordite check_pack_gpu -j1
python3 tests/pack_cases.py --binary "$build/cordite" --config "$config" \
  --dataset "$cases" --output "$fixture"
"$build/check_pack_gpu" "$config" "$fixture"
~~~

The test loads one table, validates each implementation, then times
blocks in order 0, 1, 2, 3, 3, 2, 1, 0. These are CPU unpack, CPU
gather with GPU unpack, GPU reads from mapped host memory, and the
same mapped reads with expanded rows cached on device. Each block
starts a new scheduler and resets the GPU row cache. The host mapping
stays registered throughout timing. The test uses the in-process chat
handler, bypasses prefix reuse and refuses built-in search.

Require a successful exit and `Complete`. Check four `rows` records
with 32,768 rows per GPU and positive overflow coverage, eight
`logits` records with 46 vectors of 248,320 floats each, and eight
blocks of 27 JSON records. The first four `cache` lines describe
validation. The next eight cover timed blocks. Compare only paired
requests with identical messages, finish reasons, token counts and
MTP counters. The executable strips generated tool IDs before comparison
and emits timing and counters without response text.

#### Full-table parallel lookup

Use the same executable, config and public fixture as above. Run on
both GPUs with no other clients. This path needs another 160,003,584
bytes of pinned host memory for the side array. Conversion overwrites
the private in-memory copy. The source checkpoint remains read-only.

~~~sh
"$build/check_pack_gpu" "$config" "$fixture" --parallel
~~~

For a separate HTTP reference, run the 27 fixture bodies once in
order on an isolated warm server with the same model and settings,
compression off, staging and early prefetch on. Record usage, MTP
counter deltas and the first choice's message. Remove the generated
`id` from each tool call. Store that message under `reference` beside
the corresponding fixture's `body`. Use only public fixtures. Stop
the reference server before starting the comparison. Require
`reference_match` on every result when supplying those references.

The timed blocks run in order 0, 2, 2, 0, 4, 5, 6, 6, 5, 4. Modes
0 and 2 use the original CPU and mapped GPU decoders. Mode 4 uses
parallel mapped decoding and reciprocal hashing. Mode 5 adds a
32-way cache of packed rows for batches of at least 32 tokens. Mode
6 also groups matching histories within each such batch. The two
cache modes reserve the same amount of scratch space. Smaller batches
and individual tokens use a separate block per row without caching.

Require five `rows` checks, ten `logits` checks, a single `converted`
record for the complete table, 270 request records and `Complete`.
Conversion checks every reconstructed BF16 word against the serial
GPU decoder in tiles of up to 65,536 rows. It preserves the CPU raw
indices. The CPU row samples, logits and complete responses are saved
before conversion. Each timed block ends with a `cache` line. For
parallel modes the preceding `reused` line counts duplicate head rows
served by copying a representative's result. Exclude validation counters
from timing analysis. Compare fresh and repeated requests separately.

### Parallel CUDA row test

Build the standalone SM86 target for a single GPU. Allow GPU headroom
for a CUDA context and temporary buffers, plus host RAM for the row
sample and pinned allocations. The executable does not start a model
server. Supply the original BF16 table and the [public blocks](#host-ram-and-engram-speed).
The optional `--gate` argument prints `ready` and waits for a line
containing `go` before each batch when an external controller is used.

~~~sh
cmake --build "$build" --target check_warp_unpack -j1
python3 tests/pack_cases.py --dataset "$cases" --trace "$trace"
test_bin="$build/check_warp_unpack"
"$test_bin" --stress device > "$prefix-stress.log"
"$test_bin" "$bf16" device > "$prefix-device.log"
"$test_bin" "$bf16" mapped > "$prefix-mapped.log"
"$test_bin" --trace "$bf16" "$trace" > "$prefix-cache.log"
python3 tests/warp_results.py "$prefix" > "$prefix.json"
~~~

The synthetic pass moves all 65,536 BF16 words through different
positions, then stresses neighboring literals, suffix spill and raw
fallback. The checkpoint pass takes four blocks of 256 rows per shard.
Both cover 131,072 rows. Require exact BF16 output in each mode before
timing. The checkpoint sample should contain 182 raw rows, 7,592
literal exponents and ten spills.

For the additional boundary test, pass `--limits=SEED` in place of
`--stress`. We used 72 seeds starting at 1,229 with a stride of
65,537, alternating device and mapped sources. Each pass checks
131,072 rows with zero to seven adjacent literal exponents. Their
positions rotate through the row. The inputs target suffix lengths
between 112 and 143 bits before adding delimiters. Cases over 128
bits must preserve the value through the raw fallback.

~~~sh
for i in $(seq 0 71); do
  source_kind=device
  if [ $((i % 2)) -eq 1 ]; then source_kind=mapped; fi
  "$test_bin" "--limits=$((1229 + i * 65537))" "$source_kind" || exit 1
done
~~~

The 256-seed sweep alternates GPU encoding checks with mapped and
device decoding. This is a correctness test. Do not use synthetic
boundary inputs to estimate typical compression ratios or latency.

~~~sh
for i in $(seq 0 255); do
  case $((i % 4)) in
    0|2) source_kind=encode ;;
    1) source_kind=mapped ;;
    3) source_kind=device ;;
  esac
  "$test_bin" "--limits=$((3108877 + i * 73819))" "$source_kind" || exit 1
done
~~~

Each graph run checks one of four token counts. Time 24 identical
launches per graph for one and five tokens, one launch otherwise.
Divide by launches. Warm each graph, rotate order and exclude timing
round zero. Each reported number is the median of three runs, each
of which reports the median of twelve CUDA event measurements.
The mode order is recorded in `warp_unpack_2026_12_30.order`.
The last three modes are specific to pinned host memory.

The trace uses nine histories of 12,288 token IDs each. It concatenates
the same blocks as the RAM trial before text decoding and chat wrapping.
The first 12,096 positions run in one lookup. A graph replays 192
individual lookups with changing tokens. Compare each output against
the row selected by the CPU hash, outside the timed interval. Reset
the GPU row cache between policies, ranks and trials. Within each trial
run the nine histories in order and repeat immediately. Each invocation
runs three trials with rotating policy order. Per rank, policy and pass,
pool hit rates across all 81 histories from the three invocations and
take the median of the three per-invocation medians for timing.

For the [grouping comparison](RESEARCH.md#grouping-duplicate-histories-before-host-reads),
use the same input trace. Each launch needs room for a 160 MiB cache
plus temporary buffers and the CUDA context. The six modes in order
are 102 MiB, grouped 102 MiB, grouped without a cache, grouped 64 MiB,
160 MiB and grouped 160 MiB. All bypass the cache on individual steps.

~~~sh
for i in 1 2 3; do
  log="$prefix-grouped-$i.log"
  "$test_bin" --trace-grouped "$bf16" "$trace" > "$log" || exit 1
  python3 tests/warp_results.py --grouped "$log" > "$prefix-grouped-$i.json" || exit 1
done
~~~

Check that each representative maps to the same eight full row IDs
as the token using its results. The last log column counts rows copied
from representatives. Add these to cache hits to compute avoided
primary row loads. In mode 2, cache hits must be zero. Reject a launch
if a serving request overlaps it and repeat the entire launch.

The [published results](RESEARCH.md#parallel-lossless-cuda-decoding)
used one GPU during quiet intervals with a server resident. The controller
checked for waiting or active requests before each batch. No new
requests arrived during those runs. The test excludes HTTP, model
layers, prefix lookups, tokenization, NVLink and full-table allocation.

To run the separate GPU encoder check, replace the source mode with
`encode`. It checks direct writes into mapped RAM, staged transfers of
the entire batch and overlapping transfers with two different tile
sizes. Input and compressed output are in host RAM in each case.
The timing field is microseconds for the entire batch. As in the
decoder measurements, discard round zero, take medians within runs
and then across three launches.

~~~sh
"$test_bin" --stress encode
"$test_bin" --limits=1229 encode
for i in 1 2 3; do
  "$test_bin" "$bf16" encode > "$prefix-encode-$i.log" || exit 1
done
~~~

### Paired engram checks

To isolate engram precision, create two configs pointing to the
same QAT and original BF16 directories. Change only `engram_format`.
Use the same binaries for each pair. Keep the source directories
available to run the original full Transformers reference.

- **Choices** — Reuse the [complete tasks](#complete-choice-tasks).
  Freeze the token IDs from `complete_items` in `tests/hard.py` once.
  Run `suite_scores(args, ids, prompts, None)` with `check_choices`
  for each config. Compute `choice_metrics` and pass the ranked
  predictions to `paired_result` with BF16 engrams first. Confirm the
  token hashes in `engram_quality_2026_12_30.choices` before comparing.
- **Distributions** — Reuse the [extended sample](#reproducing-the-extended-distribution-sample).
  Run the original Transformers 5.27.1 BF16 model once with eager
  attention and experts and a 24,576-token batch limit. Store the
  full BF16 logits for the 102,400 target positions. Stream both
  configs through `check_teacher --series` on the same histories.
  We checked the first, middle and last prediction of each history
  against `tests/numerical.py` in NumPy. Bootstrap whole histories
  within each domain, pooling token losses and KL in each draw.
  Weight the five domains equally and exponentiate pooled loss for
  PPL. Use 10,000 paired draws with seed 1229.
- **Scorer settings** — The native scorers use eight lanes, Tensor
  Core prefill, 512 MiB of host row cache and a request for 1,024 MiB
  of mirrored GPU caching subject to the prefill memory limit.
  Disable speculation and prefix reuse. These are accuracy runs.
- **Agent** — Start with the [measured FP8 settings](DEPLOYMENT.md#measured-fp8-profile),
  keep the benchmark server on loopback and disable built-in search.
  Use the [BFCL protocol](#berkeley-multi-turn-tool-use) and leave the
  sampling seed unset. Check the complete category ID sets and use
  the first 50 IDs per category sorted by SHA-256 of the full case
  name for the matched subset. Pair with the BF16 results by ID.
  Resample episodes within category with seed 1230, 10,000 draws.
  All reported intervals use the 2.5th and 97.5th percentiles.

~~~sh
scripts/guarded.sh python3 tests/release.py bfcl --config fp8.toml --cache-mib 27136 --warm --hot-mib device --bfcl-effort xhigh --bfcl-max-tokens 8192
~~~

### Complete choice tasks

Use the two published data files linked under
[paired subsets](#paired-difficult-question-subsets). The full runs use
Transformers 5.27.1, the two demonstrations in `tests/hard.py`, original
source order, thinking off and one scored answer position. Each file
is pinned by checksum. Reject missing or oversized items. Rank only
the available letters and separately report the unrestricted winner.
The result is a custom direct-choice protocol on a complete split.

~~~sh
python3 tests/hard.py prepare --suite mmlu
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/hard.py paired --suite logic --binary build/sm86/check_choices --vocab-scratch build
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/hard.py paired --suite mmlu --binary build/sm86/check_choices --vocab-scratch build --bf16-only
~~~

The logic task contains all 250 seven-object problems. MMLU-Pro has
12,032 items with 3 to 10 choices. The reference forward caps each
right-padded batch at 32,768 tokens. The optional `--bf16-only` skips
the second reference. Compare whole questions in 10,000 paired bootstrap
resamples with seed 4021. The interval reports the 2.5th and 97.5th
percentiles of native minus reference accuracy in percentage points.
A confidence interval spanning zero does not establish equivalence.

With `--vocab-scratch`, allow 11.2 GiB of temporary disk space plus
2 GiB headroom for MMLU-Pro. Full answer-position logits go to an
anonymous temporary file. The reference compares every row once, in
its own batch order. Answer-token perplexity scores the correct
letter against the whole vocabulary. Choice NLL conditions on the
valid letters alone. Report continuation perplexity separately.

To score additional engines in the same reference pass, use
`--external-logits NAME FILE` once per engine alongside `--vocab-scratch`.
Feed each engine the exact token IDs returned by `complete_items` in
`tests/hard.py`, with no extra BOS, template, padding or truncation.
For each prompt write the final input position's full pre-sampling
logits in vocabulary order, 248,320 little-endian FP32 values, with no
header. Concatenate the rows in dataset order. Write the SHA-256 of
`json.dumps([ids.tolist(), prompts]).encode()` to `FILE.sha256`, using
the ten answer IDs and prompts that the adapter actually sent. The
runner checks the input fingerprint, file size and finite scores.
Check vocabulary alignment independently. Each external MMLU-Pro
file needs another 11.2 GiB. Keep these files outside the source tree.

### Berkeley multi-turn tool use

Install [bfcl-eval 2026.3.23](https://pypi.org/project/bfcl-eval/2026.3.23/)
in the test environment. No vendor credentials are needed.

~~~sh
scripts/guarded.sh python3 tests/release.py bfcl --cache-mib 512 --hot-mib 0
~~~

This runs all four BFCL v4 Multi-Turn categories, 200 episodes each.
The [Berkeley protocol](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html)
checks the resulting simulator state and execution responses. The
package handles tool declarations, dialogue, step limits and grading.
The adapter uses a loopback Chat Completions client with four workers
and [Qwen4 sampling presets](https://huggingface.co/Qwen/Qwen4-35B-A3B#api-usage).
The BFCL runner defaults to `xhigh`. Qwen documents `high` as its
model default. Use `--bfcl-effort` to select the comparison mode.

| Effort | Temperature | Top-p | Presence penalty | Default tokens per reply |
|---|---:|---:|---:|---:|
| xhigh, high, low | 1.0 | 0.95 | 0 | 8,192 |
| off | 0.7 | 0.8 | 1.5 | 768 |

Both presets use top-k 20, min-p 0, frequency penalty 0 and repetition
penalty 1. The runner leaves the sampling seed unset. The budget
includes reasoning. Use `--bfcl-max-tokens` to set a common limit
when comparing modes. The summary reports requests, token counts,
length stops, replies containing reasoning and elapsed time.
The full run emits a `bfcl_case` row per public case ID with its
outcome and usage counts. Verify that each of the four groups contains
each ID from 0 to 199 once. The length counter counts Chat replies
whose finish reason was `length`. Compare with the scheduler's
`length_limited` count to include capped responses that also emitted
completed calls and therefore finished with `tool_calls` in Chat.
The guided 307/800 run used temperature zero. Changing both generation
policy and build prevents attributing a score difference to either alone.
The adapter restricts dispatch to public methods of the episode's in-memory simulators with
literal arguments. It never runs generated Python or live tools.
All episodes count, including request errors and forced termination.
Report this as a local Multi-Turn result only. BFCL's separate web
search and memory categories and its overall score are outside this run.

For a timing pilot, append `--bfcl-pilot`. This first checks the
complete case IDs, then selects the ten smallest SHA-256 digests of
the UTF-8 case IDs in each category. Only case selection is fixed.
The 40-episode result is labeled `bfcl_pilot`. Report the pilot
separately from a full-split score. To measure the effect of a code
change, run both binaries with the same harness, cases and sampling
settings and repeat the comparison to estimate run-to-run variation.

For a diagnostic rerun, append `--bfcl-category long_context` to the
command above. Other choices are `base`, `miss_func` and `miss_param`.
The runner labels the result `bfcl_diagnostic` and keeps all 200 cases
in the denominator unless a single case is requested. For example,
`--bfcl-category long_context --bfcl-case 196` starts the five-turn
episode from the beginning. The model generates its own history, so
later requests can differ from earlier runs.
Each `bfcl_error` records the public case ID, the
number of model requests made in the episode, HTTP status if available
and a known tool error code or exception class. It omits exception text
and request and response bodies. Request errors still fail the check
after the summary is printed.

### ARC and continuation comparison

The optional quality test requires both checkpoints, a CUDA build of
PyTorch, safetensors and Transformers with Qwen4Exp support. The test
uses installed Transformers decoder layers without executing code from
the checkpoints. For the [ARC-Challenge test split](https://huggingface.co/datasets/allenai/ai2_arc)
use the [first 100 rows in JSON](https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-Challenge&split=test&offset=0&length=100).
Save this file locally under build. It is excluded from the archive.

~~~sh
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/quality.py --arc build/arc100.json
~~~

The benchmark uses the native scheduler through check_choices, with
512 MiB of host rows, full logits and no drafting. It releases the GPUs
before the native teacher and Transformers runs. Optionally supply
--candidate with a second check_teacher binary to compare its logits
on the two continuation tests. For ARC, both frameworks receive identical
IDs using non-thinking chat, zero examples, the question and four lettered
choices in source order. The score ranks the logits of A through D at
the first output position. A separate diagnostic counts how often the
unrestricted winner is correct or starts with something other than a
bare letter. This is a small subset and uses a custom protocol.

The second test scores 128 known tokens after a 1,024-token prefix
from each source in the numerical test. The native binaries score
successive tokens with the correct history. Transformers uses causal
full-sequence evaluation and reads the same positions. The run compares
original BF16, QAT with restored expert weights in Transformers, and
native packed QAT. All use the same original BF16 n-gram rows. For the
Transformers comparison only, the lookup reads the requested BF16 rows
from shards and each layer is released before loading the next one.
The reference uses BF16 projection outputs including the vocabulary
head. The native head returns FP32. Differences include rounding,
routing, attention and recurrence implementations. Do not extrapolate
these short contexts to sparse attention or long-context KV.

For a second pair of non-overlapping continuations, add
`--prefix 1536 --count 256`. Use the same source tree for both runs.
The native API reports the request's actual KV storage as
meta_info.kv_storage on the final /generate response. The release harness
checks this field before accepting the historical and retrieval results.

### Paired difficult question subsets

[tests/hard.py](../tests/hard.py) uses two fixed hand-written demonstrations
and direct answer-letter ranking with thinking off. This is a paired
regression test, not an official leaderboard submission. It compares the
same inputs under four conditions.

- Original BF16 weights via Transformers eager attention and experts.
  Load one complete layer at a time and gather exact BF16 embedding rows.
- SGLang with the local QAT checkpoint and original BF16 engrams.
- Native scalar execution with the same QAT weights and engrams.
- Native Tensor Core execution with the same QAT weights and engrams.

Obtain the public
[MMLU-Pro test split](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/main/data)
and [BIG-Bench Hard seven-object deduction](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/main/bbh/logical_deduction_seven_objects.json).
Save the test parquet and logic JSON as `build/tcserve/test.parquet`
and `build/tcserve/logic.json`. Use a new private directory per run if
you change the inputs. The preparer needs PyArrow. Use the local
Transformers implementation of Qwen4-Exp for the reference. Allow
time to read the original checkpoint, which exceeds device memory.
No dataset, checkpoint, score array or question is distributed here.

~~~sh
python3 tests/hard.py prepare
HF_HUB_OFFLINE=1 scripts/guarded.sh python3 tests/hard.py bf16
scripts/guarded.sh python3 tests/hard.py scalar --binary build/sm86/check_choices
scripts/guarded.sh python3 tests/hard.py tensor --binary build/sm86/check_choices
~~~

In a separate idle window with only the trusted loopback SGLang
reference running, use the following commands. The client uses one
direct `/generate` call per question with fresh cache salts and requests
the scores of the ten possible letters. It does not start or stop a
service. Keep prompt logging disabled.

~~~sh
python3 tests/hard.py sglang --port 15001
python3 tests/hard.py report
~~~

The procedure selects 40 ten-option questions each from physics,
history, economics, psychology and business, followed by 100 seven-option
logic problems. Sampling uses Python seed 4811 in that order. Exact file
SHA-256 values for the measured run are
`0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`
and `2896c7e3482eea318dd37bcc370d24ec3cc91e8374c1784287b5dbd38a529e33`.
The native tokenizer renders the prompt once. All engines see the same
IDs. The logic scores exclude H through J. The report gives accuracy,
mean negative log probability of the label conditional on the valid
choices, winner flips and a paired 95% bootstrap interval for the
accuracy difference using 10,000 resamples. The aggregate weights each
question equally. A correct-to-wrong flip and a wrong-to-correct flip
cancel in net accuracy. An equal score can hide many different answers.

Exact top-score ties go to the earliest valid letter. There were two
ties each for the BF16 and SGLang references, and none in either native
run. For the independent speed measurement, see the
[Tensor Core HTTP test](#tensor-core-http-prefill).

## Service startup check

Run in the same idle window with a systemd user manager. These commands
start temporary, uniquely named user units on random loopback ports.
They use the same memory controls, idle guard and Type=notify protocol
as the deployment unit. The test provides a temporary inbound key,
removes the search provider variables, and stops only its own unit.
The unit has a five-minute runtime limit after startup.

~~~sh
python3 tests/service.py --config local.toml --warm
python3 tests/service.py --config local.toml --cache-mib 128 --slots 2
~~~

The probe checks health immediately after the ready notification,
model discovery, slots, context, vision, two simple generations and
the error counter. If arbitrary names are enabled, it uses an unlisted
name. The first request uses default effort and omits the output limit. The
second explicitly asks for a direct answer. The report includes the
Tensor Core row limit. Compare it with the expected transport.
A transient user unit does not test the installed system account,
boot mount ordering, the firewall, external clients or live search.
