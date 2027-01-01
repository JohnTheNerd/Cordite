# Command line and diagnostics

For a first launch, follow the [single-file quick start](../README.md#quick-start).
The examples below use the source tree. Substitute the path to the
downloaded executable for `build/sm86/cordite` when using the release.
Only automatic serving can download weights. Other commands use local files.

## Choosing a command

| Goal | Command | Requirements |
|---|---|---|
| Preview a Hub download | `serve --hf --plan` | CPU or SM86 build, no network or GPU required |
| Check weight files | `inspect` | CPU or SM86 build and configured checkpoint directories |
| Inspect tokenization | `encode`, `decode` | CPU build and tokenizer |
| Inspect row addresses | `rows` | Configured model metadata |
| Check GPU topology | `hardware` | SM86 build on idle hardware |
| Generate one answer or a sequential batch | `generate` | GPU pair and weights |
| Score or trace a fixed sequence | `score`, `probe` | GPU pair and weights |
| Keep the model loaded for multiple clients | `serve` | [Server configuration](SERVING.md) |

The CPU build also runs on hosts without CUDA. The SM86 build includes
the CPU commands. Configured commands read `local.toml` from the current
directory unless you specify `--config FILE`. Help and hardware discovery need
no model directory. For an existing service, use the [HTTP API](SERVING.md#routes)
instead of starting another process.

## Automatic serving

Running the CUDA executable with no arguments is equivalent to
`serve --hf`. It fetches the [pinned public revision](https://huggingface.co/johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams/tree/bcbf07feb0229dd249da9a62db4a44a0dc90244f)
and passes the snapshot directory to the same automatic launcher as
`serve --model DIR`. No token or Python environment is used. The default
cache is `~/.cache/huggingface/hub`. To use another drive, set
`HF_HUB_CACHE` or `HF_HOME` (Cordite appends `hub` to the latter).

~~~sh
export HF_HUB_CACHE=/data/hf-cache
./cordite-linux-x86_64-sm86 serve --hf --plan
./cordite-linux-x86_64-sm86
~~~

`serve --hf --plan` checks local files and disk space without writing,
downloading or probing GPUs. The check requires the missing bytes plus
1 GiB of headroom on the cache filesystem. A complete snapshot needs
no extra space. Rerun after an interruption to resume Cordite's partial
files. New blobs are checked against the [embedded SHA-256 manifest](../src/hub_manifest.hpp).
Existing cache files are trusted after size and path checks. Use a cache
that only trusted users can write. Set `HF_HUB_OFFLINE=1` to refuse network
downloads. Other Hub clients can reuse the files by requesting the same
revision. Cordite leaves the cache's `main` reference alone.

For a local directory, download the [combined BF16 engram checkpoint](https://huggingface.co/johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams)
to `data/combined` using the [download instructions](../README.md#checkpoints).
On an idle pair of SM86 GPUs, point the CUDA executable at that directory.
The first command previews a plan. The second
starts the API on loopback port 5000.

~~~sh
build/sm86/cordite serve --model data/combined --plan
build/sm86/cordite serve --model data/combined
~~~

`--model` replaces the TOML input entirely, including any authentication
settings in `local.toml`. It only allows loopback. An existing
`CORDITE_API_KEY` is honored. Built-in search, remote image downloads
and automatic sharing of unsalted prompts stay off. Clients can reuse
prefixes with a stable private `cache_salt`. For other interfaces,
shared caches or access policy, use [configured serving](SERVING.md).

- **Weights.** A combined directory uses its embedded BF16 table. A
  QAT directory with a bundled scaled FP8 table uses FP8. Pass
  `--engrams data/bf16` to use a separate original BF16 table instead.
  Memory pressure never changes the chosen precision.
- **Host RAM.** Warmup is automatic. The [memory policy](DEPLOYMENT.md#automatic-memory-sizing)
  includes cache metadata and the existing memory guard. At full budget
  the original BF16 table uses lossless CPU compression. Smaller
  allocations use a disk-backed cache. BF16 enables the streaming reader
  with fallback and uses staging and early prefetch on eligible peer
  configurations. A fully resident compressed table skips miss reads.
- **GPUs.** The first two visible devices must support SM86. Cordite
  checks bidirectional CUDA peer access and the NVLink connection.
  Peers use Tensor Core prefill and prepared matrices. NVLink enables
  sharded MTP embeddings and, for FP8, the device row cache where
  available. Without peer access the engine uses pinned host transfers
  and scalar prefill. The [BF16 profile](DEPLOYMENT.md#warm-bf16-profile)
  keeps GPU row caching off to allow staging and CPU compression.
- **Serving.** Full context, vision, xhigh and MTP are enabled. The
  planner tries eight slots and then two. It checks both placements
  of the vision encoder at each width. It refuses a launch that does
  not fit. The per-request reasoning and sampling controls still apply.

For `serve --model DIR`, override individual choices with `--draft-vocab`, `--slots`, `--cache-mib`, `--hot-mib`,
`--effort` or `--port`. An explicit `--slots` value must be between 1 and 8 and fit as requested.
A nonzero GPU row cache disables automatic compression and staging.
Use `--plan` to write the estimated configuration to stdout without
starting a server, warming rows or allocating model weights on the
GPUs. Diagnostics go to stderr. The preview reads checkpoint metadata
and queries CUDA and NVML. Available memory can change before launch.
To edit the generated settings, save the plan to a new private TOML
file and use `serve --config FILE --warm` under the memory guard.

## Run a private trial

The validation launcher requires cgroup v2, a systemd user manager and
no running SGLang, legacy Qwen4 or Cordite service. It checks both GPUs
for users before starting, serializes trials with a lock and verifies
29 GiB memory.max, 28 GiB memory.high and zero swap. Keep other GPU
jobs stopped during a trial. The launcher never manages the service.
On a separate machine without systemd, run the executable directly
with a small cache after checking the GPUs and available memory.

~~~sh
scripts/guarded.sh build/sm86/cordite hardware
printf 'The capital of France is' |
  scripts/guarded.sh build/sm86/cordite generate --cache-mib 64 --count 16
printf 'Write a short scene in a lighthouse.' |
  scripts/guarded.sh build/sm86/cordite generate --cache-mib 18432 --warm \
    --chat --effort high --staged --rejection --count 256 --seed 42
~~~

The input is raw UTF-8 on stdin. Use --chat for instructions. Raw mode
continues the text and can repeat a request instead of answering it. Newlines are significant. The program
writes just the completion to stdout and metrics to stderr. It does not
save prompts or replies. Keep private text out of command lines and shell
history. By default each generation loads the model, processes one prompt and exits.

| Option | Behavior |
|---|---|
| --config FILE | Read the indicated TOML file in place of local.toml |
| --count N | Maximum new tokens, default 1. Stop at im_end or endoftext |
| --temperature T | Greedy at 0, positive values enable sampling |
| --top-k K, --top-p P, --min-p P | Defaults are 20, mode-specific top p and 0 |
| --presence-penalty N, --frequency-penalty N | Each accepts −2 to 2. Frequency defaults to 0 |
| --repetition-penalty N | Positive multiplier, default 1 |
| --seed N | Random seed, default 0 |
| --chat | Wrap one plain user message. Control tags in the input remain ordinary text |
| --messages | Read a JSON array of text messages ending with a user turn or tool result |
| --effort LEVEL | Select off (default), low, high or xhigh for chat. Sets the template and sampling defaults |
| --json | Return parsed chat content and the incomplete_reasoning flag. With reasoning enabled, also return reasoning_content |
| --batch | Read up to 64 sequential JSON Lines requests and share weights. See below |
| --long-kv | Allow E5M2 KV for requests over 262,144 total tokens. Experimental |
| --special | Recognize control tokens in trusted, already-rendered inputs |
| --ids | Emit unfiltered output IDs including any thinking blocks and stop token. Diagnostic use only |
| --cache-mib N | Override host row payload for the selected [engram format](SERVING.md#engram-storage). Metadata is extra |
| --warm | Fill the cache from consecutive checkpoint rows first |
| --graphs | Target-only CUDA graphs without drafting |
| --tensor-core | Select fast graph prefill on CUDA peers. Default for serve and graph generation |
| --scalar-prefill | Use scalar prefill with 32-row graphs and the scalar expert layout |
| --eager | Target-only, one token per step, no CUDA graphs |
| --mtp | Fixed three-draft graph verification, also the default when count is at least five |
| --draft-vocab MODE | Set draft coverage to adaptive (default), prompt, 70k, 103k or full. This works independently of draft depth. |
| --depth N | Select one to four drafts instead of three |
| --adaptive | Start at four drafts and adjust from the number accepted over 24 rounds, then every 128 rounds |
| --staged | Enable adaptive MTP. After 24 rounds, stop extending a chain when a sampled proposal has probability below 0.8. Still verify that token |
| --lookup | After the first draft, use exact 16-token prompt matches to propose the remaining tokens in a chain. Off by default |
| --rejection | Enable speculative rejection sampling. Requires positive temperature and top-k at most 32 |
| --repeat N | Repeat with fresh state and seed, sharing weights and engram cache. Only the final completion is printed |
| --benchmark | Suppress output and ignore EOS. Report sustained timing after the batch containing token 128. Requires graphs and count above 128 |
| --host | Force pinned host transfers to exercise the fallback |

Both `serve` and `generate` default to adaptive draft vocabulary for
eligible MTP steps. The command line overrides `[server].draft_vocab`.
Use `--draft-vocab full` to keep all proposals on the full head, including
with `serve --hf`. This preserves MTP. See [draft selection](SERVING.md#decode-scheduling)
for request controls and the effect on seeded output.

With no execution flags, generation uses CUDA graphs and seeded verification.
The draft proposes a continuation, then the full model samples using the same
random draws as target-only generation. Only matching tokens can advance the
draft prefix. The last few tokens run on the target alone. Use --graphs alone
to bypass drafting or --eager for the diagnostic path. MTP loads about 844
MiB of extra weights per GPU. Reduced drafts can add a 256.25 MiB
copy on GPU 1 for balanced projection with NVLink. Cordite falls back
to local rows when needed. Each request reserves additional rollback space.
See the [draft comparison](RESEARCH.md#request-local-draft-vocabulary)
for speed and seeded replay results.

For higher sampled throughput, combine --staged and --rejection as in the
example. Use --adaptive to adjust the depth without early stops. With
--staged, only rounds that reach the current ceiling update the depth
statistics. Use --staged alone to preserve the seeded target sequence.
With --rejection, the engine samples from the target distribution with
a residual correction on rejection. It consumes random draws differently,
so the text can change at the same seed. Both paths use the complete vocabulary and original weights.
The reported mean accepted length includes the target token. The four
depth_rounds counters count verification rounds at depths one through four.

Use --lookup for verbatim edits or copying from the current prompt.
The first draft still runs to update the draft cache. Each proposed copy
then uses a point distribution, and the target checks all of them. This
can reduce acceptance on new material. It adds at most 256 KiB of index
entries per request. It does not reuse KV or search other requests.

Above 1,024 MiB the cache requires a bounded memory scope with the
limits described above. The allocator budgets row bytes, metadata, current
usage and reserves of 2 GiB below the hard limit and 1 GiB below the soft
limit. The maximum payload is 27,136 MiB (26.5 GiB). Measure the
actual workload before changing the default. Warmup can read tens of GiB.
At that maximum budget, warm BF16 runs default to the
[lossless CPU cache](SERVING.md#lossless-bf16-host-cache) unless a
GPU cache or a partial row policy is selected. Set the top-level
`engram_compress = false` to retain partial caching.

## Chat and prompt reuse

For a text conversation, pass a JSON array on stdin. The renderer accepts
system, developer, user and assistant roles. Historical assistant messages
may include a string reasoning_content. Unknown fields and non-text inputs
are rejected. Use the [HTTP API](SERVING.md#routes) for tools or images.

~~~sh
printf '%s' '[{"role":"user","content":"Give one example of a prime number."}]' |
  scripts/guarded.sh build/sm86/cordite generate --messages --effort low --json --count 512
~~~

Plain chat output contains only answer text. Opening and closing controls
are recognized by token ID, including a new block after an answer starts.
Unexpected thinking in off mode is discarded. Literal tags encoded as
ordinary text stay visible. If the model runs out of tokens while thinking,
JSON reports incomplete_reasoning and no unfinished reasoning enters content.
A model emitting reasoning as unmarked answer text cannot be detected this way.
Raw mode and --ids bypass output filtering.

Generation inherits [Qwen’s mode-specific sampling values](SERVING.md#sampling-and-controls).
With `--chat` or `--messages`, the default effort is off. Raw text
uses the thinking preset without applying a chat template. Each supplied
flag overrides just that field. Use `--temperature 0 --presence-penalty 0`
for unpenalized greedy decoding. Presence alone can use compact GPU
candidates. Frequency and repetition penalties require full logits
and can slow decode. Scoring and probes remain unfiltered.

Use encode to convert UTF-8 to whitespace-separated IDs and decode to reverse
that operation. For example, pipe assistant output IDs into decode --chat
--effort high --json to inspect channel separation. Match the original
generation effort. Neither command needs a GPU.

With --batch each input line is an object containing prompt, or messages
with --messages. A nonempty cache_salt string opts into KV reuse between
adjacent requests carrying that same value. Missing and empty salts disable
reuse. Set salts according to the trust boundary. They are not authentication.
The process reads the complete input before generation and returns one
JSON object per line with prompt_tokens, cached_tokens, completion_tokens
and either raw output_ids or parsed chat fields.

~~~sh
printf '%s\n' '{"prompt":"Name a planet.","cache_salt":"demo"}' \
  '{"prompt":"Name a planet.","cache_salt":"demo"}' |
  scripts/guarded.sh build/sm86/cordite generate --chat --batch --count 32 --cache-mib 64
~~~

Only exact shared token prefixes can hit. Up to four recurrent checkpoints
are kept at graph boundaries aligned to 32 tokens. A change in prompt
length can change the graph width and prevent reuse from that point.
The next token must also match
because the draft cache depends on it. The final prompt token is always
replayed. Generated suffixes are never reused. The short example above can
therefore report zero cached tokens. Each row restarts the seed and adaptive
policy. --repeat and benchmarks retain fresh KV. A batch runs serially and
shares sampling options, output budget and one KV pool. All state is
discarded at exit. The serve command instead schedules new work as slots become available.

## Context limits

For `generate` and the starter TOML, the default cap is 262,144 tokens
including the requested output. Automatic HTTP serving enables long KV
and shares a pool of up to 1,048,576 tokens across requests.

**Offline generation.**
Reservations round up to four positions. Tensor Core prefill reserves
the larger backing allocation even for short requests so the workspace
fits alongside BF16 KV.
With explicit --long-kv, a larger reservation selects E5M2 KV throughout
the request, up to 1,048,576 tokens. Shorter reservations still use BF16.
The compressed sparse index stays BF16, and neither weights nor engrams
change. Do not mix the two reservation tiers in one batch. There is no
mid-request conversion. The long tier is experimental and may change output.
The [full-window HTTP test](BENCHMARKS.md#full-window-retrieval) covers
a single target in repetitive filler.

**HTTP serving.** The scheduler can switch the entire pool to E5M2 and
replay active histories under aggregate pressure. It returns to BF16 at
idle. See [scheduling](SERVING.md#scheduling-kv-and-prompt-reuse).

For NVLink peers, the native server can [shard BF16 engram rows](SERVING.md#optional-nvlink-sharding)
with `--long-kv --hot-mib 670 --shard-hot`. Up to 1,340 MiB of
unique rows can reuse idle KV space across the two GPUs. The scalar
fallback can hold 6,682 MiB. Larger requests for hot space are capped
to fit the active prefill plan. Long requests reclaim this space.
Numeric budgets default to mirroring. Use `--long-kv --hot-mib auto`
for [automatic GPU caching](SERVING.md#automatic-gpu-row-cache). On
NVLink it can promote RAM hits and use extra VRAM on either card.

With a complete warm FP8 table, `--hot-mib device` requests
[GPU lookup](SERVING.md#gpu-lookup-for-a-full-fp8-table). Add
`--verify-hot` to compare full logits against automatic host lookup
before accepting requests. This startup check requires active GPU lookup
and Tensor Core prefill. It fails startup on an unavailable path or
different logits. Omit the check to allow fallback.

## Validation

See the [release checks](RELEASE_CHECKS.md) for SDK compatibility,
full-window retrieval, mixed load, HTTP throughput and numerical comparisons.
The [checkpoint comparison](RELEASE_CHECKS.md#original-checkpoint-comparison)
can score the original BF16 language model by loading one layer at a time.
It is an offline evaluation only.

For the optional comparison suite, set PYTHON to a Python 3.11+ interpreter
with tiktoken and PyTorch. The remaining tests use the C++ binaries.
Use an idle window. Each GPU process reloads the model.

~~~sh
tests/validate.sh local.toml
python3 tests/conversation.py build/sm86/cordite local.toml
# Optional full allocation with a short prompt on both tiers
python3 tests/reservation.py build/sm86/cordite local.toml
# Optional 262,145-token synthetic retrieval test. Allow several minutes.
python3 tests/long_prompt.py build/sm86/cordite local.toml
~~~

The fixed probe command emits binary diagnostics for the final token
of a synthetic prefix. It defaults to a single token.
Pipe it directly into tests/reference.py. The rows command emits row IDs
only and is intended for synthetic CPU tests. The independent CPU reference
checks the top token and reports numerical differences. It does not certify
parity with a serving deployment.

To check the scalar implementation against a second evaluation with the
same operation order, run this command during an idle window. This mode
requires CUDA-enabled PyTorch. It uses SM86 elementary functions and
requires all ordered experts and every logit to match on the fixed probe.
The probe and reference share a single memory guard. No
prompt or diagnostic file is written.

~~~sh
scripts/guarded.sh bash -o pipefail -c '
  build/sm86/cordite probe --config local.toml --cache-mib 32 |
  python3 tests/reference.py --match-sm86 local.toml
'
~~~

Use the same --count argument on both sides of the pipe to check the
last position of a longer synthetic prefix. Lengths 1–4 are supported.
The four-token case includes the first nonzero delayed engram convolution
tap, prior keys and values, and three updates of nonempty DeltaNet state.
This check exercises eager execution and does not evaluate Tensor Core prefill.

### Scoring fixed continuations

The CUDA binary can score the last N tokens of a supplied text after a
nonempty prefix. It tokenizes the full input once and feeds back the
actual suffix tokens. This uses target-only graphs, full FP32 logits
and a double-precision log-sum-exp. It reports the number of scored
tokens, top-one hits and mean negative log likelihood in nats. Lower
loss means more probability assigned to those exact tokens. Sampling
settings are rejected. Score mode emits no text, labels or predictions.

~~~sh
printf '%s' 'The sum of two and two is four.' |
  scripts/guarded.sh build/sm86/cordite score --config local.toml --cache-mib 64 --count 3
~~~

Compare identical token sequences and boundaries. Scoring forces full
logit copies to the CPU and is unsuitable for timing ordinary decode.

### Timing

To reproduce the [live speed results](BENCHMARKS.md#live-bf16-throughput),
use [the loopback client](RELEASE_CHECKS.md#live-speed-checks) with an
existing warm service. The offline CLI tests below load a separate
model and use different timing boundaries.

Run the native timing check on idle GPUs with the same memory guard.
The default covers the first writing and code fixtures at 2,048 output tokens
each, printing first-pass and warm rates. This forces the output length
even if the model produces a stop token. Add --chat to run the same prompts
as user messages with normal stopping and first-token-excluded decode timing.
Use --staged for confidence-based early stops, --all for all 16 fixtures or
--seeded for the deterministic verification path. Each fixture loads the
weights once. Repeats share filesystem and engram cache state. The script
discards generated text and writes no prompt or token files.

~~~sh
python3 scripts/native.py --config local.toml --chat --staged
python3 scripts/native.py --config local.toml --staged --all --repeat 4
python3 scripts/native.py --config local.toml --prefill-16k
~~~

Four trials give a first pass and three warm measurements. The summary
pools tokens over elapsed time within a suite before taking the warm
median. The separate 16K prefill test divides input length by time to
first token on a repeated synthetic input with target-only graphs.
It checks the final response for the requested color and discards it.
Both timings exclude load time. The first prefill can include lazy graph capture.

The loopback benchmark in scripts/baseline.py targets a separately running
idle server with the SGLang /generate API. It generates substantial synthetic
traffic. Run it only in an authorized benchmark window. It supports
--historical for 384-token comparisons and defaults to three full suites.
The native serve command supports this benchmark. Set SGLANG_BENCH_KEY
to match the server key when authentication is enabled.
