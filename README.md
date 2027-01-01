# Cordite

**Qwen4-35B-A3B on two RTX 3090s. One Linux executable.**

Cordite serves text, vision and tool calls from a single C++20 and CUDA
process. It keeps the original BF16 engrams, uses multi-token prediction
(MTP) for interactive chats and batches up to eight streams across the
same two GPUs. The shared context pool scales to **1,048,576 tokens**.

| [Prompt processing](#peak-speeds) | [Single-stream decode](#throughput-by-context-length) | [Eight-stream decode](#eight-clients-at-once) |
|---|---|---|
| **12,147 tokens/s peak prefill** | **376.1 tokens/s peak decode** | **655.4 output tokens/s combined peak** |
| 11,677 tokens/s median at 8K | 288.5 tokens/s pooled at 1K | 637.6 tokens/s pooled across nine bursts |

Measured on **two 24 GiB RTX 3090s with NVLink and 32 GiB of RAM**.
The warm [BF16 service](docs/DEPLOYMENT.md#warm-bf16-profile) processed
every prompt from scratch in the context sweep. Peak prefill came
from an 8,192-token tool prompt. Peak decode came from a 44-token
tool call with xhigh reasoning. At 261,120 input
tokens, pooled decode reached **217.2 tokens/s**. Across eight streams,
including prompt processing, Cordite delivered **596.1 tokens/s** from
first send to last token. [See the workloads and timing windows](docs/BENCHMARKS.md#live-bf16-throughput).

[Quick start](#quick-start) · [First request](#first-request) · [Features](#what-you-can-do) ·
[Build](#build) · [Weights](#checkpoints) · [API](docs/SERVING.md) ·
[Benchmarks](docs/BENCHMARKS.md) · [74 optimizations](docs/PERFORMANCE.md#optimization-catalog)

## Quick start

Download **`cordite-linux-x86_64-sm86`** from this repository's Releases
or [build from source](#build). For the release binary, start with an
idle GPU pair and **65 GiB free** in the Hugging Face cache.
Run these commands on Linux.

~~~sh
chmod +x ./cordite-linux-x86_64-sm86
./cordite-linux-x86_64-sm86
~~~

The Linux x86-64 executable statically links the CUDA runtime, cuBLAS,
C++ runtime, image codecs and HTTPS client. It uses the host's glibc and
dynamic loader for driver compatibility. Use Ubuntu 24.04 or a compatible
glibc-based system. You need a CUDA 13.1 compatible
NVIDIA driver with its userspace libraries, a trusted system CA bundle for
downloads and the memory guard described below. No CUDA Toolkit, Python
or package installation is needed to run the binary on a prepared host.
Windows is untested and has no release build.

The first run fetches the [pinned checkpoint and licenses](https://huggingface.co/johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams/tree/bcbf07feb0229dd249da9a62db4a44a0dc90244f)
into the normal Hugging Face cache. Cordite checks space first,
resumes partial downloads, verifies new files with SHA-256 and reuses
a complete cache offline. To preview
space or use a different disk, see [download options](docs/CLI.md#automatic-serving).

Already have the weights? Use `./cordite-linux-x86_64-sm86 serve --model data/combined`.
[Source builds](#build) and [configured serving](docs/SERVING.md) are also supported.
The [automatic launcher](docs/BENCHMARKS.md#automatic-launch-on-the-combined-checkpoint)
took 168 seconds to load local weights and warm the cache in one trial.

[Automatic serving](docs/CLI.md#automatic-serving) checks available
RAM, cgroup limits, peer access and each GPU's free VRAM. It warms the
cache and serves on `127.0.0.1:5000` with vision, long context, MTP and
xhigh thinking. Use `serve --model DIR --plan` to preview the settings.
No TOML file is required. Use Linux cgroup v2 and a systemd user session or an existing
[guarded scope](docs/DEPLOYMENT.md#ram-and-vram).

## First request

Once the server is ready, try a short request in a second terminal.

~~~sh
curl -fsS http://127.0.0.1:5000/health
curl -fsS http://127.0.0.1:5000/server_info
curl -fsS http://127.0.0.1:5000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Name a planet."}],"reasoning_effort":"off","max_tokens":32}'
~~~

A working server returns a message and usage counts. On the measured
peer pair `tensor_prefill_rows` starts at 8192. Zero indicates scalar
prefill. The first request can include graph capture and disk reads.
Use Ctrl+C to stop a foreground trial.

For Open WebUI or an OpenAI client, use `http://127.0.0.1:5000/v1` as
the base URL from the same host. The [API guide](docs/SERVING.md#routes)
lists supported Chat Completions, Responses, Messages, Completions and
native fields. Automatic serving defaults to xhigh. The TOML example
defaults to direct answers. Set
`"reasoning_effort":"xhigh"` per chat request and allow room for thinking.
Client functions run in the client. Built-in search, remote image
fetching and automatic prefix sharing start disabled.

Keep the listener private. Read [security and privacy](SECURITY.md)
before enabling remote access or sharing cached prefixes.

## What you can do

- [Stream chat and raw completions](docs/SERVING.md#client-examples)
  through Chat Completions, Responses, Messages, Completions or native
  `/generate`. Send the full conversation on each turn.
- [Choose direct answers or reasoning](docs/SERVING.md#sampling-and-controls).
  Thinking and visible text share one output budget.
- [Send images](docs/SERVING.md#images), [define client tools or request
  structured JSON](docs/SERVING.md#tools-and-structured-output). Images and
  constrained JSON use target-only decode. The [compatibility guide](docs/API_COMPATIBILITY.md)
  lists accepted, ignored and rejected fields.
- [Generate a batch or score a sequence](docs/CLI.md#choosing-a-command)
  from the command line. [Monitor a server](docs/SERVING.md#live-metrics)
  for queue pressure, cache hits and draft acceptance.

## How it works

Each GPU owns part of the model. On the peer path, the two cards split
attention and vocabulary projections, route tokens to the GPU holding
each expert and exchange results directly. [CUDA graphs](docs/ARCHITECTURE.md#decode)
replay repeated work across both devices.

Cordite runs the packed INT4/INT5 experts from Cyankiwi's QAT checkpoint.
The large embedding table, called the **engram table**, can stay on
disk. A bounded RAM cache serves frequently used rows. With a
27,136 MiB host cache, `--warm` and GPU row caching off, Cordite
defaults to [lossless CPU compression](docs/SERVING.md#lossless-bf16-host-cache)
for the original BF16 table. Smaller caches keep using disk. On NVLink
systems, optional GPU caching can serve hot rows directly. The CLI
and HTTP server run without Python.

### Which optimizations matter for my workload?

| Workload | What Cordite does | Measured benefit | Cost or limit |
|---|---|---|---|
| Fresh documents | [Compress all BF16 rows in RAM](docs/BENCHMARKS.md#lossless-bf16-cache) to avoid disk misses | 38.15 GiB fits in 26.28 GiB. Median first token **354 ms sooner** on ~12K inputs | **59.6 s** more startup time. Requires the full cache budget |
| Repeated conversations | [Restore a compatible prefix](docs/SERVING.md#automatic-prefix-caching) and recompute the output head | [1.87 ms median first token](docs/BENCHMARKS.md#automatic-prefix-reuse) on exact 16K repeats | Opt in with a salt or enable sharing on a trusted server. Entries can be evicted |
| Direct answers | [Apply presence penalties on the GPU](docs/RESEARCH.md#integrated-checks) so the CPU can sample from a short list | With full drafts, Python rose from **225.7 to 302.6 tok/s** and writing from **152.4 to 186.8** | Other penalties and constraints can require full scores |
| Single-stream generation | [Adapt the draft vocabulary](docs/RESEARCH.md#request-local-draft-vocabulary) to reduce projection work. Verify against all 248,320 target IDs | **5.5% higher pooled decode** than full drafts across 48 paired runs | Fewer proposals may be accepted. Seeded answers can change. Use `--draft-vocab full` to opt out |
| Concurrent requests | [Batch three to eight ready decoders](docs/BENCHMARKS.md#when-does-mtp-switch-off) and share expert weights | At six clients, grouping raised [direct decode](docs/BENCHMARKS.md#copying-and-two-client-batching) from **503.1 to 537.0 tok/s** combined | A batched stream gives up MTP for the rest of its reply. Individual callers share throughput |
| Very long prompts | [Switch the shared KV pool to E5M2](docs/SERVING.md#scheduling-kv-and-prompt-reuse) when BF16 fills up | **4× the shared capacity** with long KV enabled | Lower precision can change answers. Active requests replay and cached prefixes expire |

Lossless compression [matched all 559 score vectors and 31 chat replies](docs/BENCHMARKS.md#cpu-compression-inference-parity)
against raw BF16. Changes to sampling, model weights and KV precision
have [different effects on outputs](#quality-and-precision).

See the [74 optimizations](docs/PERFORMANCE.md#optimization-catalog)
for implementation details and the [profile switches](docs/PERFORMANCE.md#profile-switches)
for automatic and manual settings. The comparisons use different
workloads and controls. Their gains cannot be added together.

## How fast?

For the context and answer tests we sent **57 uncached requests**
to a warm Cordite server on two RTX 3090s with NVLink and 32 GiB of RAM. All
160,003,584 original BF16 engram rows fit in RAM using lossless compression. Eight slots, vision
and long context were enabled. We used adaptive drafts with balanced
projection. GPU presence penalties and expert grouping were enabled. History
copying and two-client batching were off. One request ran at a time.
The [BF16 profile comparison](docs/BENCHMARKS.md#bf16-decode-profiles)
uses the same workloads with full drafts, CPU presence penalties and
grouping disabled at widths four through seven.

### Peak speeds

These are the fastest individual observations in the xhigh context
sweep. They came from different requests. We checked the function
name and arguments without executing the tool.

| Fastest single request | Rate (tok/s) | Input tokens | Task | Output tokens |
|---|---:|---:|---|---:|
| Prefill | 12,146.5 | 8,192 | tools | 44 |
| Decode | 376.1 | 1,024 | tools | 44 |

### Throughput by context length

Each prompt ran three times with seed 42, MTP and a 192-token output
budget. Prefill and first-token latency are medians over nine requests
per length. The three task columns show median decode tokens/s. Pooled
decode counts tokens after the first across all nine replies, divided
by their combined decode time.

| Input tokens | Prefill (tok/s) | First token (s) | Writing | Code | Tool call | Pooled decode |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 9,499 | 0.108 | 282.3 | 276.8 | 373.5 | 288.5 |
| 8,192 | 11,677 | 0.705 | 230.1 | 239.7 | 351.4 | 244.0 |
| 16,384 | 11,140 | 1.477 | 248.4 | 237.6 | 329.6 | 251.6 |
| 65,536 | 10,321 | 6.376 | 238.9 | 250.1 | 313.0 | 251.6 |
| 261,120 | 9,037 | 28.988 | 186.2 | 220.4 | 265.8 | 217.2 |

All 15 tool calls finished. The writing and coding probes spent all
192 tokens reasoning. Those columns measure model generation speed.
The first token may belong to reasoning, well before visible answer text.

### How long does an answer take?

We repeated the 1,024-token writing and coding prompts with a 4,096-token
allowance, three times per mode. Direct mode returned a complete
response every time. With xhigh the writing prompt finished, while
the coding prompt spent all 4,096 tokens on reasoning. Finished means
the model stopped with visible content. We did not grade the prose
or run the generated code.

| 1K input | Mode | Finished answers | Median output | Median reasoning | Pooled decode (tok/s) | Median HTTP time (s) |
|---|---|---:|---:|---:|---:|---:|
| Writing | Direct | 3/3 | 1,020 | 0 | 197.9 | 5.247 |
| Code | Direct | 3/3 | 3,412 | 0 | 349.4 | 9.854 |
| Writing | xhigh | 3/3 | 1,899 | 1,006 | 227.7 | 8.429 |
| Code | xhigh | 0/3 | 4,096 | 4,096 | 274.5 | 14.996 |

With the [full-draft control](docs/BENCHMARKS.md#bf16-decode-profiles),
direct coding took 15.578 seconds at 233.2 tokens/s. The adaptive
profile produced 201 fewer tokens at a higher rate. For xhigh writing,
the control decoded faster (258.8 tokens/s) but spent the entire
budget on reasoning. Each set of three repetitions used the same seed,
so these results represent one response per case.

The [benchmark report](docs/BENCHMARKS.md#live-bf16-throughput) includes
every timing range, MTP acceptance and the service log cross-check.
The [reproduction commands](docs/RELEASE_CHECKS.md#live-speed-checks)
use synthetic inventory text. These are warm source-build results.
Startup, download and simultaneous users have separate costs.

### Sustained single-stream decode

The medians were **233.36 tokens/s for writing** and **348.59 for code**.
Both cleared the [performance targets](PLAN.md#how-to-judge-a-change) of 200 and 300 tokens/s.
The [sustained benchmark](docs/BENCHMARKS.md#sustained-single-stream-decode)
uses 48 native requests across three passes. Each generates 2,048
tokens, even after EOS. Timing starts after the update containing
token 128. These rates measure continued generation without chat
formatting or normal stopping.

### Eight clients at once

Eight simultaneous writers reached **653.9 output tokens/s** pooled
over three bursts. The fastest writing burst reached **655.4**. Across all nine
bursts, eight clients generated **27,648 tokens in 46.38 seconds** of
request time. This includes prefill and excludes idle gaps. The native
streaming test used short prompts and forced 384 tokens per stream.
[Throughput by client count](docs/BENCHMARKS.md#eight-clients-on-the-live-bf16-service)
shows how the scheduler switches from speculation to batched decode.
Pooled simultaneous decode was **5.0% slower** than the
[full-draft control](docs/BENCHMARKS.md#bf16-decode-profiles).
The timed bursts used just three MTP rounds. The two builds ran in
separate sessions with no fixed seed for this workload.

### Context, memory and startup

- **Warmup trades startup time for faster requests.** Packing the
  [entire BF16 table](docs/BENCHMARKS.md#lossless-bf16-cache) added
  59.6 seconds to startup on the test machine. The full table then
  served row lookups from RAM.
- **Room for a million tokens.** Short requests borrow unused KV space
  for prefill. Long requests reclaim it. A [full-window trial](docs/BENCHMARKS.md#full-window-retrieval)
  retrieved one record from 1,048,544 input tokens of repetitive text.
- **Smaller hosts can use disk.** [Direct reads](docs/BENCHMARKS.md#bf16-prefill-read-experiments)
  cut median first-token time from 3.59 to 2.41 s in the 16 GiB scenario.
  The [second-drive trial](docs/BENCHMARKS.md#bf16-table-on-a-second-drive)
  measured partial caches at both RAM budgets.

See the [optimization catalog](docs/PERFORMANCE.md#optimization-catalog),
[FP8 kernel comparison](docs/BENCHMARKS.md#context-and-speculative-decode)
and [live concurrency results](docs/BENCHMARKS.md#eight-clients-on-the-live-bf16-service).

## What fits

| Resource | Behavior |
|---|---|
| GPU pair | The tested target is two SM86 cards with peer access. NVLink enables the measured fast path. |
| Host RAM | Automatic sizing uses available memory. Full lossless BF16 uses a 26.5 GiB budget. The manual example starts at 256 MiB. Allow room for the OS and runtime. |
| Shared context | The server starts with 262,144 BF16 KV positions. With long KV enabled, aggregate demand can move all requests to a 1,048,576-position E5M2 pool. It returns to BF16 when idle. |
| Concurrency | Up to eight slots share weights and context. A nearly full-window request can occupy the entire pool. The automatic launcher falls back to two slots if needed. Waiting requests queue separately. |

For multiple users, read [how queueing and replay work](docs/SERVING.md#scheduling-kv-and-prompt-reuse).

## Quality and precision

The pinned combined checkpoint uses original BF16 engrams. To use
FP8 engrams, supply a fused QAT checkpoint with a bundled FP8 table. Changing
the table, KV precision or arithmetic can change routing and answers.

Adaptive drafting keeps all 248,320 target IDs and the existing KV
tiers. In [verification checks](docs/RESEARCH.md#integrated-checks), all
630 batched target vectors matched serial results byte for byte.
Rejection sampling corrects for the draft distribution, but can use
different random draws when coverage or concurrency changes. Across
48 paired runs, 19 adaptive outputs matched the full-draft token hash.
A separate [fixed-draw check](docs/RESEARCH.md#request-local-draft-vocabulary)
matched all 36 pairs. These checks do not remeasure task accuracy.

The **BF16 engram** evaluation scored **59.18% on 12,032
MMLU-Pro questions** using two examples, thinking off and answer-letter
ranking. It scored **60.0% on 250 BBH seven-object deduction questions**.
The original BF16 model scored 58.29% and 63.6% respectively. In a
separate xhigh run Cordite passed **338 of 800 BFCL Multi-Turn episodes**
(42.25%). On 102,400 fixed next-token targets, perplexity was **3.3736**
and mean KL divergence from Transformers BF16 was **0.05270 nats/token**.
These quality tests used separate builds from the speed tests.
The [quality comparison](docs/BENCHMARKS.md#quality-and-agent-results)
includes llama.cpp, Strata, perplexity, KL divergence and the limits
of each comparison.

With **bundled FP8 engrams**, enabling the parallel mixer, register
scan and batched selector preserved all
45 [sampled regression responses](docs/BENCHMARKS.md#sampled-throughput-with-three-kernel-changes)
and their MTP counters. Separate FP8 quality runs scored **59.24% on MMLU-Pro**,
**57.6% on BBH deduction** and **322/800 on BFCL**. The [paired
engram tests](docs/BENCHMARKS.md#what-changes-with-the-engram-table)
found slightly higher divergence from the original model with FP8.
The sampled BFCL runs also differed in build and cache settings.

For each engram format you can [replay nine synthetic cases](docs/RELEASE_CHECKS.md#accuracy-checks-on-a-running-service)
on a running server using the published response digests. To verify the
tables offline, run `python3 scripts/benchmark_summary.py --check`
with Python 3.11 or newer.

## Build

The tested toolchain is Ubuntu 24.04 x86-64, GCC 13, CMake 3.28, Ninja
and CUDA 13.1. Install a compatible driver and CUDA 13 toolkit including
NVML, cuBLAS and CUB. Put `nvcc` on PATH. The SM86 preset builds native
machine code for compute capability 8.6 only.

~~~sh
sudo apt-get update
sudo apt-get install build-essential cmake ninja-build libboost-dev \
  nlohmann-json3-dev libvalijson-dev libtomlplusplus-dev libpcre2-dev \
  libssl-dev libcurl4-openssl-dev libavcodec-dev libavutil-dev libswscale-dev
cmake --preset sm86
cmake --build --preset sm86 --target cordite unit check_compression check_automatic check_hub -j 2
ctest --preset sm86 --output-on-failure
build/sm86/cordite --help
~~~

For optional [asynchronous BF16 reads](docs/SERVING.md#bf16-prefill-io),
install `liburing-dev` before configuring CMake. Existing combined
checkpoints work without any conversion.

CMake 3.25 or newer is required. Lower the build parallelism to `-j 1` on
memory-constrained systems. [scripts/dependencies.sh](scripts/dependencies.sh)
can extract pinned Ubuntu packages for Boost, JSON, TOML and PCRE2 if
those versions remain in your apt sources. The system packages above
are the simpler option. For diagnostics and tests on a CPU-only machine
use `cmake --preset cpu`, `cmake --build --preset cpu -j 2` and
`ctest --preset cpu --output-on-failure`.

## Checkpoints

For the BF16 engram setup used in the benchmarks, download
[johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams](https://huggingface.co/johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams).
This single directory is sufficient for serving. You can skip the
exporter and the separate full-precision download.

Review the model card and licenses. Running the CUDA executable without
arguments downloads the required files automatically. For a separate
local directory you can instead install the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
for the download. If the repository requires authentication, run
`hf auth login` with an account that has read access. From the project
root, run the download once and preview the launch plan on an idle GPU pair.

~~~sh
hf download johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams \
  --revision bcbf07feb0229dd249da9a62db4a44a0dc90244f --local-dir data/combined
build/sm86/cordite serve --model data/combined --plan
~~~

Cordite reads local safetensors, model configuration and tokenizer files.
It does not run checkpoint Python. For a manual setup, follow the
[combined checkpoint configuration](#configure-the-combined-checkpoint).

### Checkpoint revisions and storage

**Check the revision before downloading.** The split-expert
[Cyankiwi QAT release](https://huggingface.co/cyankiwi/Qwen4-35B-A3B-QAT/tree/e11e2e06fdaf60fa7384c17bf24e22ae94f829cd)
uses different model weights from the combined checkpoint. Use the
[BF16 exporter](#build-a-single-bf16-engram-checkpoint) below to combine
these experts before serving. The raw loader expects fused experts.
The sizes below and the headline benchmarks use the fused
`cyankiwi/Qwen4-35B-A3B-QAT-HAWQ` revision
`dce1f6dfdeb8b257c01a8837997ad5f3343e9537`. The combined checkpoint
pairs those weights with BF16 engrams from `Qwen/Qwen4-35B-A3B`
revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`. See the [matched speed
tests](docs/RESEARCH.md#comparing-checkpoint-revisions-in-cordite) and
[102,400-token comparison](docs/RESEARCH.md#qat-revisions-on-the-extended-sample)
before choosing a revision.

| Setup | Required directories | Measured safetensors on disk |
|---|---|---:|
| Embedded BF16 engrams | [Combined checkpoint](#checkpoints) in `data/combined` | 67.71 GB |
| Bundled FP8 engrams | Fused QAT-HAWQ in `data/qat` | 47.23 GB |
| Separate BF16 engrams (default example) | QAT-HAWQ plus [original Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) in `data/bf16` | 160.88 GB total |

Keep `config.json`, the safetensors index and every shard in each
directory. The QAT directory also needs `tiktoken.model` and
`tokenizer_config.json`. The original directory supplies the BF16
engram table only. The packed experts always come from the QAT source.

Copy [example.toml](example.toml) once and edit your local copy.

~~~sh
cp -n example.toml local.toml
~~~

For separate BF16 engrams, set both paths in the example. For the
bundled FP8 table, replace the top-level settings above `[server]` with
the following block.

~~~toml
model = "data/qat"
engram_format = "fp8"
cache_mib = 256
~~~

Check the files and tokenizer before reserving the GPUs.

~~~sh
build/sm86/cordite inspect --config local.toml
printf 'The capital of France is' | build/sm86/cordite encode --config local.toml
~~~

### Build a single BF16 engram checkpoint

If you already have the combined checkpoint, skip the export. To build
one locally, download both source repositories in full, keep them
unchanged during conversion and allow about 68 GB of additional space.
The destination must be new and outside both source directories.

~~~sh
python3 scripts/stitch_engrams.py --qat data/qat --bf16 data/bf16 --output data/combined
~~~

Before sharing an export, record both source repository names and exact
commit IDs in `data/combined/README.md`. The exporter writes a generic
Cordite model card because local checkpoint directories can come from
different revisions.

The exporter uses the Python 3.11 standard library and no GPU. It checks
the tokenizer, model configuration and PLE hash parameters. It replaces
the FP8 table with 128 original BF16 tensors and removes the scale and
dtype override. For split checkpoints it joins the packed weights,
scales and zero points in numeric expert order, gate before up, without
requantizing. Vision, MTP and other payloads retain their source bytes.
It streams the output into new safetensors
shards with aligned engram payloads, then reads back every tensor and
compares SHA-256 digests before renaming the temporary directory. It
never deletes either input.

### Configure the combined checkpoint

For automatic serving, go directly to [Start a server](#start-a-server).
For manual configuration, copy `example.toml` to `local.toml` if needed.
Replace the top-level settings in `local.toml` with this block. **Remove
the `engrams` line** so the loader uses the table inside `model`.

~~~toml
model = "data/combined"
engram_format = "bf16"
cache_mib = 256
~~~

Run `build/sm86/cordite inspect --config local.toml --mtp` and look for
`BF16_rows=160003584`. The combined directory alone supports serving,
including disk-backed cache misses. Full-model Transformers comparisons
still need the original BF16 checkpoint. Before sharing the directory,
review its model card, source licenses and bundled tokenizer files.

### Copy the BF16 table to a second drive

Keep the combined checkpoint where it is. On another mounted drive
with at least 39 GiB available, choose a new output directory. The
parent must already exist. For example, with a drive at `data/fast`,
run the following command from the repository root.

~~~sh
python3 scripts/stitch_engrams.py --engrams-only --bf16 data/combined --output data/fast/table
~~~

This writes the 128 BF16 tensors, three lookup tensors and the small
configuration and index needed to read them. It verifies each tensor
against its source using SHA-256 before renaming the temporary directory.
The output is a table for Cordite. Keep using the full checkpoint
for `model`. To use the copy, add the following top-level settings
before `[server]` in a separate configuration.

~~~toml
model = "data/combined"
engram_format = "bf16"
engrams = "data/fast/table"
engram_io = "direct"
~~~

The last line enables [optional batched reads](docs/SERVING.md#bf16-prefill-io).
For a single drive, omit `engrams` and start with the combined checkpoint.
An explicitly configured missing or invalid table causes startup to fail.
The table copy does not modify the original files. An original BF16
checkpoint also works as the source for `--engrams-only`.

## Start a server

Start with an idle GPU pair. If another service owns the devices,
use the [deployment guide](docs/DEPLOYMENT.md) to plan a cutover.
Pick one of these [automatic starts](docs/CLI.md#automatic-serving)
according to the engram weights you want to use.

~~~sh
# Embedded BF16
build/sm86/cordite serve --model data/combined
# Separate original BF16 table
build/sm86/cordite serve --model data/qat --engrams data/bf16
# Bundled FP8 table
build/sm86/cordite serve --model data/qat
~~~

For a manually configured server, these commands use the small cache
and loopback listener from the example with vision and long context.

~~~sh
nvidia-smi --query-compute-apps=pid --format=csv,noheader
build/sm86/cordite hardware
build/sm86/cordite serve --config local.toml --vision --long-kv
~~~

Use the [first request](#first-request) to check readiness and send a message.

## Documentation

| I want to… | Guide |
|---|---|
| Run a prompt, batch or score from the terminal | [CLI](docs/CLI.md) |
| Integrate clients, tools, images or streaming | [HTTP API](docs/SERVING.md) · [API compatibility](docs/API_COMPATIBILITY.md) |
| Size caches or install a service | [Deployment](docs/DEPLOYMENT.md) |
| Compare speed, quality and storage | [Benchmark report](docs/BENCHMARKS.md) · [Aggregate data](docs/3090-nvlink.json) |
| Test an existing server or reproduce a run | [Verification](docs/RELEASE_CHECKS.md) |
| See what makes it fast and which options are active | [Performance optimizations](docs/PERFORMANCE.md) |
| Follow a request into CUDA | [Architecture](docs/ARCHITECTURE.md) · [Decode profiling](docs/DECODE_PROFILE.md) |
| Explore design decisions | [Design goals](PLAN.md) · [Optimization evidence](docs/RESEARCH.md) · [QEngine review](docs/QENGINE.md) |
| Submit a change or build a release | [Contributing](CONTRIBUTING.md) · [Release packaging](docs/PACKAGING.md) |

Cordite's original code uses [The Unlicense](LICENSE). See
[third-party notices](THIRD_PARTY.md) for the separately licensed
benchmark fixtures and external dependencies. Weights and datasets
are distributed separately by their respective publishers.
