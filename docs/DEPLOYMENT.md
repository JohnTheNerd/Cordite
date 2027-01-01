# Deploying Cordite

Use one engine per GPU pair. Do not enable two services competing for
the same port or devices. Schedule an idle window and keep the existing
unit and checkpoints available for rollback.

## Preflight

For a foreground trial on an idle GPU pair, the
[one-command launcher](CLI.md#automatic-serving) accepts the
[combined checkpoint](../README.md#checkpoints) directory directly.
Running the [standalone binary](../README.md#quick-start) with no arguments
first resolves the pinned Hub snapshot and then uses the same planner.
The following steps cover manual configuration and service deployment.

1. Build the [sm86 executable](../README.md#build) as an unprivileged
   user. Copy `example.toml` to `local.toml`. Use both paths for separate
   BF16 engrams. Set only `model` for [embedded BF16](../README.md#configure-the-combined-checkpoint)
   or [opt-in FP8](SERVING.md#engram-storage).
   Use absolute paths for a service. Verify the directories with
   `build/sm86/cordite inspect` and ensure all mounts are available
   to the service user at boot.
2. Review the configuration. The starter TOML uses
   loopback, direct answers, eight slots and a small CPU row payload.
   Enable vision and long KV for the full profile. Choose two slots for
   a smaller fallback. Review [client behavior](SERVING.md) and the
   [trust boundary](../SECURITY.md) before changing the bind address.
3. Check `systemctl show cordite.service qwen4.service sglang.service -p ActiveState -p MainPID`,
   `nvidia-smi --query-compute-apps=pid --format=csv,noheader` and
   `ss -ltn '( sport = :5000 )'`. Do not kill a worker of a restarting
   unit. Drain requests before stopping it through the service manager.
4. Start on loopback first. Check health, model discovery, actual
   generation and any client-specific features before switching traffic.

## Automatic memory sizing

`serve --model DIR` reads Linux `MemTotal` and `MemAvailable` and walks
the visible cgroup v2 hierarchy. A containing group's maximum bounds
the total. Its remaining headroom under both `memory.high` and
`memory.max` bounds availability. The estimate allows reclaim of
inactive file pages. The worker's own memory guard counts its full
current charge.

The launcher reuses a bounded no-swap worker scope with a hard limit
of at most 29 GiB and a soft threshold of at most 28 GiB. Otherwise
it requests a transient scope with `systemd-run --user --scope` and
checks the limits again inside. The requested hard limit is the smallest
of 29 GiB, total RAM minus 3 GiB and available RAM minus 1 GiB. The
soft threshold is 1 GiB lower and swap is disabled. If scope creation
fails, check the user manager or supply a bounded scope yourself.
The launcher never edits the service unit.

The [planner](../src/automatic.cpp) deducts 2 GiB from the hard budget
and leaves 1 GiB under the soft threshold, plus 128 MiB for charges
before allocation. It selects the largest fitting whole-MiB row budget
including the correct tag width or full compressed allocation. It
stops at 27,136 MiB for BF16 or 19,532 MiB for FP8. Additional host RAM
can serve the OS file cache. The cache allocator independently checks
the [limits below](#ram-and-vram). Heavy image or concurrent workloads
may need a lower explicit `--cache-mib`.

The GPU fit check uses NVML free memory on the first two visible SM86
devices. The eight-slot estimate budgets 22,768 MiB on each card plus
896 MiB on the one holding vision. These are rounded estimates from
the tested dual RTX 3090 build. The target reserve is 384 MiB per
headless card or 1,024 MiB if a display is active or its state is
unknown. The planner tries vision on either card, then reduces to
two slots and accounts for the smaller recurrent state allocation
including long-context scratch space. Both devices must fit. A manual
configuration can set `vision_device = 0` or `1` under `[server]`.

This is a startup estimate. It cannot reserve memory against new
allocations by a desktop or another process. CUDA checks the actual
available space again when allocating. If the estimate fails, free
memory, check `CUDA_VISIBLE_DEVICES` and NVML access, then rerun
`--plan`. Automatic selection keeps the full context and model precision.

## RAM and VRAM

The 32 GiB host profile uses cgroup v2 with 28 GiB memory.high,
29 GiB memory.max and zero swap. These are limits for this service.
Other processes and the hypervisor still need headroom. A 24 GiB BF16 row
payload adds 96 MiB of metadata. At the upper limit of 26.5 GiB
(`cache_mib = 27136`), a partial BF16 cache adds 106 MiB. The
[warm CPU-compressed default](SERVING.md#lossless-bf16-host-cache)
uses the full budget for packed rows and raw exceptions, without LRU
metadata. For payloads above 1,024 MiB,
the allocator checks the current cgroup charge plus rows and metadata.
It requires 2 GiB of remaining space below the hard cap and 1 GiB below
the soft threshold at allocation. Later allocations can use this space.
File cache competes for memory. Soft reclaim can cause latency spikes.
Use a smaller value for heavy images, large request bodies or additional
processes. Reduce `cache_mib` if pressure persists.

For a [16 GiB budget](BENCHMARKS.md#host-ram-and-engram-speed) we tested
a BF16 row budget of `cache_mib = 10752`, `hot_mib = 0` and warm startup
under a 12 GiB soft threshold and a 13 GiB hard cap with no swap. This
covered the worker, benchmark client and charged file pages. Both the
unit and the startup guard in this repository target the larger
28/29 GiB profile. A smaller deployment needs corresponding limits
and checks before loading the model. Allow for other services, image
sizes and concurrency when choosing the row budget.

For new documents with partial BF16 residency, test the optional
[direct batched reader](SERVING.md#bf16-prefill-io) on the existing
checkpoint first. The [read comparison](BENCHMARKS.md#bf16-prefill-read-experiments)
used a single filesystem. A separate volume is optional. The 128 BF16
tensors contain 40,960,917,504 bytes before headers. To use a second
volume, [extract a verified table](../README.md#copy-the-bf16-table-to-a-second-drive)
and set `engrams` to the new directory. Keep a second config without
that key for use with the combined checkpoint alone. The loader accepts
symlinked shards only in Hub-style `snapshots/<commit>` directories
with direct links into the same repository's `blobs/<sha256>` directory.

FP8 stores twice as many rows per MiB up to the table size. At
`cache_mib = 19532`, its 160,003,584 rows need 19,531.69 MiB plus
152.59 MiB of tags and LRU ranks. Higher settings up to the existing
27,136 MiB limit allocate the same storage. The memory guard still
checks the capped allocation. Start with a small cache and verify
memory headroom before trying full warmup. The example's 256 MiB
budget also works with FP8. It adds 8 MiB of metadata and leaves
the rest of the table on disk. Budget separately for the OS,
tokenizer, GPU runtime, staging buffers and request handling.
The 32 GiB service profile has not been validated on a 4 GiB host.

With `long_kv = true`, the GPU row cache borrows unused KV memory
during short requests. Check `engram_hot_mib` and `engram_capacity_mib`
on the running process. Start with `hot_mib = 0` to overlap host reads
with the wide graph. [Automatic mode](SERVING.md#automatic-gpu-row-cache)
can allocate additional VRAM on NVLink peers after startup. Monitor
`engram_hot_extra_mib` and free memory on each device. A fixed numeric
budget keeps row storage inside the existing pool.

For a smaller host allocation, account for the full process under load
and adjust the service limits and startup checks together. A fully
warmed FP8 table still occupies roughly 19.22 GiB including metadata,
even when some rows also live on the GPUs. Use a lower `cache_mib` to
trade RAM for checkpoint reads. Test sustained multi-user traffic,
images and context transitions before reducing a container limit.

## Warm BF16 profile

For the tested 32 GiB, dual-GPU setup start from the example and
keep the BF16 source paths. Set `cache_mib = 27136` **before** the
server section. Use `hot_mib = 0` and launch with `--warm`. Do not
enable a GPU row cache or a row profile. The full table is read once
per start. Check `/server_info` for 160,003,584 host rows and a
positive `engram_compressed_bytes`. The measured original table uses
28,215,158,784 bytes. The application still needs separate RAM for
model loading, request buffers and the rest of the runtime.

The [live speed measurements](BENCHMARKS.md#live-bf16-throughput)
used a source-built service with the combined checkpoint and a separate
aligned copy of its BF16 table. The copy is optional. With all rows
resident, requests read that table from RAM. Cold starts and partial
caches depend on storage. The service enabled prompt staging with `engram_io = "stream"`,
`engram_read_depth = 1024`, `engram_stage = true` and
`engram_prefetch = true`. These top-level options keep the partial
reader available when compression is disabled. The compressed path
skips disk prefetch. Staging requires CUDA peers and Tensor Core
prefill. Keep the example's smaller budget on hosts without enough RAM.

To reproduce the rest of the tested profile, edit these existing
`[server]` values in the example. Leave `direct_top`, `shard_hot`
and `pool_only` off. Set `prefix_cache = true` only when it is safe
to share prefixes between clients that omit the salt.

~~~toml
effort = "xhigh"
vision = true
long_kv = true
prepare_prefill = true
group_verify = true
group_decode = true
presence_top = true
draft_vocab = "adaptive"
batch_pair = false
shard_draft = true
stripe_mix = true
scan_index = true
batch_select = true
~~~

For the combined checkpoint alone, a complete loopback configuration
for the same compute and cache settings is below. Use it only when the
memory and GPU checks above pass. Run it with
`scripts/guarded.sh build/sm86/cordite serve --config local-bf16.toml --warm`.
The measured server allowed unsalted reuse. This example disables it
and the benchmark explicitly bypasses it in either case.

~~~toml
model = "data/combined"
engram_format = "bf16"
cache_mib = 27136
engram_io = "stream"
engram_read_depth = 1024
engram_stage = true
engram_prefetch = true

[server]
bind = "127.0.0.1"
port = 5000
slots = 8
effort = "xhigh"
vision = true
long_kv = true
prefix_cache = false
tensor_core = true
hot_mib = 0
prepare_prefill = true
group_verify = true
group_decode = true
presence_top = true
draft_vocab = "adaptive"
batch_pair = false
shard_draft = true
stripe_mix = true
scan_index = true
batch_select = true
~~~

Check the running profile before [timing requests](RELEASE_CHECKS.md#live-speed-checks).
The headline [concurrent run](BENCHMARKS.md#eight-clients-on-the-live-bf16-service)
requires eight active slots. Confirm `max_running_requests = 8` on
`/server_info`. The separate waiting queue does not add compute capacity.
See [state memory per slot](ARCHITECTURE.md#queueing-and-reuse).

| `/server_info` | Warm BF16 result on the measured pair |
|---|---|
| `engram_format`, `engram_compressed_bytes` | `bf16`, 28,215,158,784 |
| `engram_host_capacity_rows` | 160,003,584 |
| `engram_capacity_mib`, `engram_hot_mib`, `engram_device_rows` | 154 MiB available per card, 0 allocated for hot rows, 0 device rows |
| `draft_vocab` | `adaptive` |
| `tensor_prefill_rows`, `kv_storage` | 8,192 and `bf16` in the short tier |
| `max_running_requests`, `context_length`, `supports_vision` | 8, 1,048,576, `true` |

Reduced draft heads add two graphs per active KV layout. With NVLink
and spare space Cordite can copy 256.25 MiB of rows to GPU 1 to balance
projection work. It can also use local rows without that copy. Only
the balanced path has been timed. Use `draft_vocab = "full"` to skip
the graphs and the copy. A request override changes coverage only.

The planner can select a smaller cache or two slots when memory is
tight. In particular, a 32 GiB machine running other applications
may have too little available RAM for compression at launch.

## Measured FP8 profile

This is the execution configuration for the [December 29 FP8 sweep](BENCHMARKS.md#context-and-speculative-decode). It targets
two 24 GiB RTX 3090s with NVLink, 32 GiB of host RAM and the guarded
limits above. Start with the [small-cache example](../example.toml)
on other machines. The full profile can leave less than 0.5 GiB free
on one card. Display workloads and other allocations can exhaust that
margin.

The profile below explicitly selects full drafts and disables GPU
presence and grouping at widths four to seven to reproduce the earlier
settings. These choices differ from the current defaults.

The following is a complete configuration. Save it as a separate
`local-fp8.toml` in the project root. Replace the model directory
with your own path. Network access stays on loopback and automatic
prefix reuse stays disabled. The measured requests explicitly bypassed
prefix reuse. The host budget is the tested upper bound. A 19,532 MiB
budget holds the same number of FP8 rows.

~~~toml
model = "data/qat"
engram_format = "fp8"
cache_mib = 27136

[server]
bind = "127.0.0.1"
port = 5000
name = "qwen4-35b-a3b"
accept_any_model_name = true
require_key = false
prefix_cache = false
effort = "xhigh"
slots = 8
vision = true
long_kv = true
tensor_core = true
hot_mib = "device"
shard_hot = false
pool_only = true
prepare_prefill = true
shard_draft = true
group_verify = true
group_decode = false
presence_top = false
draft_vocab = "full"
batch_pair = false
stripe_mix = true
scan_index = true
batch_select = true
direct_top = false
remote_images = false
search = false
~~~

For a foreground trial, first confirm that both GPUs are idle, the
service is stopped and the account can pin the host table. The
[validation launcher](../scripts/guarded.sh) requires cgroup v2,
a systemd user manager and permission to set its memory limits.

~~~sh
build/sm86/cordite inspect --config local-fp8.toml
scripts/guarded.sh build/sm86/cordite serve --config local-fp8.toml --warm
~~~

Use the [first request](../README.md#start-a-server) as a smoke test.
On this configuration check the following fields in `/server_info`
after warmup and before starting a comparison.

| Field | Expected on the measured pair |
|---|---|
| `engram_format` and `engram_host_capacity_rows` | `fp8` and 160,003,584 |
| `engram_device_rows` | 2,955,072 across the pair |
| `engram_hot_mib` and `engram_hot_extra_mib` | 186 per GPU and `[0, 0]` |
| `kv_storage` and `context_length` | `bf16` at idle and 1,048,576 shared positions available |
| `tensor_prefill_rows` | 8,192 at idle |
| `max_running_requests` and `supports_vision` | 8 and `true` |

A zero device row count means the mapped path is inactive. Check
NVLink, locked-memory limits, full warmup and the selected engram
format. The engine can fall back to ordinary host lookup. The
[execution settings](SERVING.md#optional-execution-settings) explain
the trade-off between prepared prefill matrices and spare GPU rows.
Long-context execution releases the short-context row cache.

For a persistent service, copy your chosen settings into the file
named by `ExecStart` and use absolute model paths. The supplied unit
reads `local.toml`. Stop the foreground trial before starting it.

## Prepare a system service

The [system unit](../deploy/cordite.service) assumes a dedicated
unprivileged account named `cordite` and a built checkout at
`/opt/cordite`. Set `User`, `WorkingDirectory` and
`RequiresMountsFor` to match your installation. Include all required absolute
checkpoint directories in `RequiresMountsFor` for separate mounts.
The service user needs read access to the binaries, config, models and
NVIDIA devices. Test these permissions before the migration. Keep the
project and config writable only by trusted administrators.

Use a private `local.toml` as described in [checkpoint setup](../README.md#checkpoints).
The unit warms the configured CPU row payload on every start. For the earlier
[BF16 concurrency tests](BENCHMARKS.md#eight-streams-compared-with-sglang) use `cache_mib = 24576`
above the server table and these fields **inside** the existing table.

~~~toml
slots = 8
vision = true
long_kv = true
tensor_core = true
hot_mib = 0
shard_hot = false
~~~

The public example uses direct answers and accepts any model name.
When upgrading, set `accept_any_model_name = false` under `[server]`
to keep strict matching against `name` and `aliases`. Review `effort`
before migrating clients. Remove
the old `default_max_tokens` key. An omitted limit lets the model use
the remaining context. A client can still set an explicit ceiling.
With long KV enabled, aggregate demand can switch even short requests
to E5M2 until idle. Review [queue and precision behavior](SERVING.md#scheduling-kv-and-prompt-reuse).
Existing SGLang caches, settings and request IDs do not transfer.
[Compare supported fields and protocols](SERVING.md#routes). For a trusted installation,
[automatic prefix reuse](SERVING.md#automatic-prefix-caching) can be
enabled with `prefix_cache = true`. The public default requires
a nonempty salt for prompt reuse.

For authenticated deployments create a root-only mode 0600
`/etc/cordite.env` containing a `CORDITE_API_KEY` assignment and
enable `require_key` in the private TOML file. For optional search
provide a `BRAVE_SEARCH_KEY_FILE` path to a credential readable by the
service user and enable `search`. Never put keys in unit files, process
arguments or a repository. The examples below assume private loopback
access without authentication. For an authenticated instance use your
private curl configuration.

### Migrating an earlier native checkout

The standalone build uses `build/sm86/cordite`, `cordite.service`,
`cordite.timer`, `CORDITE_API_KEY` and the `cordite_` metrics prefix.
Model IDs and HTTP routes stay the same. If an older native unit runs
on this host, keep it and its configuration intact for rollback.
Set `Environment=CORDITE_PREVIOUS_UNIT=previous.service` in the new unit
with the actual previous unit name. The startup guard then refuses to
load while that unit is active or restarting.
Set up authentication again in the new environment file before exposing
the server. Migrate dashboard queries. Drain clients and stop the prior
unit and any restart timer before starting Cordite. Disable its boot
activation when making the switch permanent. Never run both together.

## Cutover and rollback

Verify the edited file locally. Perform the cutover in a drained window.
Skip the SGLang commands on hosts without that unit. The native unit does
not stop another server or claim its port on its behalf.

~~~sh
systemd-analyze verify deploy/cordite.service
sudo cp deploy/cordite.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl stop sglang.service
sudo systemctl start cordite.service
systemctl show cordite.service -p ActiveState -p MainPID -p MemoryHigh -p MemoryMax -p MemorySwapMax
curl -fsS http://127.0.0.1:5000/health
curl -fsS http://127.0.0.1:5000/v1/models
curl -fsS http://127.0.0.1:5000/server_info
~~~

Type=notify waits for loading, warmup, scheduler creation and the HTTP
listener. Some graph captures still occur on first use. Cold storage
can take minutes. Startup has a 15-minute deadline. Verify the served
name, slot count, vision, context and Tensor Core width. Run the
[chat probe](../README.md#start-a-server) and exercise representative
clients before making the change persistent.

~~~sh
sudo systemctl disable sglang.service
sudo systemctl enable cordite.service
~~~

To roll back, drain requests and run the first two commands below.
Only resume SGLang once the native service has stopped and no GPU
process remains. Restore the prior enablement state if it differed.

~~~sh
# If you installed the optional boot timer, first disable it.
# sudo systemctl disable --now cordite.timer
sudo systemctl disable --now cordite.service
nvidia-smi --query-compute-apps=pid --format=csv,noheader
sudo systemctl enable --now sglang.service
~~~

## Background startup

For a manual start that returns immediately, use
`sudo systemctl start --no-block cordite.service`. Check readiness with
`curl -fsS http://127.0.0.1:5000/health`. The default start waits until
the service reports readiness or fails.

To return early on every start, change the installed unit to `Type=exec`,
remove `NotifyAccess=main` and run `sudo systemctl daemon-reload`. This
takes effect on the next start. The unit becomes active when the launcher
starts. GPU checks, loading and warmup can still fail. Poll `/health`
before routing traffic and check the journal for startup errors. Mount
and network dependencies can still delay launch. Use `--no-block` to
return as soon as systemd queues the job.

With the default notify unit enabled directly, the multi-user target waits for the server.
To let boot continue independently, use the optional [timer](../deploy/cordite.timer).
Run these commands from the project root after installing the service.
They leave a running instance alone and change the next boot.

~~~sh
sudo cp deploy/cordite.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable cordite.timer
sudo systemctl disable cordite.service
~~~

The timer queues one start ten seconds after boot, or as soon as the
timer starts if that time has passed. The service still waits for mounts
and network readiness. Clients may need to retry until the API is ready.
Keep SGLang disabled. To restore direct boot ordering, disable the timer
with `sudo systemctl disable --now cordite.timer` and enable
`cordite.service`. Before rolling back to SGLang, disable the timer too.

## Monitoring

Follow `journalctl -fu cordite.service` for startup messages, engram warmup
progress in 10% increments for caches of at least 1 GiB and aggregate
[throughput summaries](SERVING.md#live-metrics) while serving.
Use `/metrics` for counters and `/health` for readiness. For the
[26.5 GiB pressure test](BENCHMARKS.md#shared-context-under-load)
the sampled non-file footprint came within 266 MiB of the soft
threshold. Watch `memory.events` and reduce `cache_mib` to 24576
if sustained reclaim affects latency. Larger simultaneous uploads or
long buffered responses can have different peaks.

## Diagnosing startup

The [idle check](../scripts/idle.sh) shares a checkout lock with
`scripts/guarded.sh`. It refuses startup with exit 75 when it cannot
verify the memory controls or idle state. SGLang must be inactive or
failed with PID zero. The compute process list must be empty.
The check cannot prevent an independent program from starting later.
Leave the previous unit disabled while operating the replacement.

The unit allows three starts in a 15-minute interval. Repeated failed
starts can exhaust that allowance. Check the running process, unit
configuration and executable separately. Replacing the file on disk
does not update a running server. A restart clears prompt snapshots
and repeats warmup.

The unit retries unexpected failures, including scheduler termination.
Exit 75 suppresses retries. After repeated failures, inspect
`systemctl status cordite.service` and
`journalctl -u cordite.service -b -n 40` locally. Check mounts,
permissions, the bind address and memory limits. Lower the RAM payload
if the allocator refuses the budget. Once resolved, use
`sudo systemctl reset-failed cordite.service` and start it again.
Remove sensitive details before sharing any diagnostics.
