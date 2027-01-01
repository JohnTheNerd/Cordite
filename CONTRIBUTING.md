# Contributing to Cordite

Documentation, packaging and core CPU checks need no GPU. For tests
that start an inference process, reserve an idle GPU pair. The
[live checks](docs/RELEASE_CHECKS.md#accuracy-checks-on-a-running-service)
send requests to an existing server and can affect other callers.

Start with the [build requirements](README.md#build) and the
[architecture](docs/ARCHITECTURE.md). The CPU preset can run the core unit
tests without a model or CUDA. Use Python 3.11+ with NumPy and Pillow.
The API suite provides a temporary byte vocabulary. The standalone
protocol driver needs a configured tokenizer. All commands run from the
repository root.

~~~sh
cmake --preset cpu
cmake --build --preset cpu -j 3
ctest --preset cpu --output-on-failure
python3 tests/api_contracts.py build/cpu/check_protocol --strict
python3 tests/release_unit.py
python3 tests/stitch_engrams.py
python3 tests/engram_profile.py
python3 scripts/benchmark_summary.py --check
# With local.toml and the tokenizer available
build/cpu/check_protocol local.toml
~~~

For a GPU change, build the sm86 preset and run the relevant
[release checks](docs/RELEASE_CHECKS.md). Include a small regression test
and the exact workload, GPU topology, cache payloads, KV tier and compiler
versions. Report first-use and steady-state timings separately. Include
failed checks, sampled free memory and any change to arithmetic, residency,
routing, sampling or supported context. A short synthetic prompt alone
cannot establish an application speedup.

Keep the formatting in `.clang-format`. Some CUDA headers are included
within namespaces, so preserve include order. Keep changes focused.
Use synthetic fixtures. Never add private prompts, model files, keys,
cache directories, local configs or machine-specific service files.
Preserve license notices and explain the origin of adapted code.

For a bug report include a minimal synthetic input, expected behavior,
observed behavior and exact command with credentials and local paths
removed. For a serving issue include route, streaming mode, concurrency,
token budget, cache-hit count and whether vision or tools were involved.
See [security reporting](SECURITY.md) before sharing logs.

## Reporting measurements

For new results include the command, sample size, stop policy, seed,
thinking mode, engram format, MTP settings and timing boundaries.
Record draft coverage, rejection mode, GPU presence, grouping and the
number of ready streams. Include the projection layout and actual
draft counters when comparing MTP policies. Compare seeded runs in
isolation and separate sampling changes from fixed-history checks.
State whether rates are medians or pooled across requests. Identify
subsets and reruns, and keep controls separate from tuned builds.
Keep [live measurements](docs/RELEASE_CHECKS.md#live-speed-checks) separate
from offline kernel timings. Label peaks, report all repetitions and state
whether outputs reached an answer. Save only public aggregates. Running `python3 scripts/benchmark_summary.py`
prints the headline tables from [the data](docs/3090-nvlink.json).
The CPU workflow checks them against the published Markdown.

## Source distribution

Follow the [packaging guide](docs/PACKAGING.md). Update the allowlist in `scripts/source.sh` whenever adding a public
file. Build the archive from the project root. Inspect the file list and
test an extracted copy before publishing. Only the allowlisted sources
belong in a new public repository. Keep [third-party notices](THIRD_PARTY.md)
and [the license](LICENSE) with the source.
