# Packaging Cordite

## Linux SM86 release

The [release workflow](../.github/workflows/release.yml) builds the tip
of each push to `master` on a GitHub-hosted Ubuntu 24.04 x86-64 runner.
It publishes tag `sm86-<full commit SHA>` after its build and offline tests
pass. A manual workflow run produces test artifacts only. The build has
read-only repository access. Only the separate release job can write.
Hosted tests cover compilation, command parsing, download planning, the
API adapters and CPU tests. They cannot verify GPU inference. Windows is
untested and has no release job. The [live BF16 measurements](BENCHMARKS.md#live-bf16-throughput)
came from a source-built service. Benchmark the specific release on
your hardware before quoting rates for that executable.

| Asset | Purpose |
|---|---|
| `cordite-linux-x86_64-sm86` | The only file needed to [launch](../README.md#quick-start) |
| `SHA256SUMS` | Verify the downloads with `sha256sum --check --ignore-missing SHA256SUMS` |
| `Cordite.tar.gz` | Allowlisted source and documentation |
| `Cordite-relink.tar.gz` | License notices, object files and pinned curl and FFmpeg sources for relinking |

The executable statically links the application libraries, including
cuBLAS and the CUDA runtime. The host supplies glibc, its math library,
the ELF loader and NVIDIA driver libraries. A fully static glibc build
crashed when loading the NVIDIA driver in a local startup test.
The [packaging script](../scripts/standalone.sh) checks the ELF dependencies.
HTTPS uses the host's trusted CA certificates.

### Build the standalone executable

Use the [source toolchain](../README.md#build) with CUDA 13.1 including
the static cuBLAS and runtime libraries. Add the packages below. The
[dependency script](../scripts/static.sh) checks source archive digests
before building a static HTTP client and PNG, JPEG and WebP decoders.
Use a clean build directory when changing linkage.

~~~sh
sudo apt-get install liburing-dev libssl-dev zlib1g-dev nasm pkg-config curl
export CUDAToolkit_ROOT=/usr/local/cuda-13.1
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
scripts/static.sh
cmake --preset sm86 -DCORDITE_STATIC=ON
cmake --build --preset sm86 --target cordite unit check_compression check_automatic check_hub check_protocol -j 2
ctest --preset sm86 --output-on-failure
python3 tests/api_contracts.py build/sm86/check_protocol --strict
scripts/standalone.sh
~~~

To relink with a modified library, extract the relink archive into the
project root, replace the corresponding static archives in
`build/static/prefix/lib` after the dependency build and run the following
from the project root. Use the same CUDA and host toolchains.

~~~sh
g++ -static-libstdc++ -static-libgcc -o cordite-relinked Cordite-relink/main.cpp.o \
  -LCordite-relink -lruntime -ldevice -lruntime -l:libpcre2-8.a \
  -Lbuild/static/prefix/lib -l:libcurl.a -l:libavcodec.a -l:libswscale.a -l:libavutil.a \
  -l:libssl.a -l:libcrypto.a -l:libz.a -l:liburing.a -L"$CUDAToolkit_ROOT/lib64" \
  -lcublas_static -lcublasLt_static -lculibos -lcudart_static -lcudadevrt -ldl -lm -lrt -pthread
~~~

## Create a source release

Run from the repository root on Linux with GNU tar, gzip, Python 3.11+
and the [build dependencies](../README.md#build) installed. The release
test harness uses NumPy and Pillow.

~~~sh
python3 scripts/benchmark_summary.py --check
mkdir -p dist
scripts/source.sh > dist/Cordite.tar.gz
python3 scripts/check_release.py dist/Cordite.tar.gz
tar -tzf dist/Cordite.tar.gz
(cd dist && sha256sum Cordite.tar.gz > Cordite.tar.gz.sha256)
~~~

The [archive script](../scripts/source.sh) enumerates public files and
normalizes the owner, group, modes and timestamps. It reads the current
working tree, including edits to allowlisted files. The checker rejects
unexpected paths, missing local links, selected sensitive strings and
unsafe defaults. It also matches the Hub revision in the README and
CLI guide to the downloader, checks shell, Python and TOML example syntax
and verifies referenced test and utility scripts. It does not execute
those examples. Review the file list and contents yourself before
publication. A pattern check cannot detect every secret.

## Test an extracted copy

~~~sh
scratch=$(mktemp -d)
tar -xzf dist/Cordite.tar.gz -C "$scratch"
(
  cd "$scratch/Cordite"
  cmake --preset cpu
  cmake --build --preset cpu -j 2
  ctest --preset cpu --output-on-failure
  python3 tests/release_unit.py
  python3 tests/stitch_engrams.py
  python3 scripts/benchmark_summary.py --check
  scripts/source.sh > "$scratch/repacked.tar.gz"
)
cmp dist/Cordite.tar.gz "$scratch/repacked.tar.gz"
~~~

For changes to CUDA or serving, also run the
[GPU checks](RELEASE_CHECKS.md#scheduler-pressure-tests) in a separate,
authorized idle window. Keep checkpoints and private TOML files outside
the release. Preserve the [license](../LICENSE) and
[third-party notices](../THIRD_PARTY.md).

## Prepare Git

For a first import, initialize an empty repository in a clean extracted
directory. Review the staged contents before committing. Include the
dotfiles and both workflows. Review the release trigger before the first push.

~~~sh
git init -b master
mkdir -p dist
scripts/source.sh > dist/Cordite.tar.gz
git add -- .
git diff --cached --stat
git diff --cached --check
python3 scripts/check_release.py dist/Cordite.tar.gz --tracked
~~~

The tracked check compares file names with the Git index. It cannot
detect staged content that differs from the archive. Inspect
`git diff --cached` and check for unstaged edits with `git diff`. For subsequent
releases review `git status --short` and rebuild from the intended commit.
Keep the archive and checksum as release artifacts outside Git. Review
the [security guide](../SECURITY.md) before sharing logs or accepting
reports. Packaging performs no upload.
