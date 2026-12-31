#!/usr/bin/env bash
# Package one Linux executable and separate material for rebuilding and relinking.
set -euo pipefail
build=${1:-build/sm86}
deps=${2:-build/static}
out=${3:-dist}
cuda=${CUDAToolkit_ROOT:-/usr/local/cuda-13.1}
bin="$build/cordite"
file "$bin"
# All application libraries must be static. Keep the host glibc loader for CUDA.
needed=$(readelf -d "$bin" | sed -n 's/.*(NEEDED).*\[\(.*\)\].*/\1/p')
test -n "$needed"
for lib in $needed; do
    case "$lib" in
        libc.so.6|libm.so.6|ld-linux-x86-64.so.2) ;;
        *) echo "Unexpected shared library $lib" >&2; exit 1 ;;
    esac
done
"$bin" --help >/dev/null
mkdir -p "$out"
install -m755 "$bin" "$out/cordite-linux-x86_64-sm86"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
rel="$scratch/Cordite-relink"
mkdir -p "$rel/notices"
cp LICENSE THIRD_PARTY.md docs/PACKAGING.md "$rel/"
cp -r licenses "$rel/"
cp "$build"/{libruntime.a,libdevice.a,CMakeFiles/cordite.dir/src/main.cpp.o} "$rel/"
cp "$deps"/{curl-8.24.0,ffmpeg-6.1.7}.tar.xz "$rel/"
cp "$deps/curl-8.24.0/COPYING" "$rel/notices/curl.txt"
cp "$deps/ffmpeg-6.1.7/COPYING.LGPLv2.1" "$rel/notices/FFmpeg.txt"
cp /usr/share/common-licenses/{LGPL-2.1,GPL-2} "$rel/notices/"
license="$cuda/EULA.txt"
if [[ ! -s $license ]]; then license=/usr/share/doc/cuda-cudart-13-1/copyright; fi
cp "$license" "$rel/notices/CUDA.txt"
for pkg in libc6 libstdc++6 libssl-dev zlib1g-dev libpcre2-dev liburing-dev libboost1.83-dev \
           libvalijson-dev libtomlplusplus-dev nlohmann-json3-dev; do
    for base in /usr deps/usr "${URING_PREFIX:-/usr}"; do
        if [[ -s $base/share/doc/$pkg/copyright ]]; then
            cp "$base/share/doc/$pkg/copyright" "$rel/notices/$pkg.txt"
            break
        fi
    done
    test -s "$rel/notices/$pkg.txt" || { echo "Missing notice for $pkg" >&2; exit 1; }
done
tar --owner=0 --group=0 --numeric-owner --mtime=@0 -czf "$out/Cordite-relink.tar.gz" -C "$scratch" Cordite-relink
