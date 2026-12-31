#!/usr/bin/env bash
# Build a small HTTP/TLS client and only the image codecs used by Cordite.
set -euo pipefail
root=${1:-build/static}
mkdir -p "$root"
cd "$root"
prefix="$PWD/prefix"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
source_archive() {
    local url=$1 hash=$2 name=${1##*/}
    if [[ ! -e $name ]]; then
        curl --fail --show-error --location --proto '=https' --retry 3 "$url" -o "$name.part"
        mv "$name.part" "$name"
    fi
    echo "$hash  $name" | sha256sum --check -
    tar -xf "$name"
}
source_archive https://curl.se/download/curl-8.24.0.tar.xz fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174
source_archive https://ffmpeg.org/releases/ffmpeg-6.1.7.tar.xz bda602e66efa78163a8c6d3280b984f75e680d6fe4d521761fa8d72c816e2e08
cmake -S curl-8.24.0 -B curl-build -G Ninja -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON \
    -DBUILD_CURL_EXE=OFF -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_LIBCURL_DOCS=OFF \
    -DCURL_USE_OPENSSL=ON -DCURL_USE_LIBPSL=OFF -DCURL_USE_LIBSSH2=OFF \
    -DUSE_LIBIDN2=OFF -DUSE_NGHTTP2=OFF -DCURL_ZSTD=OFF -DCURL_BROTLI=OFF \
    -DCURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt -DCURL_CA_PATH=/etc/ssl/certs \
    -DCMAKE_INSTALL_LIBDIR=lib
cmake --build curl-build -j "$jobs"
cmake --install curl-build
mkdir -p ffmpeg-build
cd ffmpeg-build
../ffmpeg-6.1.7/configure --prefix=/ --disable-autodetect --disable-shared --enable-static \
    --disable-programs --disable-doc --disable-debug --disable-network --disable-everything \
    --disable-avdevice --disable-avformat --disable-avfilter --disable-swresample --disable-postproc \
    --enable-zlib --enable-decoder=png,mjpeg,webp
make -j "$jobs"
make DESTDIR="$prefix" install
