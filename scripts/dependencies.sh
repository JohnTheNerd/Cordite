#!/usr/bin/env bash
# Ubuntu 24.04 amd64. Extract private build inputs without installing system packages.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/debs deps
(
  cd build/debs
  apt-get download libboost1.83-dev=1.83.0-2.1ubuntu3.3 libvalijson-dev=1.0+repack-3 nlohmann-json3-dev=3.11.3-1 libtomlplusplus-dev=3.4.0+ds-0.2build1 libpcre2-dev=10.42-4ubuntu2.2
)
for package in build/debs/{libboost1.83-dev_1.83.0-2.1ubuntu3.3_amd64,libpcre2-dev_10.42-4ubuntu2.2_amd64,libtomlplusplus-dev_3.4.0+ds-0.2build1_amd64,libvalijson-dev_1.0+repack-3_all,nlohmann-json3-dev_3.11.3-1_all}.deb; do
  dpkg-deb -x "$package" deps
done
