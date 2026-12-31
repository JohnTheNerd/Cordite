# Attribution and dependencies

The Unlicense covers original code. The synthetic prompt fixtures in
`scripts/baseline.py` come from the dual-3090 benchmark in the
SGLang fork. They retain [Apache 2.0](licenses/Apache-2.0.txt). The
timing loop, aggregation and command line were rewritten.

The tokenizer follows the Qwen4 pre-tokenization pattern and control-token
conventions supplied with the model. The model equations and compressed
tensor layout were checked against the Qwen4 SGLang implementation and
compressed-tensors. The checkpoint, tokenizer files and upstream Python
implementations are external inputs. Automatic serving downloads the
[pinned model files and licenses](src/hub_manifest.hpp) into the Hub cache.
It does not execute the repository's Python code. Review the checkpoint
terms before use or redistribution. Keep
model licenses separate from the engine license.

Source builds use nlohmann/json (MIT), [Valijson](https://github.com/tristanpenman/valijson)
(BSD-2-Clause), toml++ (MIT), PCRE2 (BSD-style),
NVIDIA CUDA, CUB from the CUDA toolkit and NVML. The validation scripts
use PyTorch and tiktoken independently of the executable. The source
archive contains no dependency tree. Preserve the dependency notices and
review NVIDIA redistribution terms before distributing a binary.

Optional asynchronous BF16 prefill links the system liburing library.
HTTP uses Boost.Beast and Asio (Boost Software License) and libcurl.
Image decoding and resizing dynamically link to the system FFmpeg
libraries in ordinary source builds. Their license depends on the distribution build. Vision
projection and wide prefill use cuBLAS. Tool framing and vision conventions follow
the Qwen4 checkpoint. Optional tests use Pillow, NumPy and safetensors.

## Standalone executable

The Linux release statically links CUDA runtime and cuBLAS under the
[NVIDIA CUDA agreement](https://docs.nvidia.com/cuda/eula/index.html),
libcurl under the curl license, OpenSSL under Apache 2.0, zlib under
its own license, and the libraries listed above. The FFmpeg build
uses its LGPL configuration without GPL or nonfree components.
The [relink archive](docs/PACKAGING.md#linux-sm86-release) includes
the FFmpeg and curl sources, license notices, Cordite objects and
instructions for replacing the libraries. Keep these materials available
with the executable. The NVIDIA driver and model are separate downloads.

## Evaluation inputs

The [benchmark report](docs/BENCHMARKS.md) and
[reproduction guide](docs/RELEASE_CHECKS.md) identify the external
checkpoints, implementations and datasets used in comparisons.
MMLU-Pro, BIG-Bench Hard, BFCL, ARC-Challenge and GSM8K inputs are
obtained separately. Review each source's terms before use or
redistribution. The release includes aggregate results and synthetic
test cases. Some optional checks read local Parquet files with PyArrow.
