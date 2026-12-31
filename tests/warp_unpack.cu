// Isolated lossless BF16 lookup microbenchmark. No inference or network access.
// CUDA allocations live for this single invocation. Mapped tests require UVA.
#include "engram_pack.hpp"
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <iostream>
#include <fstream>
#include <random>
#include <string_view>

using namespace cordite;
using namespace cordite::engram_pack;
namespace {
#include "pack_gpu.cuh"

constexpr unsigned count = 1 << 17;
struct FormatRows {
    std::vector<Packed> old, split;
    // Reserving the full array bounds the worst case even when every row spills.
    std::vector<Bytes> extra;
    std::vector<Row> raw;
    unsigned literals = 0, spills = 0;
    Codec codec;

    explicit FormatRows(const std::vector<Row> &rows) : old(rows.size()), split(rows.size()), extra(rows.size()) {
        for (size_t j = 0; j < rows.size(); ++j) {
            auto &out = split[j];
            if (!codec.encode(rows[j], old[j])) {
                uint32_t index = raw.size();
                raw.push_back(rows[j]);
                old[j][0] = old[j][1] = 255;
                std::memcpy(old[j].data() + 2, &index, 4);
                std::memcpy(out.data(), &index, 4);
                extra[j] = 128;
                continue;
            }
            // First 32 bytes: four 2-bit tags per lane. Next 16 bytes:
            // unary delimiters from the low end, literal bytes from the high end.
            // The side byte holds bits 128..134 and a raw flag. At most seven
            // 18-bit escapes fit the original stream, so adding one delimiter
            // for each escape can never force another raw row.
            unsigned length = 0;
            for (auto x : rows[j]) {
                unsigned len = codec.codes[(x >> 7) & 255].length;
                length += len - 2 + (len == 20);
            }
            bool spill = length > 128;
            spills += spill;
            unsigned used = 0, end = spill ? 135 : 128;
            auto set = [&](unsigned bit) {
                if (bit >= 135)
                    throw std::runtime_error("Invalid suffix position");
                (bit < 128 ? out[32 + bit / 8] : extra[j]) |= 1u << (bit % 8);
            };
            for (int i = 0; i < words; ++i) {
                unsigned e = (rows[j][i] >> 7) & 255;
                auto c = codec.codes[e];
                out[i / 4] |= (c.bits & 3) << (2 * (i % 4));
                if (c.length == 2)
                    continue;
                bool literal = c.length == 20;
                used += literal ? 11 : c.length - 2;
                if (literal) {
                    ++literals;
                    end -= 8;
                    for (int b = 0; b < 8; ++b)
                        if (e & (1 << b))
                            set(end + b);
                }
                if (used > end || used > 128)
                    throw std::runtime_error("Invalid split row");
                set(used - 1);
            }
            // A nonempty suffix begins with a delimiter in its first
            // eleven bits. Empty suffixes use a dummy delimiter, so an
            // all-zero prefix identifies a raw exception without a side read.
            if (!used)
                set(0);
            std::copy_n(old[j].data() + 48, 128, out.data() + 48);
        }
    }
};

struct Step {
    int token, previous, older, pad;
};
struct Work {
    Step step;
    alignas(128) uint32_t ple[16][64];
};
static_assert(sizeof(Work) == 4224);

template <bool hashed, bool plain, bool fast = false>
__global__ void unpack(Lookup d, const Bytes *extra, Work *w, Work *peer) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned token = hashed ? blockIdx.x : blockIdx.x / 2;
    unsigned head = warp + (hashed ? d.rank : blockIdx.x % 2) * 8;
    unsigned id = token * 16 + head;
    if constexpr (hashed)
        id = lookup_id<fast>(d, w[token], head, lane);
    ushort4 value;
    if constexpr (plain)
        value = reinterpret_cast<const ushort4 *>(d.mapped)[id * 32 + lane];
    else
        value = decode_row(id, d.mapped, extra, reinterpret_cast<const ushort4 *>(d.raw), lane);
    reinterpret_cast<ushort4 *>(w[token].ple)[head * 32 + lane] = value;
    if constexpr (hashed)
        reinterpret_cast<ushort4 *>(peer[token].ple)[head * 32 + lane] = value;
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
template <class T>
T *upload(const T *data, size_t size, bool host = false) {
    T *out;
    if (host) {
        T *p;
        check(cudaHostAlloc(&p, size, cudaHostAllocMapped));
        std::memcpy(p, data, size);
        check(cudaHostGetDevicePointer(&out, p, 0));
    } else {
        check(cudaMalloc(&out, size));
        check(cudaMemcpy(out, data, size, cudaMemcpyHostToDevice));
    }
    return out;
}
template <class T>
T *upload(const std::vector<T> &src, bool host = false) {
    return upload(src.data(), src.size() * sizeof(T), host);
}

std::vector<Row> sample(const Catalog &catalog) {
    constexpr int per = count / (4 * 128);
    std::vector<Row> r(count);
    for (int i = 0; i < 128; ++i) {
        std::string key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                          std::to_string(i) + ".weight";
        auto &t = catalog.get(key, "BF16", {1250028, words});
        for (int j = 0; j < 4; ++j) {
            int start = (2 * j + 1) * (1250028 / 8) - per / 2;
            t.file->read(t.offset + start * sizeof(Row), r.data() + (4 * i + j) * per, per * sizeof(Row));
        }
    }
    return r;
}
std::vector<Row> stress() {
    std::vector<Row> r(count);
    std::mt19937 rng(721);
    for (unsigned j = 0; j < count; ++j) {
        auto &row = r[j];
        row.fill(124 << 7);
        if (j < 65536) {
            row[(j * 31) % 128] = j;
        } else {
            for (unsigned i = 0; i < 128; ++i) {
                unsigned e = frequent[rng() % (j % 3 == 0 ? 5 : 3)];
                row[i] = (rng() & 0x807f) | (e << 7);
            }
            for (unsigned i = 0; i < j % 9; ++i)
                row[(j / 9 + i) % 128] = 0xff80 | (rng() & 127);
            if (j % 17 == 0) {
                row.fill(122 << 7);
                if (j & 1)
                    row.fill(0xffff);
            }
        }
    }
    return r;
}
// Force length transitions around the original 128-bit suffix budget.
// The first seven literals can each require one additional delimiter.
// Rotate the start through all 128 positions, including the warp boundary.
std::vector<Row> boundaries(unsigned seed) {
    std::vector<Row> rows(count);
    std::mt19937 rng(seed);
    for (unsigned j = 0; j < count; ++j) {
        auto &r = rows[j];
        for (auto &v : r)
            v = (rng() & 0x807f) | (frequent[rng() % 3] << 7);
        unsigned literals = (j >> 5) & 7;
        unsigned bits = std::max(18 * literals, 112 + (j & 31));
        unsigned left = bits - 18 * literals;
        unsigned pos = (j >> 8) & 127;
        auto put = [&](unsigned e) {
            auto &v = r[pos++ % words];
            v = (v & 0x807f) | (e << 7);
        };
        auto literal = [&]() {
            unsigned e = rng() % 243;
            put(e < 114 ? e : e + 13);
        };
        unsigned n = words - literals;
        if (j & 32768)
            for (unsigned i = 0; i < literals; ++i)
                literal();
        while (left) {
            unsigned lo = left > (n - 1) * 10 ? left - (n - 1) * 10 : 1;
            unsigned len = lo + rng() % (std::min(left, 10u) - lo + 1);
            put(frequent[2 + len]);
            left -= len;
            --n;
        }
        if (!(j & 32768))
            for (unsigned i = 0; i < literals; ++i)
                literal();
    }
    return rows;
}

void gate(bool managed) {
    if (managed) {
        std::cout << "ready" << std::endl;
        std::string line;
        require(std::getline(std::cin, line) && line == "go", "Cancelled by controller");
    }
}
#include "warp_trace.cuh"
#include "warp_encode.cuh"
} // namespace

int main(int argc, char **argv) try {
    bool grouped = argc >= 2 && std::string_view(argv[1]) == "--trace-grouped";
    if (grouped || (argc >= 2 && std::string_view(argv[1]) == "--trace")) {
        require(argc == 4 || (argc == 5 && std::string_view(argv[4]) == "--gate"),
                "Expected --trace or --trace-grouped, BF16_DIRECTORY TOKEN_FILE [--gate]");
        return trace_test(argv[2], argv[3], argc == 5, grouped);
    }
    require(argc == 3 || (argc == 4 && std::string_view(argv[3]) == "--gate"),
            "Expected BF16_DIRECTORY, --limits=SEED or --stress, then device, mapped or encode, optional --gate");
    bool managed = argc == 4;
    bool host = std::string_view(argv[2]) == "mapped";
    bool encode = std::string_view(argv[2]) == "encode";
    require(encode || host || std::string_view(argv[2]) == "device", "Unknown source");
    std::string_view source(argv[1]);
    bool edges = source.starts_with("--limits=");
    bool synthetic = source == "--stress" || edges;
    gate(managed);
    auto rows = edges ? boundaries(std::stoul(std::string(source.substr(9)))) :
                synthetic ? stress() : sample(Catalog(argv[1]));
    FormatRows packed(rows);
    if (encode) {
        gate(managed);
        return test_encode(rows, packed, synthetic, managed);
    }
    constexpr unsigned tokens = count / 16;
    Hash hash{};
    hash.factors = {357239483241ull, 342748609583ull, 2193754137ull};
    if (!synthetic) {
        Catalog catalog(argv[1]);
        auto &t = catalog.get("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "I64", {3});
        t.file->read(t.offset, hash.factors.data(), sizeof(hash.factors));
    }
    for (unsigned i = 0; i < 16; ++i) {
        hash.offsets[i] = tokens * i;
        hash.sizes[i] = tokens - (synthetic ? i * 13 : 1);
    }
    std::mt19937 rng(42);
    std::vector<Step> steps(tokens);
    int previous = eos, older = eos;
    for (auto &s : steps) {
        s = {int(rng() % vocab), previous, older, 0};
        older = previous;
        previous = rng() % 29 == 0 ? eos : s.token;
    }
    gate(managed);
    check(cudaSetDevice(0));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    require(free >= (768u << 20), "Insufficient free GPU memory");
    std::cout << "source " << argv[2] << " rows " << rows.size() << " overflow " << packed.raw.size()
              << " literals " << packed.literals << " spills " << packed.spills << " free_MiB " << (free >> 20) << std::endl;
    auto *plain = reinterpret_cast<ushort4 *>(upload(rows, host));
    auto *original = reinterpret_cast<uint32_t *>(upload(packed.old, host));
    auto *compact = reinterpret_cast<uint32_t *>(upload(packed.split, host));
    auto *extra = upload(packed.extra, host);
    auto *raw = packed.raw.empty() ? nullptr : reinterpret_cast<ushort4 *>(upload(packed.raw));

    Work *space;
    check(cudaMalloc(&space, count / 16 * sizeof(Work)));
    Work *peer;
    check(cudaMalloc(&peer, tokens * sizeof(Work)));
    check(cudaMemcpy2D(space, sizeof(Work), steps.data(), sizeof(Step), sizeof(Step), tokens, cudaMemcpyHostToDevice));
    Lookup d{};
    d.lut = reinterpret_cast<unsigned long long *>(upload(packed.codec.table.data(), sizeof(packed.codec.table)));
    d.raw = reinterpret_cast<uint32_t *>(raw);
    int least, greatest;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t stream;
    check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    d.configure(hash);
    std::vector<Row> out(count);
    int modes = host ? 11 : 8;
    uint32_t *staging = nullptr;
    if (host)
        check(cudaMalloc(&staging, count * sizeof(Row)));
    // 0..2 read 16 contiguous rows per token. 3..7 time the eight heads
    // owned by one rank with a second local store standing in for P2P.
    // 8..10 include a staged upload from the pinned source.
    auto launch = [&](int m, unsigned n) {
        unsigned blocks = n / 8;
        d.mapped = m % 3 == 0 ? original : m % 3 == 1 ? compact : reinterpret_cast<uint32_t *>(plain);
        if (m == 6 || m == 7)
            d.mapped = m == 6 ? compact : reinterpret_cast<uint32_t *>(plain);
        if (m >= 8) {
            if (m == 10) {
                check(cudaMemcpy2DAsync(space->ple, sizeof(Work), plain, 4096, 4096, n / 16, cudaMemcpyHostToDevice, stream));
                return;
            }
            check(cudaMemcpyAsync(staging, m == 8 ? original : compact, n * sizeof(Packed), cudaMemcpyHostToDevice, stream));
            d.mapped = staging;
        }
        switch (m) {
        case 8: expand_pack<Work, false, false><<<blocks, 256, 0, stream>>>(d, staging, space, peer); break;
        case 9: unpack<false, false><<<blocks, 256, 0, stream>>>(d, extra, space, peer); break;
        case 0: expand_pack<Work, false, false><<<blocks, 256, 0, stream>>>(d, original, space, peer); break;
        case 1: unpack<false, false><<<blocks, 256, 0, stream>>>(d, extra, space, peer); break;
        case 2: unpack<false, true><<<blocks, 256, 0, stream>>>(d, extra, space, peer); break;
        case 3: expand_pack<Work, true, false><<<blocks / 2, 256, 0, stream>>>(d, nullptr, space, peer); break;
        case 4: unpack<true, false><<<blocks / 2, 256, 0, stream>>>(d, extra, space, peer); break;
        case 6: unpack<true, false, true><<<blocks / 2, 256, 0, stream>>>(d, extra, space, peer); break;
        case 7: unpack<true, true, true><<<blocks / 2, 256, 0, stream>>>(d, extra, space, peer); break;
        case 5: unpack<true, true><<<blocks / 2, 256, 0, stream>>>(d, extra, space, peer); break;
        }
    };
    for (int m = 0; m < modes; ++m) {
        gate(managed);
        check(cudaMemset2DAsync(space->ple, sizeof(Work), 0xa5, 4096, tokens, stream));
        check(cudaMemsetAsync(peer, 0xa5, tokens * sizeof(Work), stream));
        for (d.rank = 0; d.rank < (m >= 3 && m < 8 ? 2 : 1); ++d.rank)
            launch(m, count);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        for (int side = 0; side < (m >= 3 && m < 8 ? 2 : 1); ++side) {
            check(cudaMemcpy2D(out.data(), 4096, (side ? peer : space)->ple, sizeof(Work),
                               4096, tokens, cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < tokens; ++i) {
                auto s = steps[i];
                auto ids = hash(s.token, s.previous, s.older);
                for (unsigned h = 0; h < 16; ++h) {
                    unsigned id = m >= 3 && m < 8 ? ids[h] : i * 16 + h;
                    if (out[i * 16 + h] != rows[id])
                        throw std::runtime_error("Incorrect BF16 row in mode " + std::to_string(m));
                }
            }
        }
        std::cout << "exact " << m << " " << count << std::endl;
    }
    d.rank = 1;
    if (!synthetic) {
        for (unsigned n : {16u, 80u, 32768u, count}) {
            unsigned reps = n < 100 ? 24 : 1;
            std::vector<cudaGraphExec_t> exec(modes);
            for (int m = 0; m < modes; ++m) {
                gate(managed);
                cudaGraph_t graph;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                for (unsigned r = 0; r < reps; ++r)
                    launch(m, n);
                check(cudaStreamEndCapture(stream, &graph));
                check(cudaGraphInstantiate(&exec[m], graph, 0));
                check(cudaGraphDestroy(graph));
                check(cudaGraphLaunch(exec[m], stream));
                check(cudaStreamSynchronize(stream));
            }
            for (int run = 0; run < 13; ++run) {
                gate(managed);
                for (int j = 0; j < modes; ++j) {
                    int m = (run + (run % 2 ? modes - j : j)) % modes;
                    check(cudaEventRecord(start, stream));
                    check(cudaGraphLaunch(exec[m], stream));
                    check(cudaEventRecord(end, stream));
                    check(cudaEventSynchronize(end));
                    float ms = 0;
                    check(cudaEventElapsedTime(&ms, start, end));
                    std::cout << "us " << m << " " << n << " " << run << " " << 1000 * ms / reps << '\n';
                }
            }
            for (auto e : exec)
                check(cudaGraphExecDestroy(e));
        }
    }
    check(cudaMemGetInfo(&free, &total));
    std::cout << "complete free_MiB " << (free >> 20) << std::endl;
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
