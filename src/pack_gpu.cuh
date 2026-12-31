// Offline only. Included by gpu.cu inside namespace cordite.
constexpr size_t packed_stride = sizeof(engram_pack::Packed);
static_assert(packed_stride == 176 && sizeof(engram_pack::Entry) == 8);
struct PackDevice {
    const uint32_t *mapped = nullptr, *raw = nullptr;
    uint32_t *transfer = nullptr, *tags = nullptr;
    ushort4 *expanded = nullptr;
    unsigned long long *counts = nullptr;
    const unsigned long long *lut = nullptr;
    unsigned slots = 0;
    int rank = 0;
    uint64_t factor[3], size[16], offset[16];
    const engram_pack::Store *source = nullptr; // Used only by the host gather.

    void gather(void *dest, const uint32_t *ids) const {
        auto p = static_cast<unsigned char *>(dest);
        for (int i = 0; i < 16; ++i) {
            if (ids[i] >= source->count)
                throw std::out_of_range("Invalid compressed gather ID");
            std::memcpy(p + i * packed_stride, source->packed[ids[i]].data(), packed_stride);
        }
    }
};

// One warp reconstructs a complete row. Each GPU owns eight hash heads
// in mapped mode and publishes the result to the peer over NVLink.
template <class Work, bool mapped, bool cached>
__global__ void expand_pack(PackDevice d, const uint32_t *transfer, Work *w, Work *peer) {
    constexpr unsigned lanes = 0xffffffffu;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = mapped ? blockIdx.x : blockIdx.x / 2;
    int head = mapped ? warp + d.rank * 8 : warp + (blockIdx.x % 2) * 8;
    unsigned id = row * 16 + head;
    if constexpr (mapped) {
        if (!lane) {
            const auto &step = w[row].step;
            uint64_t key = d.factor[0] * step.token ^ d.factor[1] * step.previous;
            if (head >= 8)
                key ^= d.factor[2] * (step.previous == eos ? eos : step.older);
            int64_t m = d.size[head], rem = static_cast<int64_t>(key) % m;
            id = d.offset[head] + (rem < 0 ? rem + m : rem);
        }
        id = __shfl_sync(lanes, id, 0);
    }
    constexpr unsigned locked = UINT32_MAX - 1;
    unsigned slot = 0, old = UINT32_MAX;
    if constexpr (cached) {
        slot = __umulhi(id * 0x9e3779b9u, d.slots);
        if (!lane) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> tag(d.tags[slot]);
            old = tag.exchange(locked, cuda::memory_order_acq_rel);
            atomicAdd(d.counts + (old == id ? 0 : 1), 1ull);
        }
        old = __shfl_sync(lanes, old, 0);
        __syncwarp();
    }
    ushort4 value;
    if (cached && old == id) {
        value = d.expanded[slot * 32 + lane];
    } else {
        __shared__ uint32_t code[8][13];
        __shared__ unsigned char fields[8][136];
        auto src = (mapped ? d.mapped : transfer) + size_t(id) * 44;
        uint32_t payload = src[12 + lane];
        if (lane < 12)
            code[warp][lane] = src[lane];
        if (lane == 12)
            code[warp][12] = 0;
        __syncwarp();
        if ((code[warp][0] & 65535) == 65535) {
            unsigned index = (code[warp][0] >> 16) | (code[warp][1] << 16);
            value = reinterpret_cast<const ushort4 *>(d.raw)[size_t(index) * 32 + lane];
        } else {
            // The CPU codec packs a variable number of exponent fields per
            // codeword. Decode the stream once and fan out the sign/fraction work.
            if (!lane) {
                unsigned bit = 0, n = 0;
                while (n < 128) {
                    unsigned j = bit / 32;
                    uint32_t bits = __funnelshift_r(code[warp][j], code[warp][j + 1], bit);
                    auto entry = d.lut[bits & 4095];
                    unsigned count = (entry >> 48) & 255;
                    if (count) {
                        memcpy(fields[warp] + n, &entry, sizeof(entry));
                        bit += entry >> 56;
                        n += count;
                    } else {
                        fields[warp][n++] = bits >> 12;
                        bit += 20;
                    }
                }
            }
            __syncwarp();
            unsigned short v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned x = (payload >> (8 * j)) & 255;
                v[j] = ((x & 128) << 8) | (unsigned(fields[warp][lane * 4 + j]) << 7) | (x & 127);
            }
            value = make_ushort4(v[0], v[1], v[2], v[3]);
        }
        if (cached && old != locked)
            d.expanded[slot * 32 + lane] = value;
    }
    if constexpr (cached) {
        __syncwarp();
        if (!lane && old != locked) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> tag(d.tags[slot]);
            tag.store(id, cuda::memory_order_release);
        }
    }
    reinterpret_cast<ushort4 *>(w[row].ple)[32 * head + lane] = value;
    if constexpr (mapped)
        reinterpret_cast<ushort4 *>(peer[row].ple)[32 * head + lane] = value;
}
#include "warp_kernels.cuh"

template <class Work>
static void launch_pack(const Lookup &d, const void *src, Work *local, Work *peer, int rows,
                        cudaStream_t stream) {
    if (d.extra) {
        if (rows < chunk_rows || !d.slots) {
            trace_rows<0, 1, 0><<<8 * rows, 32, 0, stream>>>(d, d.extra, local, peer, nullptr, nullptr);
            return;
        }
        if (d.owner) {
            require(rows <= 8192, "Invalid grouped batch");
            if (cudaMemsetAsync(d.table, 255, buckets * sizeof(unsigned), stream) != cudaSuccess)
                throw std::runtime_error("Cannot clear grouping table");
            elect<<<(rows + 127) / 128, 128, 0, stream>>>(local, d.rank, d.table, d.owner, rows);
        }
        trace_rows<3, 8, 0><<<rows, 256, 0, stream>>>(d, d.extra, local, peer, d.data, nullptr, d.owner);
        if (d.owner)
            broadcast_rows<<<rows, 256, 0, stream>>>(local, peer, d.owner, d.rank);
    } else if (!d.mapped)
        expand_pack<Work, false, false><<<2 * rows, 256, 0, stream>>>(
            d, static_cast<const uint32_t *>(src), local, peer);
    else if (d.slots)
        expand_pack<Work, true, true><<<rows, 256, 0, stream>>>(d, nullptr, local, peer);
    else
        expand_pack<Work, true, false><<<rows, 256, 0, stream>>>(d, nullptr, local, peer);
}

// Convert the private, already warmed CPU table in bounded tiles. The reference
// is the serial decoder's BF16 output. Preserve indices into the original raw
// array so both ranks can keep using the same immutable exception rows.
struct FlatRows {
    ushort4 ple[16 * 32];
};
__global__ void check_conversion(const uint32_t *original, const ushort4 *plain, uint32_t *split,
                                 const Bytes *extra, const ushort4 *raw, unsigned *errors) {
    unsigned row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    auto old = original + row * 44;
    bool exception = (old[0] & 65535) == 65535;
    if (exception != (extra[row] == 128)) {
        if (!lane)
            atomicAdd(errors, 1);
        return;
    }
    if (exception && !lane)
        split[row * 44] = (old[0] >> 16) | (old[1] << 16);
    __syncwarp();
    ushort4 v = decode_row(row, split, extra, raw, lane);
    ushort4 ref = plain[row * 32 + lane];
    if (v.x != ref.x || v.y != ref.y || v.z != ref.z || v.w != ref.w)
        atomicAdd(errors, 1);
}
