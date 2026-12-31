// Shared by the two offline CUDA checks. Included inside the caller namespace.
using Bytes = unsigned char;
constexpr unsigned all = 0xffffffff;
__device__ unsigned word(uint4 s, unsigned x, unsigned side = 0) {
    return x < 2 ? (x ? s.y : s.x) : (x == 2 ? s.z : x == 3 ? s.w : side);
}
__device__ unsigned window32(uint4 s, unsigned bit, unsigned side = 0) {
    unsigned i = bit >> 5;
    return __funnelshift_r(word(s, i), word(s, i + 1, side), bit);
}
__device__ unsigned rank_before(unsigned n, unsigned lane) {
    unsigned mask = (1u << lane) - 1;
    return __popc(__ballot_sync(all, n & 1) & mask) +
           2 * __popc(__ballot_sync(all, n & 2) & mask) +
           4 * __popc(__ballot_sync(all, n & 4) & mask);
}
// Locate the previous delimiter by counting set bits in each half.
// This avoids serially parsing other lanes' codes.
__device__ unsigned locate(uint4 s, unsigned rank) {
    unsigned a = __popc(s.x), b = a + __popc(s.y), c = b + __popc(s.z);
    unsigned part = (rank > a) + (rank > b) + (rank > c);
    unsigned base = part == 0 ? 0 : part == 1 ? a : part == 2 ? b : c;
    unsigned v = word(s, part), nth = rank - base, shift = part * 32;
#pragma unroll
    for (unsigned j = 16; j; j >>= 1) {
        unsigned count = __popc(v & ((1u << j) - 1));
        unsigned adv = nth > count ? j : 0;
        nth -= nth > count ? count : 0;
        shift += adv;
        v >>= adv;
    }
    return rank ? shift + 1 : 0;
}
__device__ ushort4 decode_row(unsigned row, const uint32_t *slots, const Bytes *extra,
                              const ushort4 *raw, unsigned lane,
                              const uint32_t *cached = nullptr, uint32_t *fill = nullptr) {
    const auto *src = cached ? cached : slots + size_t(row) * 44;
    unsigned side = 0, data, tags;
    uint4 s;
    {
        uint2 pair = lane < 22 ? reinterpret_cast<const uint2 *>(src)[lane] : make_uint2(0, 0);
        if (fill && lane < 22)
            reinterpret_cast<uint2 *>(fill)[lane] = pair;
        unsigned t = __shfl_sync(all, pair.x, lane >> 3);
        unsigned u = __shfl_sync(all, pair.y, lane >> 3);
        tags = (((lane & 4) ? u : t) >> ((lane & 3) * 8)) & 255;
        s.x = __shfl_sync(all, pair.x, 4);
        s.y = __shfl_sync(all, pair.y, 4);
        s.z = __shfl_sync(all, pair.x, 5);
        s.w = __shfl_sync(all, pair.y, 5);
        unsigned lo = __shfl_sync(all, pair.x, 6 + lane / 2);
        unsigned hi = __shfl_sync(all, pair.y, 6 + lane / 2);
        data = lane & 1 ? hi : lo;
    }
    if (!(s.x & 2047))
        return raw[size_t(src[0]) * 32 + lane];
    unsigned n = __popc(tags & (tags >> 1) & 0x55);
    unsigned pos = locate(s, rank_before(n, lane));
    unsigned bits = window32(s, pos);
    unsigned ex[4], lit = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned t = (tags >> (2 * i)) & 3;
        // Each suffix needs at most eleven bits, so two fit every window.
        if (i == 2)
            bits = window32(s, pos);
        unsigned z = __ffs(bits) - 1;
        unsigned step = t == 3 ? z + 1 : 0;
        // The common three tags represent 124, 125, 123. Suffixes
        // with 0..9 zeros represent 122, 121, 126, 120, ..., 114.
        unsigned idx = t == 3 ? 2 + step : t;
        unsigned table = idx < 8 ? 0x78e9abdcu : 0x00123456u;
        ex[i] = 112 + ((table >> (4 * (idx & 7))) & 15);
        lit += t == 3 && z == 10;
        bits >>= step;
        pos += step;
    }
    if (__any_sync(all, lit)) {
        unsigned rank = rank_before(lit, lane);
        bool spill = __shfl_sync(all, pos + 8 * (rank + lit), 31) > 128;
        if (spill)
            side = extra[row];
        unsigned at = (spill ? 127 : 120) - 8 * rank;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (ex[i] == 113) {
                ex[i] = window32(s, at, side) & 255;
                at -= 8;
            }
        }
    }
    unsigned short v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned b = (data >> (8 * i)) & 255;
        v[i] = ((b & 128) << 8) | (ex[i] << 7) | (b & 127);
    }
    return make_ushort4(v[0], v[1], v[2], v[3]);
}

struct Lookup : PackDevice {
    const Bytes *extra = nullptr;
    unsigned *table = nullptr, *owner = nullptr, *data = nullptr;
    uint64_t reciprocal[16];

    void configure(const Hash &hash) {
        std::copy_n(hash.factors.begin(), 3, factor);
        std::copy_n(hash.sizes.begin(), 16, size);
        std::copy_n(hash.offsets.begin(), 16, offset);
        for (unsigned i = 0; i < 16; ++i) {
            uint64_t m = size[i];
            require(m && m <= Cache::domain && offset[i] <= Cache::domain - m, "Invalid hash interval");
            reciprocal[i] = m == 1 ? 0 : UINT64_MAX / m + (UINT64_MAX % m == m - 1);
        }
    }
};
template <bool fast, class Work>
__device__ unsigned lookup_id(const Lookup &d, const Work &work, unsigned head, unsigned lane) {
    unsigned id = 0;
    if (!lane) {
        const auto &step = work.step;
        uint64_t key = d.factor[0] * step.token ^ d.factor[1] * step.previous;
        if (head >= 8)
            key ^= d.factor[2] * (step.previous == eos ? eos : step.older);
        if constexpr (fast) {
            // floor(2^64 / m) underestimates the quotient by at
            // most one. The row domain fits comfortably in 31 bits.
            unsigned m = d.size[head];
            bool negative = key >> 63;
            uint64_t x = negative ? -key : key;
            uint64_t quotient = __umul64hi(x, d.reciprocal[head]);
            unsigned rem = unsigned(x) - unsigned(quotient) * m;
            rem -= rem >= m ? m : 0;
            if (m == 1)
                rem = 0;
            id = d.offset[head] + (negative && rem ? m - rem : rem);
        } else {
            int64_t m = d.size[head], rem = static_cast<int64_t>(key) % m;
            id = d.offset[head] + (rem < 0 ? rem + m : rem);
        }
    }
    return __shfl_sync(all, id, 0);
}


// Streaming encoder for the split format. Timing excludes disk and graph setup.
// The raw buffer is sized for every row in this bounded test chunk.
template <bool merged>
__global__ void encode_rows(const ushort4 *input, uint32_t *slots, Bytes *extra, ushort4 *raw,
                            unsigned *cursor) {
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned row = blockIdx.x * (blockDim.x >> 5) + warp;
    auto item = input[row * 32 + lane];
    unsigned v[] = {item.x, item.y, item.z, item.w};
    unsigned tag = 0, data = 0, accum = 0, n[4], e[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned x = v[j];
        unsigned a = e[j] = (x >> 7) & 255;
        unsigned i = a == 124 ? 0 : a == 125 ? 1 : a == 123 ? 2 : a == 122 ? 3 :
                     a == 121 ? 4 : a == 126 ? 5 : a >= 114 && a <= 120 ? 126 - a : 13;
        tag |= min(i, 3u) << (2 * j);
        data |= ((x & 127) | ((x >> 8) & 128)) << (8 * j);
        n[j] = i >= 3 ? i - 2 : 0;
        // The low half counts delimiter bits, the high half counts literals.
        accum += n[j] + ((i == 13) << 16);
    }
    unsigned sum = accum;
#pragma unroll
    for (int shift = 1; shift < 32; shift *= 2) {
        unsigned other = __shfl_up_sync(all, sum, shift);
        if (lane >= shift)
            sum += other;
    }
    unsigned total = __shfl_sync(all, sum, 31);
    unsigned literals = total >> 16, delims = total & 65535;
    unsigned original = delims + 7 * literals;
    auto *out = slots + size_t(row) * 44;
    // Only a literal can start the CPU stream with sixteen one bits.
    bool reserved = __shfl_sync(all, n[0] == 11 && (e[0] & 15) == 15 ? 1u : 0u, 0);
    if (original > 128 || reserved) {
        unsigned id = lane ? 0 : atomicAdd(cursor, 1);
        id = __shfl_sync(all, id, 0);
        raw[size_t(id) * 32 + lane] = item;
        if (lane < 11)
            reinterpret_cast<uint4 *>(out)[lane] = make_uint4(lane ? 0 : id, 0, 0, 0);
        if (!lane)
            extra[row] = 128;
        return;
    }
    __shared__ unsigned suffix[8][5];
    auto *s = suffix[warp];
    if (lane < 5)
        s[lane] = !lane && !delims;
    __syncwarp();
    unsigned prior = sum - accum;
    unsigned bit = prior & 65535;
    unsigned at = (original + literals > 128 ? 127 : 120) - (prior >> 16) * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!n[j])
            continue;
        bit += n[j];
        atomicOr(s + ((bit - 1) >> 5), 1u << ((bit - 1) & 31));
        if (n[j] == 11) {
            unsigned word = at / 32, offset = at % 32;
            atomicOr(s + word, e[j] << offset);
            if (offset > 24)
                atomicOr(s + word + 1, e[j] >> (32 - offset));
            at -= 8;
        }
    }
    __syncwarp();
    if constexpr (!merged) {
        reinterpret_cast<Bytes *>(out)[lane] = tag;
        out[12 + lane] = data;
        if (lane < 4)
            out[8 + lane] = s[lane];
    } else {
        unsigned packed = tag << (8 * (lane & 3));
        packed |= __shfl_xor_sync(all, packed, 1);
        packed |= __shfl_xor_sync(all, packed, 2);
        unsigned t0 = __shfl_sync(all, packed, (lane * 8) & 31);
        unsigned t1 = __shfl_sync(all, packed, (lane * 8 + 4) & 31);
        unsigned p0 = __shfl_sync(all, data, ((lane - 6) * 2) & 31);
        unsigned p1 = __shfl_sync(all, data, ((lane - 6) * 2 + 1) & 31);
        uint2 pair = lane < 4 ? make_uint2(t0, t1) : make_uint2(p0, p1);
        if (lane == 4 || lane == 5)
            pair = make_uint2(s[(lane - 4) * 2], s[(lane - 4) * 2 + 1]);
        if (lane < 22)
            reinterpret_cast<uint2 *>(out)[lane] = pair;
    }
    if (!lane)
        extra[row] = s[4];
}

// All eight heads of a rank use the same token history. Elect one
// representative per history before any PCIe loads. A collision alone
// never authorizes reuse. On probe exhaustion, handle the row normally.
constexpr unsigned buckets = 32768;
template <class Work>
__global__ void elect(const Work *w, unsigned rank, unsigned *table, unsigned *owner, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const auto &a = w[i].step;
    unsigned third = rank && a.previous != eos ? a.older : eos;
    unsigned key = a.token * 0x85ebca6bu ^ a.previous * 0x9e3779b9u ^ third * 0xc2b2ae35u;
    unsigned start = key >> 17;
    unsigned src = i;
    for (unsigned j = 0; j < 6; ++j) {
        unsigned other = atomicCAS(table + ((start + j) & (buckets - 1)), UINT32_MAX, i);
        if (other == UINT32_MAX)
            break;
        const auto &b = w[other].step;
        if (a.token == b.token && a.previous == b.previous && (!rank || a.previous == eos || a.older == b.older)) {
            src = other;
            break;
        }
    }
    owner[i] = src;
}

// The previous kernel finished all representative writes. Representatives
// never write here, so the scatter cannot overwrite its own sources.
template <class Work>
__global__ void broadcast_rows(Work *w, Work *peer, const unsigned *owner, unsigned rank) {
    unsigned i = blockIdx.x, src = owner[i], offset = rank * 256 + threadIdx.x;
    if (i == src)
        return;
    ushort4 v = reinterpret_cast<const ushort4 *>(w[src].ple)[offset];
    reinterpret_cast<ushort4 *>(w[i].ple)[offset] = v;
    reinterpret_cast<ushort4 *>(peer[i].ple)[offset] = v;
}

// Cache the full checkpoint ID. Only isolated microbenchmarks remap the payload.
// Never wait for a contended line. Read the immutable source instead.
template <int mode, unsigned warps, unsigned sample, class Work>
__global__ void trace_rows(Lookup d, const Bytes *extra, Work *w, Work *peer, unsigned *data, unsigned *hits,
                           const unsigned *owner = nullptr) {
    unsigned index = warps * blockIdx.x + threadIdx.x / 32;
    unsigned warp = index % 8, lane = threadIdx.x & 31;
    unsigned token = index / 8, head = warp + d.rank * 8;
    if (owner && owner[token] != token) {
        if constexpr (!sample)
            if (!lane)
                atomicAdd(d.counts + 2, 1ull);
        return;
    }
    unsigned id = lookup_id<true>(d, w[token], head, lane);
    unsigned row = id;
    if constexpr (sample)
        row %= sample;
    constexpr unsigned busy = UINT32_MAX - 1;
    unsigned slot = __umulhi(id * 0x9e3779b9u, d.slots), old = UINT32_MAX;
    using Tag = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
    if constexpr (mode == 3) {
        // One 32-way set. Prefer hits, then empty slots starting at the
        // preferred position. A losing compare/exchange skips publication.
        unsigned base = slot & ~31u;
        unsigned seen = Tag(d.tags[base + lane]).load(cuda::memory_order_relaxed);
        unsigned present = __ballot_sync(all, seen == id);
        unsigned empty = __ballot_sync(all, seen == UINT32_MAX);
        unsigned filling = id | 0x80000000u;
        bool clash = __any_sync(all, seen == filling);
        unsigned options = present ? present : empty;
        if (options) {
            unsigned later = options & (~0u << (slot & 31));
            slot = base + __ffs(later ? later : options) - 1;
        }
        unsigned expected = __shfl_sync(all, seen, slot - base);
        old = busy;
        if (!lane && !clash && (expected == UINT32_MAX || expected < 0x80000000u)) {
            Tag tag(d.tags[slot]);
            if (tag.compare_exchange_strong(expected, filling, cuda::memory_order_acq_rel))
                old = expected;
        }
    } else if constexpr (mode) {
        if (!lane)
            old = Tag(d.tags[slot]).exchange(busy, cuda::memory_order_acq_rel);
    }
    if constexpr (mode) {
        if (!lane) {
            if constexpr (sample)
                hits[index] = old == id;
            else
                atomicAdd(d.counts + (old == id ? 0 : 1), 1ull);
        }
        old = __shfl_sync(all, old, 0);
        __syncwarp();
    }
    auto raw = reinterpret_cast<const ushort4 *>(d.raw);
    ushort4 value;
    if constexpr (mode == 1) {
        auto p = reinterpret_cast<ushort4 *>(data) + slot * 32 + lane;
        if (old == id)
            value = *p;
        else {
            value = decode_row(row, d.mapped, extra, raw, lane);
            if (old != busy)
                *p = value;
        }
    } else if constexpr (mode >= 2) {
        auto p = data + slot * 44;
        value = decode_row(row, d.mapped, extra, raw, lane, old == id ? p : nullptr,
                           old != id && old != busy ? p : nullptr);
    } else {
        value = decode_row(row, d.mapped, extra, raw, lane);
    }
    if constexpr (mode) {
        __syncwarp();
        if (!lane && old != busy)
            Tag(d.tags[slot]).store(id, cuda::memory_order_release);
    }
    reinterpret_cast<ushort4 *>(w[token].ple)[head * 32 + lane] = value;
    reinterpret_cast<ushort4 *>(peer[token].ple)[head * 32 + lane] = value;
}
