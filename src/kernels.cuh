#pragma once
#include "resident.hpp"
#include "draft_policy.hpp"
#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <type_traits>

namespace cordite {
using B = __nv_bfloat16;
using E5 = __nv_fp8_e5m2;
struct alignas(16) Step {
    int token, pos;
    int next = 0, source = -1;
    int state_slot = 0, lane = 0, base = 0;
    Position rope{}, group{};
    const uint16_t *visual = nullptr;
    int prepared = 0;
    int rollback_offset = 0; // Relative to lane, only used on verification writes.
    int previous = eos, older = eos;
    const unsigned *seen = nullptr;
    float presence = 0;
    void history(const int *ids, int t) {
        previous = t ? ids[t - 1] : eos;
        older = t > 1 ? ids[t - 2] : eos;
    }
};
static_assert(sizeof(Step) == 96);

// A stable descriptor in each rank's short-KV pool. Only local threads
// touch its tags. The owner writes both PLE inputs before the layer-zero
// graph join. Layer one is the first consumer.
struct DeviceRows {
    struct Bank {
        uint32_t *tags, *data;
        unsigned rows;
    } base, extra;
    const uint32_t *host;
    uint64_t factor[3], size[16], offset[16];
    uint16_t expand[256];
    unsigned begin, end, total;
    struct Counts {
        unsigned long long hits, fills, occupied;
    } counts;
};

// One warp per address. A concurrent conflict reads the immutable backing
// row directly, so no warp spins waiting for another block to run.
__device__ inline void gather_ple(DeviceRows *cache, const Step &step, B *local, B *peer) {
    unsigned head = blockIdx.x, lane = threadIdx.x;
    if (head >= 16 || lane >= 32)
        return;
    unsigned id = 0, index = 0;
    if (lane == 0) {
        auto key = cache->factor[0] * step.token ^ cache->factor[1] * step.previous;
        if (head >= 8)
            key ^= cache->factor[2] * (step.previous == eos ? eos : step.older);
        int64_t m = cache->size[head], rem = static_cast<int64_t>(key) % m;
        id = cache->offset[head] + (rem < 0 ? rem + m : rem);
        index = __umulhi(id * 0x9e3779b9u, cache->total);
    }
    index = __shfl_sync(0xffffffff, index, 0);
    if (index < cache->begin || index >= cache->end)
        return;
    id = __shfl_sync(0xffffffff, id, 0);
    index -= cache->begin;
    auto bank = cache->base;
    if (index >= bank.rows) {
        index -= bank.rows;
        bank = cache->extra;
    }
    constexpr unsigned locked = UINT32_MAX - 1;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> tag(bank.tags[index]);
    unsigned old = 0;
    if (!lane)
        old = tag.exchange(locked, cuda::memory_order_acq_rel);
    old = __shfl_sync(0xffffffff, old, 0);
    __syncwarp();
    auto dst = bank.data + index * 32;
    uint32_t raw = old == id ? dst[lane] : cache->host[size_t(id) * 32 + lane];
    if (old != locked && old != id)
        dst[lane] = raw;
    __syncwarp();
    if (!lane) {
        if (old != locked)
            tag.store(id, cuda::memory_order_release);
        atomicAdd(old == id ? &cache->counts.hits : &cache->counts.fills, 1ull);
        if (old == UINT32_MAX)
            atomicAdd(&cache->counts.occupied, 1ull);
    }
    ushort4 v = make_ushort4(cache->expand[raw & 255], cache->expand[(raw >> 8) & 255],
                             cache->expand[(raw >> 16) & 255], cache->expand[raw >> 24]);
    reinterpret_cast<ushort4 *>(local)[head * 32 + lane] = v;
    reinterpret_cast<ushort4 *>(peer)[head * 32 + lane] = v;
}
struct Routing {
    int id[8];
    float weight[8];
};
constexpr int budget = 2048, block_budget = budget / 4, visible_max = budget + 3;
struct IndexState {
    // Keep the previous three keys and one full chunk of new positions
    // distinct, even when verification crosses a group boundary.
    static constexpr int capacity = 2 * chunk_rows;
    B pending[capacity][128];
};
struct SparseWorkspace {
    B qk[640];
    float relevance[long_limit / 4];
    int selected[block_budget];
    float scores[16][visible_max];
};

constexpr int partial_n = 8 * 2048;
// Eight independent rows each choose eight distinct experts. A group is a
// list of up to four flattened (row * 8 + top-k slot) destinations.
struct DecodeJob {
    int expert, count;
    int slots[4];
};
struct DecodeJobs {
    int size;
    DecodeJob jobs[64];
};
static_assert(sizeof(DecodeJobs) <= 4096 * sizeof(B));
struct alignas(128) Workspace {
    Step step;
    B target[8192];
    B residual[8192], normalized[8192], x[2048], block[2048], gates[4];
    alignas(16) B low[256], high[8192];
    B ple[2048], q[8192], k[8192], v[2048], gated[8192], conv_input[8192];
    B z[4096], a[32], b[32], y[4096];
    // Only the fallback and draft paths materialize the unfused gate/up pair.
    union {
        B pair[4096];
        DecodeJobs groups;
    };
    B activated[2048], shared_act[512], shared[2048], shared_gate;
    alignas(16) float scores[256], partial[2][partial_n], other[partial_n], logits[vocab / 2];
    Candidate candidates[shortlist];
    Routing routing;
    SparseWorkspace sparse;
};

static_assert(offsetof(Workspace, other) % 16 == 0, "Expert stores require aligned vectors");
struct State {
    B ple[9 * 8192], conv[30][3 * 4096];
    float delta[30][16 * 128 * 128];
    IndexState index[11];
};

static_assert(chunk_rows <= 32 && tail_rows == 8);
constexpr int max_verify = 5;
static_assert(max_verify <= chunk_rows &&
              chunk_rows + 3 <= std::extent_v<decltype(IndexState::pending)>);
template <class T> __device__ T *state_slot(T *field, int slot) {
    return reinterpret_cast<T *>(reinterpret_cast<uintptr_t>(field) + slot * sizeof(State));
}

// Workspace is a strided array of token records. Only per-token fields
// advance here. Model weights, KV and recurrent history remain shared.
template <class T> __device__ __forceinline__ T *at(T *p, int row) {
    return reinterpret_cast<T *>(reinterpret_cast<uintptr_t>(p) + row * sizeof(Workspace));
}
template <class T> __device__ __forceinline__ T *at(T *p) {
    return at(p, blockIdx.z);
}

__device__ float val(B b) {
    return __bfloat162float(b);
}
__device__ float bf(float x) {
    return val(B(x));
}
__device__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
__device__ float silu(float x) {
    // SwiGLU consumes the BF16 activation, including for fused experts.
    return bf(x / (1.f + expf(-x)));
}

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
__device__ float sum(float x) {
    __shared__ float tmp[32];
    int t = threadIdx.x;
    x = warp_sum(x);
    __syncthreads();
    if (!(t % 32))
        tmp[t / 32] = x;
    __syncthreads();
    x = t < blockDim.x / 32 ? tmp[t] : 0;
    x = warp_sum(x);
    if (!t)
        tmp[0] = x;
    __syncthreads();
    return tmp[0];
}
// Keep the original lane ownership and FP32 FMA order. Compile each width
// separately so that the compiler can schedule independent loads ahead.
// Reuse each weight across adjacent prompt rows. Every output has the
// same FP32 products, accumulator order and final reduction as decode.
// Move a lane's eight successive columns together for 128-bit loads.
__device__ int permute(int i) {
    return (i & ~255) + (i % 32) * 8 + ((i % 256) / 32);
}
__global__ void transpose_tiles(B *weights) {
    weights = at(weights);
    int i = threadIdx.x;
    __shared__ B tile[256];
    tile[permute(i)] = weights[blockIdx.x * 256 + i];
    __syncthreads();
    weights[blockIdx.x * 256 + i] = tile[i];
}
struct alignas(16) Vec8 {
    B x[8];
};
template <int D, int N, bool packed = (D >= 512)>
__device__ __forceinline__ void dot_rows(const B *__restrict__ w, const B *__restrict__ x,
                                         float (&a)[N]) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int r = 0; r < N; r++)
        a[r] = 0;
    if constexpr (packed) {
#pragma unroll 2
        for (int i = lane; i < D / 8; i += 32) {
            Vec8 weight = reinterpret_cast<const Vec8 *>(w)[i];
#pragma unroll
            for (int r = 0; r < N; r++) {
                Vec8 input = reinterpret_cast<const Vec8 *>(at(x, r))[i];
#pragma unroll
                for (int j = 0; j < 8; j++)
                    a[r] = fmaf(val(weight.x[j]), val(input.x[j]), a[r]);
            }
        }
    } else {
#pragma unroll 4
        for (int i = lane; i < D; i += 32) {
            float v = val(w[i]);
#pragma unroll
            for (int r = 0; r < N; r++)
                a[r] = fmaf(v, val(at(x, r)[i]), a[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < N; r++)
        a[r] = warp_sum(a[r]);
}
template <int D, int N, class Out>
__global__ void dense(const B *w, const B *x, Out *out, int n, B *peer = nullptr) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= n)
        return;
    float y[N];
    dot_rows<D>(w + row * D, x, y);
    if constexpr (D == 4096) {
        __shared__ B result[N][8];
        if (threadIdx.x % 32 == 0)
            for (int r = 0; r < N; r++)
                result[r][threadIdx.x / 32] = B(y[r]);
        __syncthreads();
        if (threadIdx.x < N * 8) {
            int r = threadIdx.x / 8, t = threadIdx.x % 8;
            at(out, r)[blockIdx.x * 8 + t] = result[r][t];
            if (peer)
                at(peer, r)[blockIdx.x * 8 + t] = result[r][t];
        }
    } else if (threadIdx.x % 32 == 0)
        for (int r = 0; r < N; r++)
            at(out, r)[row] = Out(y[r]);
}
// Keep the complete BF16 words. Tile lanes store sign, mantissa and the
// low four bits of a shifted exponent in three words. The fourth word
// is loaded only for tiles containing an outlier, including exact zeros.
__global__ void split_planes(const B *src, unsigned *base, unsigned *masks) {
    int row = blockIdx.x, lane = threadIdx.x % 32, tile = threadIdx.x / 32;
    Vec8 v = reinterpret_cast<const Vec8 *>(src)[row * 256 + threadIdx.x];
    unsigned low[2] = {}, top = 0, side = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        unsigned x = __bfloat16_as_ushort(v.x[k]);
        unsigned exponent = ((x >> 7) - 109) & 255;
        unsigned data = (x & 127) | ((x >> 8) & 128);
        low[k / 4] |= data << ((k % 2) * 16 + (k / 2 % 2) * 8);
        int shift = (k % 2) * 16 + 4 * (k / 2);
        top |= (exponent & 15) << shift;
        side |= (exponent >> 4) << shift;
    }
    unsigned *dst = base + row * 1024 + tile * 96 + lane;
    dst[0] = low[0];
    dst[32] = low[1];
    dst[64] = top;
    base[row * 1024 + 768 + threadIdx.x] = side;
    __shared__ unsigned bits[8];
    int any = __any_sync(0xffffffff, side != 0);
    if (!lane)
        bits[tile] = any << tile;
    __syncthreads();
    if (!threadIdx.x) {
        unsigned mask = 0;
        for (int i = 0; i < 8; i++)
            mask |= bits[i];
        masks[row] = mask;
    }
}
__device__ __forceinline__ Vec8 join_planes(const unsigned *base, int mask, int tile, int lane) {
    const unsigned *src = base + tile * 96 + lane;
    unsigned lo = src[0], hi = src[32], top = src[64], side = 0;
    if (mask & (1 << tile))
        side = base[768 + tile * 32 + lane];
    Vec8 v;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned pair = ((j < 2 ? lo : hi) >> ((j % 2) * 8)) & 0x00ff00ffu;
        unsigned field = (top >> (4 * j)) & 0x000f000fu;
        unsigned ext = (side >> (4 * j)) & 0x000f000fu;
        unsigned bits = (pair & 0x007f007fu) | ((pair & 0x00800080u) << 8);
        bits |= (((field | (ext << 4)) + 0x006d006du) & 0x00ff00ffu) << 7;
        memcpy(&v.x[2 * j], &bits, 4);
    }
    return v;
}
template <int N>
__device__ __forceinline__ void plane_dot(const B *matrix, int rows, int row, const B *x,
                                          float (&a)[N]) {
    auto base = reinterpret_cast<const unsigned *>(matrix);
    int lane = threadIdx.x % 32;
    unsigned mask = base[rows * 1024 + row];
    for (int r = 0; r < N; r++)
        a[r] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        Vec8 weight = join_planes(base + 1024 * row, mask, i, lane);
#pragma unroll
        for (int r = 0; r < N; r++) {
            Vec8 input = reinterpret_cast<const Vec8 *>(at(x, r))[i * 32 + lane];
#pragma unroll
            for (int j = 0; j < 8; j++)
                a[r] = fmaf(val(weight.x[j]), val(input.x[j]), a[r]);
        }
    }
    for (int r = 0; r < N; r++)
        a[r] = warp_sum(a[r]);
}
template <int N, class Out> __global__ void planes_mv(const B *matrix, const B *x, Out *out, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n)
        return;
    float y[N];
    plane_dot(matrix, n, row, x, y);
    if (threadIdx.x % 32 == 0)
        for (int r = 0; r < N; r++)
            at(out, r)[row] = Out(y[r]);
}
// A reduced proposal scores a prefix of the first vocabulary shard and
// both original tails. Optionally split the prefix across both GPUs.
static_assert(draft_small % tile == 0 && draft_wide % tile == 0 &&
              (vocab / 2 - draft_tail) % tile == 0 && 2 * draft_wide <= vocab / 2 - draft_tail);
__global__ void draft_projection(const B *matrix, const B *middle, const B *x, float *out, int width) {
    int row = blockIdx.x * 2 + threadIdx.x / 32;
    if (row >= width)
        row += vocab / 2 - width - draft_tail;
    float y[1];
    if (middle && row < width)
        plane_dot(middle, draft_extra, row + width - draft_small, x, y);
    else
        plane_dot(matrix, vocab / 2, row, x, y);
    if (threadIdx.x % 32 == 0)
        out[row] = y[0];
}
struct Projection {
    const B *weight;
    B *output;
    int rows;
};
template <int N>
__global__ void project(const B *x, Projection a, Projection b, Projection c, Projection d) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    Projection p = a;
    if (row >= a.rows) {
        row -= a.rows;
        p = b;
        if (row >= b.rows) {
            row -= b.rows;
            p = c;
            if (row >= c.rows) {
                row -= c.rows;
                p = d;
            }
        }
    }
    if (row >= p.rows)
        return;
    float y[N];
    plane_dot(p.weight, p.rows, row, x, y);
    if (threadIdx.x % 32 == 0)
        for (int r = 0; r < N; r++)
            at(p.output, r)[row] = y[r];
}
template <int N>
__global__ void router_shared(const B *x, const B *router, const B *gate, const B *up,
                              const B *shared_gate, float *scores, B *act, B *scalar) {
    int warp = threadIdx.x / 32;
    int i = blockIdx.x * 4 + warp;
    if (i > 1280)
        return;
    // Adjacent warps produce matching gate and up values. Round both
    // before SwiGLU, exactly as when materializing the two BF16 matrices.
    int index = (i - 256) / 2;
    const B *row = i < 256     ? router + i * 2048
                   : i == 1280 ? shared_gate
                               : (i % 2 ? up : gate) + index * 2048;
    float y[N];
    dot_rows<2048>(row, x, y);
    if (i < 256 || i == 1280) {
        if (threadIdx.x % 32 == 0)
            for (int r = 0; r < N; r++) {
                if (i == 1280)
                    *at(scalar, r) = y[r];
                else
                    at(scores, r)[i] = y[r];
            }
        return;
    }
    __shared__ B paired[N][4];
    if (threadIdx.x % 32 == 0)
        for (int r = 0; r < N; r++)
            paired[r][warp] = y[r];
    __syncthreads();
    if (threadIdx.x < 2 * N) {
        int r = threadIdx.x / 2, j = threadIdx.x % 2;
        at(act, r)[permute((blockIdx.x - 64) * 2 + j)] =
            silu(val(paired[r][2 * j])) * val(paired[r][2 * j + 1]);
    }
}
// The high pointer addresses the start of the second vocabulary half.
// On NVLink one GPU can own each immutable half.
struct TokenTable {
    const B *low = nullptr, *high = nullptr;
    __device__ const B *operator[](int id) const {
        return id < vocab / 2 ? low + id * 2048 : high + (id - vocab / 2) * 2048;
    }
};
template <class Work>
__global__ void embed_cached(TokenTable src, Work *w, Work *peer, DeviceRows *cache) {
    auto &row = w[blockIdx.z];
    const auto &step = row.step;
    int i = blockIdx.x * 256 + threadIdx.x;
    row.residual[i] = step.visual ? reinterpret_cast<const B *>(step.visual)[i % 2048]
                                  : src[step.token][i % 2048];
    gather_ple(cache, step, row.ple, peer[blockIdx.z].ple);
}
__global__ void embed(TokenTable src, B *res, const Step *step) {
    res = at(res);
    step = at(step);
    int i = blockIdx.x * 256 + threadIdx.x;
    res[i] = step->visual ? reinterpret_cast<const B *>(step->visual)[i % 2048]
                          : src[step->token][i % 2048];
}
template <bool packed = false> __global__ void norm(const B *x, const B *w, B *out) {
    x = at(x);
    out = at(out);
    int start = blockIdx.x * 2048;
    float a = 0, inputs[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float v = val(x[start + threadIdx.x + 256 * j]);
        inputs[j] = v;
        a += v * v;
    }
    float scale = rsqrtf(sum(a) / 2048 + 1e-6f);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = start + threadIdx.x + 256 * j;
        out[packed ? permute(i) : i] = inputs[j] * scale * (1 + val(w[i]));
    }
}
// Each residual stream has its own RMS. Keep the BF16 boundary
// between injection and normalization, with no extra pass over memory.
__global__ void residual_norm(Workspace *__restrict__ w, const B *__restrict__ weight) {
    w = at(w);
    int t = threadIdx.x;
    int branch = blockIdx.x;
    int start = branch * 2048;
    float scale = 2 * bf(sigmoid(val(w->gates[branch]) * .25f));
    // Vectorize global traffic. Use shared memory to give the reduction
    // its original strided input and preserve its exact FP32 order.
    __shared__ float tile[2048];
    Vec8 a = reinterpret_cast<Vec8 *>(w->residual + start)[t];
    Vec8 b = reinterpret_cast<Vec8 *>(w->block)[t];
    Vec8 c = reinterpret_cast<const Vec8 *>(weight + start)[t];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        a.x[j] = val(a.x[j]) + bf(val(b.x[j]) * scale);
        tile[t * 8 + j] = val(a.x[j]);
    }
    reinterpret_cast<Vec8 *>(w->residual + start)[t] = a;
    __syncthreads();
    float sq = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float x = tile[t + 256 * j];
        sq += x * x;
    }
    float inv = rsqrtf(sum(sq) / 2048 + 1e-6f);
#pragma unroll
    for (int j = 0; j < 8; j++)
        w->normalized[start + permute(t * 8 + j)] = val(a.x[j]) * inv * (1 + val(c.x[j]));
}
// Share each 8192-wide weight row across multiple independent accumulators.
// The per-token FMA chain and warp reduction are unchanged.
template <int Group = 1, bool striped = false>
__global__ void hc_down(const B *x, const B *w, const B *injection, B *low, B *gates) {
    // A striped block assigns a whole warp to each verifier position.
    // They read the same weight row without serializing the FMA chains.
    static_assert(!striped || Group == 1);
    int row = striped ? blockIdx.x : (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= 260)
        return;
    const B *src = row < 256 ? w + row * 8192 : injection + (row - 256) * 8192;
    int lane = threadIdx.x % 32;
    int first = striped ? threadIdx.x / 32 : blockIdx.z * Group;
    float dot[Group] = {};
#pragma unroll (Group == 1 ? 32 : 4)
    for (int i = lane; i < 1024; i += 32) {
        Vec8 a = reinterpret_cast<const Vec8 *>(src)[i];
#pragma unroll
        for (int r = 0; r < Group; r++) {
            Vec8 b = reinterpret_cast<const Vec8 *>(at(x, first + r))[i];
#pragma unroll
            for (int j = 0; j < 8; j++)
                dot[r] = fmaf(val(a.x[j]), val(b.x[j]), dot[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Group; r++) {
        float y = warp_sum(dot[r]);
        if (!lane) {
            if (row < 256)
                at(low, first + r)[permute(row)] = silu(bf(y) * 0.25f);
            else
                at(gates, first + r)[row - 256] = y;
        }
    }
}
template <int N, int width = 8, int block = 128>
__global__ void hc_up(const B *low, const B *w, const B *normed, B *x) {
    int line = threadIdx.x / width, branch = line % 4, t = threadIdx.x % width;
    int i = blockIdx.x * (block / (width * 4)) + line / 4;
    int j = i + branch * 2048;
    float result[32 / width][N] = {};
#pragma unroll
    for (int l = 0; l < 32 / width; l++) {
        int lane = l * width + t;
        Vec8 weight = reinterpret_cast<const Vec8 *>(w + j * 256)[lane];
#pragma unroll
        for (int r = 0; r < N; r++) {
            Vec8 a = reinterpret_cast<const Vec8 *>(at(low, r))[lane];
#pragma unroll
            for (int u = 0; u < 8; u++)
                result[l][r] = fmaf(val(weight.x[u]), val(a.x[u]), result[l][r]);
        }
    }
    __shared__ float part[N][block / width];
#pragma unroll
    for (int r = 0; r < N; r++) {
#pragma unroll
        for (int d = 16 / width; d; d >>= 1)
            for (int z = 0; z < d; z++)
                result[z][r] += result[z + d][r];
        float y = result[0][r];
#pragma unroll
        for (int d = width / 2; d; d >>= 1)
            y += __shfl_down_sync(0xffffffff, y, d, width);
        if (!t)
            part[r][line] = bf(val(at(normed, r)[permute(j)]) * bf(sigmoid(bf(y))));
    }
    __syncthreads();
    constexpr int stride = block / (width * 4);
    if (threadIdx.x < stride * N) {
        int b = threadIdx.x % stride * 4, r = threadIdx.x / stride;
        at(x, r)[permute(blockIdx.x * stride + threadIdx.x % stride)] =
            (part[r][b] + part[r][b + 1] + part[r][b + 2] + part[r][b + 3]) * .25f;
    }
}
__global__ void inject(B *res, const B *block, const B *gates) {
    res = at(res);
    block = at(block);
    gates = at(gates);
    int i = blockIdx.x * 256 + threadIdx.x;
    float scale = 2 * bf(sigmoid(val(gates[i / 2048]) * 0.25f));
    res[i] = val(res[i]) + bf(val(block[i % 2048]) * scale);
}
__global__ void ple_gate(const B *q, const B *k, const B *v, B *out) {
    q = at(q);
    k = at(k);
    v = at(v);
    out = at(out);
    int start = blockIdx.x * 2048;
    float a = 0;
    for (int i = threadIdx.x; i < 2048; i += 256)
        a += bf(val(q[start + i]) * val(k[start + i]));
    float s = bf(bf(sum(a)) * rsqrtf(2048.f));
    float g = s == 0 ? 0.5f : bf(sigmoid(copysignf(bf(sqrtf(fmaxf(fabsf(s), 1e-6f))), s)));
    for (int i = threadIdx.x; i < 2048; i += 256)
        out[start + i] = g * val(v[i]);
}
// Fixed 4-tap causal filter. The dilation-3 PLE and dilation-1 GDN each
// keep only the preceding three taps per phase.
template <int dilation>
__global__ void conv(B *x, const B *w, B *history, const Step *step, B *res = nullptr,
                     const B *add = nullptr, int rows = 1, bool save = false) {
    if (blockIdx.z) {
        x = at(x);
        step = at(step);
        if (res)
            res = at(res);
        if (add)
            add = at(add);
    }
    history = state_slot(history, step->lane);
    // A partial verification leaves history in its prefix slot. Each
    // thread owns all taps of this channel, including any later overwrite.
    if (int slot = step->state_slot) {
        constexpr int channels = dilation == 1 ? 4096 : 8192;
        int i = blockIdx.x * 256 + threadIdx.x;
        for (int tap = 0; tap < 3 * dilation; tap++) {
            int index = tap * channels + i;
            history[index] = state_slot(history, slot)[index];
        }
    }
    for (int r = 0; r < rows; r++) {
        int pos = step->pos;
        constexpr int channels = dilation == 1 ? 4096 : 8192;
        int i = blockIdx.x * 256 + threadIdx.x;
        float a = 0;
        for (int j = 0; j < 3; j++) {
            int idx = ((pos + j * dilation) % (3 * dilation)) * channels + i;
            a += val(history[idx]) * val(w[i * 4 + j]);
        }
        a += val(x[i]) * val(w[i * 4 + 3]);
        history[pos % (3 * dilation) * channels + i] = x[i];
        if (save && r < rows - 1) {
            for (int tap = 0; tap < 3 * dilation; tap++) {
                int index = tap * channels + i;
                state_slot(history, step->rollback_offset + r + 1)[index] = history[index];
            }
        }
        if constexpr (dilation == 3)
            res[i] = val(res[i]) + bf(val(add[i]) + silu(bf(a)));
        else
            x[i] = silu(bf(a));
        x = at(x, 1);
        step = at(step, 1);
        if constexpr (dilation == 3) {
            res = at(res, 1);
            add = at(add, 1);
        }
    }
}

template <int heads = 32>
__global__ void delta(const B *qkv, const B *a, const B *b, const B *log_A, const B *dt, float *state,
                      B *y, int rows = 1, bool save = false, const Step *step = nullptr) {
    if (blockIdx.z) {
        qkv = at(qkv);
        a = at(a);
        b = at(b);
        y = at(y);
        step = at(step);
    }
    if (step)
        state = state_slot(state, step->lane);
    // One block per value head and tile of 32 value channels.
    int h = blockIdx.x / 4, j = blockIdx.x % 4 * 32 + threadIdx.x % 32;
    int lane = threadIdx.x / 32;
    int off = (h / 2) * 128;
    __shared__ float q[128], k[128], scratch[8][32];
    int t = threadIdx.x;
    float col[16];
    float *base = state + h * 128 * 128 + j;
    // All values of the selected column tile are read before the same
    // threads can overwrite the slot. No separate state copy is needed.
    float *initial = step ? state_slot(base, step->state_slot) : base;
#pragma unroll
    for (int i = 0; i < 16; i++)
        col[i] = initial[(i * 8 + lane) * 128];
    for (int row = 0; row < rows; row++) {
        if (t < 128) {
            q[t] = val(qkv[off + t]);
            k[t] = val(qkv[heads * 64 + off + t]);
        }
        __syncthreads();
        float qs = rsqrtf(sum(t < 128 ? q[t] * q[t] : 0.f) + 1e-6f);
        float ks = rsqrtf(sum(t < 128 ? k[t] * k[t] : 0.f) + 1e-6f);
        float u = val(a[h]) + val(dt[h]);
        float decay = expf(-expf(val(log_A[h])) * (fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)))));
        float beta = bf(sigmoid(val(b[h])));
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int r = i * 8 + lane;
            col[i] *= decay;
            dot += col[i] * (k[r] * ks);
        }
        scratch[lane][j % 32] = dot;
        __syncthreads();
        // Form the full prediction before subtraction. The recurrent
        // update rounds the outer product before adding it to the state.
        float prediction = 0;
        for (int i = 0; i < 8; i++)
            prediction += scratch[i][j % 32];
        float v = (val(qkv[heads * 128 + h * 128 + j]) - prediction) * beta;
        __syncthreads();
        float out = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int r = i * 8 + lane;
            col[i] += __fmul_rn(k[r] * ks, v);
            if (row == rows - 1)
                base[r * 128] = col[i];
            if (save && row < rows - 1)
                state_slot(base, (step ? step->rollback_offset : 0) + row + 1)[r * 128] = col[i];
            out += col[i] * ((q[r] * qs) * rsqrtf(128.f));
        }
        scratch[lane][j % 32] = out;
        __syncthreads();
        if (!lane) {
            float result = 0;
            for (int i = 0; i < 8; i++)
                result += scratch[i][j % 32];
            y[h * 128 + j] = result;
        }
        __syncthreads();
        qkv = at(qkv, 1);
        a = at(a, 1);
        b = at(b, 1);
        y = at(y, 1);
    }
}
// Transformers materializes the normalized vector and its product with
// the learned scale in BF16. The output gate itself is evaluated in FP32.
__device__ float gated_output(float x, float inv, float weight, float gate) {
    return bf(bf(x * inv) * weight) * sigmoid(gate);
}
__global__ void gated_norm(B *y, const B *w, const B *z, B *output, B *peer) {
    y = at(y);
    z = at(z);
    int t = threadIdx.x, i = blockIdx.x * 128 + t;
    float x = val(y[i]);
    float scale = rsqrtf(sum(x * x) / 128 + 1e-6f);
    B result = gated_output(x, scale, val(w[t]), val(z[i]));
    at(output)[permute(i)] = result;
    if (peer)
        at(peer)[permute(i)] = result;
}
__device__ int rotary_position(Position axes, int pos, int index) {
    if (axes.t < 0)
        return pos;
    int i = index % 32;
    return i % 3 == 1 ? axes.h : i % 3 == 2 ? axes.w : axes.t;
}
// Normalize and rotate the eight queries and one key in parallel.
// The key block also publishes the value. Draft repair needs only that block.
template <class KV>
__global__ void rope_kv(Workspace *w, const B *qw, const B *kw, KV *keys, KV *values) {
    w = at(w);
    int pos = w->step.pos;
    keys += w->step.base * 256;
    values += w->step.base * 256;
    int t = threadIdx.x;
    bool key = blockIdx.x == 0;
    B *row = key ? w->k : w->q + 512 * (blockIdx.x - 1);
    const B *weight = key ? kw : qw;
    if (key)
        values[pos * 256 + t] = KV(w->v[t]);
    float a = val(row[t]);
    float scale = rsqrtf(sum(a * a) / 256 + 1e-6f);
    __shared__ float v[256];
    v[t] = bf(a * scale * (1 + val(weight[t])));
    __syncthreads();
    float y = v[t];
    if (t < 64) {
        float angle = rotary_position(w->step.rope, pos, t) * powf(10000000.f, -float(t % 32) / 32.f);
        y = bf(y * bf(cosf(angle))) + bf((t < 32 ? -1.f : 1.f) * v[t ^ 32] * bf(sinf(angle)));
    }
    // Eight successive inputs of the reduction tree per lane.
    int offset = (t / 32) * 32 + (t % 4) * 8 + ((t % 32) / 4);
    // Preserve the usual BF16 boundary before long-context storage.
    if (key)
        keys[pos * 256 + offset] = KV(B(y));
    else
        row[offset] = y;
}
#include "sparse.cuh"

// On SM86 REDUX can select a maximum integer key across a warp.
// Round the projection before ranking, then resolve ties by expert ID.
__device__ void route(const float *logits, Routing *r) {
    int lane = threadIdx.x;
    if (lane >= 32)
        return;
    unsigned key[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float x = bf(logits[32 * j + lane]);
        unsigned bits = x == 0.f ? 0 : __float_as_uint(x);
        key[j] = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
    }
    float peak = 0, total = 0, mine = 0;
    int expert = 256;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        unsigned best = key[0];
#pragma unroll
        for (int j = 1; j < 8; j++)
            best = max(best, key[j]);
        best = __reduce_max_sync(0xffffffff, best);
        int id = 256;
#pragma unroll
        for (int j = 7; j >= 0; j--)
            if (key[j] == best)
                id = j * 32 + lane;
        id = __reduce_min_sync(0xffffffff, id);
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (j * 32 + lane == id)
                key[j] = 0;
        float v = __uint_as_float((best & 0x80000000u) ? best ^ 0x80000000u : ~best);
        if (!k)
            peak = v;
        float weight = expf(v - peak);
        total += weight;
        if (lane == k) {
            expert = id;
            mine = weight;
        }
    }
    // Eager MoE accumulates BF16 results in ascending expert order.
    // Assign each winning lane its slot before dispatching either rank.
    int slot = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        slot += __shfl_sync(0xffffffff, expert, j) < expert;
    if (lane < 8) {
        r->id[slot] = expert;
        r->weight[slot] = bf(mine / total);
    }
}
// The shared down projection is independent of the selected experts.
// Run the routing warps alongside it in the same grid.
template <int N> __global__ void route_shared(Workspace *w, const B *down) {
    if (blockIdx.x < N) {
        route(w[blockIdx.x].scores, &w[blockIdx.x].routing);
        return;
    }
    int row = (blockIdx.x - N) * 8 + threadIdx.x / 32;
    float y[N];
    dot_rows<512>(down + row * 512, w->shared_act, y);
    if (threadIdx.x % 32 == 0)
        for (int r = 0; r < N; r++)
            w[r].shared[row] = y[r];
}
struct Packed {
    const unsigned *w, *params;
};
template <int bits> __device__ unsigned unpack(const unsigned *words, int index, int stride) {
    int word = index * bits / 32, shift = index * bits % 32;
    unsigned x = words[word * stride] >> shift;
    if (shift + bits > 32)
        x |= words[(word + 1) * stride] << (32 - shift);
    return x & ((1u << bits) - 1);
}
// In each 256-column tile, lane l owns l, l+32, ..., l+224.
// Transpose integer bits once at upload. The high bit plane of an INT5
// tile uses the final 32 bytes. No padding or extra allocation is needed.
template <int bits> __global__ void pack_tiles(unsigned *words, int count) {
    int tile_id = blockIdx.x * 8 + threadIdx.x / 32;
    if (tile_id >= count)
        return;
    unsigned *base = words + tile_id * (bits * 8);
    int lane = threadIdx.x % 32;
    unsigned low = 0, high = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned q = unpack<bits>(base, lane + 32 * j, 1);
        low |= (q & 15u) << (4 * (j / 2) + 16 * (j % 2));
        high |= (q >> 4) << (j / 2 + 4 * (j % 2));
    }
    __syncwarp();
    base[lane] = low;
    if constexpr (bits == 5)
        reinterpret_cast<unsigned char *>(base + 32)[lane] = high;
}
template <int bits>
__global__ void pack_params(unsigned *output, const unsigned *zero, const B *scale, int groups, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int idx = i / groups;
    int column = i % groups;
    int row = idx % n;
    int base = (idx / n) * (n * bits / 32) * groups;
    unsigned zp = unpack<bits>(zero + base + column, row, groups);
    output[i] = (unsigned(__bfloat16_as_ushort(scale[i])) << 16) | (0x4300u + zp);
}
template <int G> struct alignas(G * 4) Params {
    unsigned pair[G];
};
template <int bits, int group>
__device__ __forceinline__ float tile_dot(const unsigned *tile, const unsigned *meta, const B *input,
                                          float dot, int lane) {
    constexpr int G = 256 / group;
    auto m = *reinterpret_cast<const Params<G> *>(meta);
    Vec8 activation = reinterpret_cast<const Vec8 *>(input)[lane];
    unsigned low = tile[lane], high = 0;
    if constexpr (bits == 5)
        high = reinterpret_cast<const unsigned char *>(tile + 32)[lane];
#pragma unroll
    for (int j = 0; j < G; j++) {
        auto bias = __bfloat162bfloat162(__ushort_as_bfloat16(m.pair[j]));
        auto factor = __bfloat162bfloat162(__ushort_as_bfloat16(m.pair[j] >> 16));
#pragma unroll
        for (int t = 0; t < group / 32; t += 2) {
            int k = j * (group / 32) + t;
            unsigned fields = (low >> (2 * k)) & 0x000f000fu;
            if constexpr (bits == 5) {
                unsigned plane = high >> (k / 2);
                fields |= ((plane & 1) << 4) | ((plane & 16) << 16);
            }
            fields |= 0x43004300u;
            __nv_bfloat162 pair;
            memcpy(&pair, &fields, sizeof(fields));
            auto w = __hmul2(__hsub2(pair, bias), factor);
            dot = fmaf(val(w.x), val(activation.x[k]), dot);
            dot = fmaf(val(w.y), val(activation.x[k + 1]), dot);
        }
    }
    return dot;
}
template <int bits, int group, bool down>
__global__ void expert(Packed p, const B *x, const Routing *r, B *activated, float *partial,
                       float *peer = nullptr) {
    x = at(x);
    r = at(r);
    constexpr int n = down ? 2048 : 512, d = down ? 256 : 2048, groups = d / group;
    constexpr int width = down ? 8 : 32;
    int slot = blockIdx.y, row = (blockIdx.x * blockDim.x + threadIdx.x) / width,
        lane = threadIdx.x % width;
    int expert_id = r->id[slot], idx = expert_id * n + row;
    auto w = p.w + idx * (d * bits / 32);
    auto z = p.params + idx * groups;
    const B *input = x + (down ? slot * d : 0);
    float dot = 0;
    if constexpr (down) {
        // Retain the original warp tree's first two additions per thread.
        float part[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            part[j] = tile_dot<bits, group>(w, z, input, 0.f, lane + 8 * j);
        dot = (part[0] + part[2]) + (part[1] + part[3]);
        for (int d = 4; d; d >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, d, 8);
    } else {
        constexpr int unroll = bits == 5 ? 8 : 4;
#pragma unroll unroll
        for (int i = 0; i < d; i += 256)
            dot = tile_dot<bits, group>(w + i * bits / 32, z + i / group, input + i, dot, lane);
        dot = warp_sum(dot);
    }
    if constexpr (down) {
        __shared__ float out[16];
        if (!lane)
            out[threadIdx.x / width] = dot;
        __syncthreads();
        if (threadIdx.x < 16) {
            int i = slot * n + blockIdx.x * 16 + threadIdx.x;
            at(partial)[i] = out[threadIdx.x];
            if (peer)
                at(peer)[i] = out[threadIdx.x];
        }
    } else if (!lane)
        at(activated)[slot * n + row] = dot;
}
__global__ void swiglu(const B *pair, B *out, int width) {
    pair = at(pair);
    out = at(out);
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = i / width * width * 2 + i % width;
    out[permute(i)] = silu(val(pair[j])) * val(pair[j + width]);
}
__global__ void combine(const float *local, const float *other, const Routing *r, const B *shared,
                        const B *gate, B *out) {
    local = at(local);
    other = at(other);
    r = at(r);
    shared = at(shared);
    gate = at(gate);
    out = at(out);
    int i = blockIdx.x * 256 + threadIdx.x;
    float result = 0;
    for (int j = 0; j < 8; j++) {
        int o = j * 2048 + i;
        result = bf(result + bf(bf(local[o] + other[o]) * r->weight[j]));
    }
    out[i] = bf(result) + bf(val(shared[i]) * bf(sigmoid(val(*gate))));
}

// Each rank retains the best 32 logits per tile. No discarded entry can
// enter a global top-k of at most 32. Ties retain ascending vocabulary ID.
__global__ void local_top(const float *logits, Candidate *out, int base, bool mapped = false,
                          const Step *steps = nullptr, int width = vocab / 2) {
    logits = at(logits);
    out = mapped ? out + blockIdx.z * (vocab * sizeof(float) / sizeof(Candidate)) : at(out);
    int start = blockIdx.x * tile;
    if (start >= width && start < vocab / 2 - draft_tail) {
        // merge_tiles reads every tile head and rejects infinities. Never
        // expose stale scores from a previous, larger projection.
        if (threadIdx.x < keep)
            out[blockIdx.x * keep + threadIdx.x] = {-FLT_MAX, base + start + int(threadIdx.x)};
        return;
    }
    if (base && start < width)
        base = width;
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage temp;
    float values[4];
    int ids[4];
    bool invalid = false;
    // Four consecutive IDs per lane, always inside a single aligned word.
    // Apply the original FP32 subtraction before truncating the sorted tile.
    // With no penalty, the ordinary graph reads only its on-device step.
    float amount = steps ? at(steps)->presence : 0.f;
    int first = blockIdx.x * tile + threadIdx.x * 4;
    unsigned bits = 0;
    if (amount && first < vocab / 2)
        bits = at(steps)->seen[(base + first) / 32] >> (first % 32);
    for (int i = 0; i < 4; i++) {
        int j = blockIdx.x * tile + threadIdx.x * 4 + i;
        ids[i] = j + base;
        values[i] = j < vocab / 2 ? logits[j] : -INFINITY;
        if (bits & (1u << i))
            values[i] = __fsub_rn(values[i], amount);
        invalid |= j < vocab / 2 && !isfinite(values[i]);
    }
    int bad = __syncthreads_or(invalid);
    Sort(temp).SortDescending(values, ids);
    if (threadIdx.x < keep / 4)
        for (int i = 0; i < 4; i++)
            out[blockIdx.x * keep + threadIdx.x * 4 + i] = {bad ? NAN : values[i], ids[i]};
}
// The native draft layer uses BF16 experts. Its embedding is combined
// with the target's four residual streams before the draft attention.
__global__ void draft_norm(Workspace *w, TokenTable embeddings, const B *en, const B *hn, bool propose) {
    auto row = at(w);
    int t = threadIdx.x;
    int source = row->step.source;
    bool embedding = blockIdx.x == 0;
    if (embedding && !en) {
        const B *src = embeddings[row->step.next];
        for (int i = t; i < 2048; i += 256)
            row->ple[i] = src[i];
        return;
    }
    const B *x = embedding                ? embeddings[row->step.next]
                 : propose && source >= 0 ? w[source].target
                                          : row->residual;
    int width = embedding ? 2048 : 8192;
    float a = 0;
    for (int i = t; i < width; i += 256)
        a += val(x[i]) * val(x[i]);
    float inv = rsqrtf(sum(a) / width + 1e-6f);
    B *y = embedding ? row->ple : row->normalized;
    const B *weights = embedding ? en : hn;
    for (int i = t; i < width; i += 256)
        y[permute(i)] = val(x[i]) * inv * (1 + val(weights[i]));
}
// Build only the scalar projection. Tensor Core prefill has its own
// accumulation order and continues to consume the original embeddings.
__global__ void normalize_tokens(const B *tokens, const B *en, B *scratch) {
    int t = threadIdx.x;
    const B *x = tokens + blockIdx.x * 2048;
    float a = 0;
    for (int i = t; i < 2048; i += 256)
        a += val(x[i]) * val(x[i]);
    float inv = rsqrtf(sum(a) / 2048 + 1e-6f);
    for (int i = t; i < 2048; i += 256)
        scratch[blockIdx.x * 2048 + permute(i)] = val(x[i]) * inv * (1 + val(en[i]));
}
__global__ void project_tokens(const B *normalized, const B *matrix, B *output) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    float e[1];
    dot_rows<2048, 1>(matrix + row * 2048, normalized + blockIdx.y * 2048, e);
    if (threadIdx.x % 32 == 0)
        output[blockIdx.y * 2048 + row] = B(e[0]);
}
// Verification rebuilds draft KV for multiple positions. Keep each
// projected row in registers and share the two matrices across positions.
template <int N> __global__ void draft_input(Workspace *w, const B *fe, const B *fh) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    float e[N], h[N][4] = {};
    if (fe)
        dot_rows<2048, N>(fe + row * 2048, w->ple, e);
#pragma unroll 2
    for (int i = lane; i < 256; i += 32) {
        Vec8 weight = reinterpret_cast<const Vec8 *>(fh + row * 2048)[i];
#pragma unroll
        for (int r = 0; r < N; r++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                Vec8 input = reinterpret_cast<const Vec8 *>(w[r].normalized + j * 2048)[i];
#pragma unroll
                for (int k = 0; k < 8; k++)
                    h[r][j] = fmaf(val(weight.x[k]), val(input.x[k]), h[r][j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < N; r++) {
        if (!fe && !lane)
            e[r] = val(w[r].ple[row]);
        for (int j = 0; j < 4; j++) {
            float v = warp_sum(h[r][j]);
            if (!lane)
                w[r].residual[j * 2048 + row] = bf(e[r]) + bf(v);
        }
    }
}
template <bool down>
__global__ void draft_expert(Workspace *w, const B *matrix, float *peer = nullptr) {
    constexpr int n = down ? 2048 : 512, d = down ? 256 : 2048;
    int slot = blockIdx.y;
    if constexpr (down) {
        int lane = threadIdx.x % 8;
        int i = blockIdx.x * 16 + threadIdx.x / 8;
        auto weights = reinterpret_cast<const Vec8 *>(matrix + (w->routing.id[slot] * n + i) * d);
        auto activation = reinterpret_cast<const Vec8 *>(w->activated + slot * d);
        float part[4] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            Vec8 a = activation[lane + j * 8], b = weights[lane + j * 8];
#pragma unroll
            for (int k = 0; k < 8; k++)
                part[j] = fmaf(val(b.x[k]), val(a.x[k]), part[j]);
        }
        float dot = (part[0] + part[2]) + (part[1] + part[3]);
        for (int stride = 4; stride; stride >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, stride, 8);
        __shared__ float out[16];
        if (!lane)
            out[threadIdx.x / 8] = dot;
        __syncthreads();
        if (threadIdx.x < 16) {
            int offset = slot * n + blockIdx.x * 16 + threadIdx.x;
            w->partial[0][offset] = out[threadIdx.x];
            if (peer)
                peer[offset] = out[threadIdx.x];
        }
    } else {
        int i = blockIdx.x * 8 + threadIdx.x / 32;
        float y[1];
        dot_rows<d, 1>(matrix + (w->routing.id[slot] * n + i) * d, w->x, y);
        if (threadIdx.x % 32 == 0)
            w->pair[slot * n + i] = y[0];
    }
}
} // namespace cordite
