__global__ void copy_proj(const B *local, B *peer) {
    int t = threadIdx.x;
    if (t < 128)
        reinterpret_cast<Vec8 *>(token_row(peer))[t] =
            reinterpret_cast<const Vec8 *>(token_row(local))[t];
}
__global__ void apply_shared(Workspace *w) {
    w = token_row(w);
    int i = threadIdx.x + 256 * blockIdx.x;
    w->shared_act[i] = silu(val(w->high[512 + i])) * val(w->high[i]);
    if (!i)
        w->shared_gate = w->high[1024];
}
__global__ void prep_low(Workspace *w, bool fused) {
    w = token_row(w);
    int i = threadIdx.x;
    if (fused && i < 4)
        w->gates[i] = w->high[256 + i];
    w->low[i] = silu(val(w->high[i]) * .25f);
}
__global__ void mix_high(Workspace *w, Workspace *peer) {
    w = token_row(w);
    int i = blockIdx.x * 256 + threadIdx.x;
    float total = 0;
    __shared__ __align__(16) B out[256];
    for (int j = i; j < 8192; j += 2048)
        total += bf(val(w->normalized[j]) * bf(sigmoid(val(w->high[j]))));
    out[threadIdx.x] = total * .25f;
    __syncthreads();
    if (threadIdx.x < 32) {
        Vec8 data = reinterpret_cast<Vec8 *>(out)[threadIdx.x];
        reinterpret_cast<Vec8 *>(w->x + 256 * blockIdx.x)[threadIdx.x] = data;
        if (peer)
            reinterpret_cast<Vec8 *>(token_row(peer)->x + 256 * blockIdx.x)[threadIdx.x] = data;
    }
}
__global__ void route_prefill(Workspace *w) {
    w = token_row(w);
    route(w->scores, &w->routing);
}
struct Routes {
    int slots[batch_rows];
    int owners[batch_rows], count[256], list[256][batch_rows], ntiles;
    int2 jobs[batch_rows / 2 + 256];
};
// Pair rows from opposite halves and pick exactly half the shared work
// per rank. Sort by number of odd experts, then original row. The latter
// keeps ties close to the next residual consumer. Each device computes
// the same permutation locally. Never change the eight-term sum order.
__global__ void assign_shared(Workspace *w, Routes *routes, int half) {
    using Sort = cub::BlockRadixSort<unsigned, 256, 1>;
    __shared__ typename Sort::TempStorage storage;
    int t = threadIdx.x, first = blockIdx.x * 128;
    auto index = [&](int i) { return first + i % 128 + (i / 128) * half; };
    auto &rt = w[index(t)].routing;
    unsigned odd = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        odd += rt.id[i] & 1;
    unsigned key[1] = {odd * 256 + t};
    Sort(storage).Sort(key, 0, 12);
    int row = index(key[0] & 255), owner = t / 128, slot = first + t % 128;
    routes->owners[row] = owner;
    routes->slots[row] = slot;
}
// Each warp reads a complete 256-element tile before replacing it.
// Export the shared expert's input in checkpoint order from the same read.
__global__ void pack_routed(Workspace *w, const Routes *routes, int rank) {
    int row = blockIdx.x, t = threadIdx.x, lane = t % 32, first = t / 32 * 256;
    auto x = w[row].x;
    Vec8 v;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v.x[j] = x[first + j * 32 + lane];
    __syncwarp();
    reinterpret_cast<Vec8 *>(x)[t] = v;
    if (routes && routes->owners[row] == rank)
        store_columns(w[routes->slots[row]].y + first, v);
}
__global__ void classify(Workspace *w, Routes *s, int rank, bool prepared = false) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int expert = w[i / 8].routing.id[i % 8];
    if (!prepared && i % 8 == 0) {
        int odd = 0;
        for (int j = 0; j < 8; j++)
            odd += w[i / 8].routing.id[j] & 1;
        s->owners[i / 8] = odd > 4 || (odd == 4 && ((i / 8) & 1));
    }
    if ((expert & 1) != rank)
        return;
    s->list[expert][atomicAdd(&s->count[expert], 1)] = i;
}
__global__ void plan_routes(Routes *s) {
    int i = threadIdx.x;
    int n = (s->count[i] + 31) / 32;
    if (n) {
        int j = atomicAdd(&s->ntiles, n);
        for (int k = 0; k < n; k++)
            s->jobs[j + k] = make_int2(i, 32 * k);
    }
}
__device__ __forceinline__ void mma16(float4 &c, unsigned x, unsigned y, unsigned z, unsigned w,
                                      unsigned lo, unsigned hi) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(x), "r"(y), "r"(z), "r"(w), "r"(lo), "r"(hi));
}
template <int bits, bool paired_plane = false>
__device__ __forceinline__ unsigned unpack2(unsigned lo, unsigned hi, int index, unsigned params) {
    unsigned fields = (lo >> (4 * index)) & 0x000f000fu;
    if constexpr (bits == 5 && paired_plane) {
        // hi is one byte. Duplicate it 12 bits apart so bits i and i+4
        // reach bit 4 of each 16-bit field with a single shift and mask.
        fields |= ((hi * 0x1001u) << (4 - index)) & 0x00100010u;
    } else if constexpr (bits == 5) {
        unsigned plane = hi >> index;
        fields |= ((plane & 1) << 4) | ((plane & 16) << 16);
    }
    fields |= 0x43004300u;
    auto bias = __bfloat162bfloat162(__ushort_as_bfloat16(params));
    auto factor = __bfloat162bfloat162(__ushort_as_bfloat16(params >> 16));
    __nv_bfloat162 pair;
    memcpy(&pair, &fields, 4);
    pair = __hmul2(__hsub2(pair, bias), factor);
    memcpy(&fields, &pair, 4);
    return fields;
}
// Update the three history slots only after all rows have consumed them.
__global__ void batch_history(Workspace *w, B *history, int rows) {
    int i = blockIdx.x * 256 + threadIdx.x;
    auto row = w + rows - 3 + blockIdx.z;
    history[(row->step.pos % 3) * 4096 + i] = row->q[i];
}
// Two consecutive value heads share normalized queries and keys.
// Align each record to preserve the segment boundary across rows.
struct alignas(128) DeltaRow {
    float4 q4[32], k4[32];
    float v[2][128];
    float decay[2], beta[2];
};
__global__ void delta_prepare(Workspace *w, const B *log_A, const B *dt, DeltaRow *data,
                              const B *kernel, const B *history) {
    int h = blockIdx.x, t = threadIdx.x;
    w = token_row(w);
    auto &row = data[h * batch_rows + blockIdx.z];
    int off = h * 128 + t;
    auto conv_at = [&](int i) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int delta = j - 3;
            B a = int(blockIdx.z) + delta >= 0 ? w[delta].q[i]
                                               : history[(w->step.pos + j) % 3 * 4096 + i];
            sum += val(a) * val(kernel[i * 4 + j]);
        }
        return silu(bf(sum));
    };
    float q = conv_at(off), k = conv_at(1024 + off);
    float qs = rsqrtf(sum(q * q) + 1e-6f);
    float ks = rsqrtf(sum(k * k) + 1e-6f);
    // Eight adjacent float4 reads span a 128-byte segment per warp.
    int dst = t / 32 * 32 + (t % 8) * 4 + (t % 32) / 8;
    reinterpret_cast<float *>(row.q4)[dst] = (q * qs) * rsqrtf(128.f);
    reinterpret_cast<float *>(row.k4)[dst] = k * ks;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int vhead = 2 * h + k;
        row.v[k][t] = conv_at(2048 + vhead * 128 + t);
        if (!t) {
            float u = val(w->q[6144 + vhead]) + val(dt[vhead]);
            row.decay[k] = expf(-expf(val(log_A[vhead])) * (fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)))));
            row.beta[k] = bf(sigmoid(val(w->q[6160 + vhead])));
        }
    }
}
__device__ int majority(const Routing &rt) {
    int n = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        n += rt.id[i] & 1;
    return n > 4 || (n == 4 && (blockIdx.z & 1));
}
__global__ void owner_combine(Workspace *local, Workspace *other, int rank, bool split,
                              const Routes *routes) {
    int row = blockIdx.z;
    int owner = routes ? routes->owners[row] : majority(local[row].routing);
    if (owner != rank)
        return;
    auto &sh = local[routes ? routes->slots[row] : row];
    local = token_row(local);
    other = token_row(other);

    int i = blockIdx.x * 256 + threadIdx.x;
    float result = 0;
    for (int j = 0; j < 8; j++)
        result = bf(result + bf(val(reinterpret_cast<B *>(local->other)[j * 2048 + i]) *
                                local->routing.weight[j]));
    B value = bf(result) + bf(val(sh.shared[i]) * bf(sigmoid(val(sh.shared_gate))));
    if (!split || rank == int(blockIdx.z) / (int(gridDim.z) / 2))
        local->block[i] = value;
    if (!split || rank != int(blockIdx.z) / (int(gridDim.z) / 2))
        other->block[i] = value;
}
__global__ void publish_gated(Workspace *w, const B *weight, B *out, B *peer, int id) {
    // Alternate local and remote rows so NVLink stores are spread over
    // the entire launch. Both halves keep their original row numbers.
    int half_rows = gridDim.z / 2;
    int row = id < 0 ? int(blockIdx.z) : int(blockIdx.z / 2) + (blockIdx.z % 2) * half_rows;
    w += row;
    int t = threadIdx.x, i = blockIdx.x * 256 + t;
    __shared__ float sq[8], inv[2];
    __shared__ __align__(16) B tile[256];
    float x = val(w->v[i]);
    float z = val(w->q[4096 + i]);
    float total = warp_sum(x * x);
    if (t % 32 == 0)
        sq[t / 32] = total;
    __syncthreads();
    int half = t / 128;
    if (t % 128 < 32) {
        float s = warp_sum(t % 32 < 4 ? sq[half * 4 + t % 32] : 0.f);
        if (t % 32 == 0)
            inv[half] = rsqrtf(s / 128.f + 1e-6f);
    }
    __syncthreads();
    tile[t] = gated_output(x, inv[half], val(weight[t % 128]), z);
    __syncthreads();
    if (t < 32) {
        auto v = reinterpret_cast<Vec8 *>(tile)[t];
        int word = blockIdx.x * 32 + t;
        if (id < 0 || id == row / half_rows)
            reinterpret_cast<Vec8 *>(token_row(out, row))[word] = v;
        if (id < 0 || id != row / half_rows)
            reinterpret_cast<Vec8 *>(token_row(peer, row))[word] = v;
    }
}
// 32 adjacent rows per warp, sharing the 16 causal index keys.
// Use consecutive K groups just as in a row-major BF16 GEMM.
template <int pairs> __global__ void causal_index(Workspace *w, const B *keys) {
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int base = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    auto row = w + blockIdx.z * 2 * pairs;
    keys += row->step.base * 32;
    int count = (row[2 * pairs - 1].step.pos + 1) / 4;
    if (base >= count || count <= block_budget)
        return;
    int j = base + g;
    const auto key_a = reinterpret_cast<const unsigned *>(keys) + 64 * (j < count ? j : 0);
    const auto key_b = reinterpret_cast<const unsigned *>(keys) + 64 * (j + 8 < count ? j + 8 : 0);
    float4 acc[pairs] = {};
#pragma unroll
    for (int k = 0; k < 64; k += 8) {
        unsigned a0 = key_a[k + t], a1 = key_a[k + t + 4], b0 = key_b[k + t], b1 = key_b[k + t + 4];
#pragma unroll
        for (int i = 0; i < pairs; i++) {
            const auto q =
                reinterpret_cast<const unsigned *>(row[2 * i + g / 4].sparse.qk) + 64 * (g % 4);
            mma16(acc[i], a0, b0, a1, b1, q[k + t], q[k + t + 4]);
        }
    }
#pragma unroll
    for (int i = 0; i < pairs; i++) {
        auto v = acc[i];
        float x = fmaxf(v.x, 0.f), z = fmaxf(v.z, 0.f);
        float y = fmaxf(v.y, 0.f), u = fmaxf(v.w, 0.f);
        float x2 = __shfl_xor_sync(~0u, x, 1), z2 = __shfl_xor_sync(~0u, z, 1);
        float y2 = __shfl_xor_sync(~0u, y, 1), u2 = __shfl_xor_sync(~0u, u, 1);
        if (t % 2 == 0) {
            auto out = row + 2 * i + t / 2;
            int n = (out->step.pos + 1) / 4;
            if (j < n)
                out->sparse.relevance[j] = (x + y + x2 + y2) * rsqrtf(128.f);
            if (j + 8 < n)
                out->sparse.relevance[j + 8] = (z + u + z2 + u2) * rsqrtf(128.f);
        }
    }
}

// Only the ID lists are shared. Projections and compressed key history
// stay replicated so scalar decode and draft repair keep their original ABI.
__global__ void publish_selection(const Workspace *local, Workspace *peer) {
    static_assert(block_budget == 128 * 4 && offsetof(SparseWorkspace, selected) % 16 == 0);
    auto &src = local[blockIdx.x];
    if ((src.step.pos + 1) / 4 <= block_budget)
        return;
    reinterpret_cast<int4 *>(peer[blockIdx.x].sparse.selected)[threadIdx.x] =
        reinterpret_cast<const int4 *>(src.sparse.selected)[threadIdx.x];
}
