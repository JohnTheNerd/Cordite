// Included by kernels.cuh. A block of four completed keys competes for one
// of 512 slots. The unfinished causal tail is always visible.
// Stage all new positions together. Rolled-back suffixes are overwritten
// before the next group can become visible. Only complete groups are read.
__global__ void stage_index(const B *qk, IndexState *state, const Step *step) {
    state=state_slot(state,at(step)->lane);
    state->pending[at(step)->pos % IndexState::capacity][threadIdx.x] = at(qk)[512 + threadIdx.x];
}
__global__ void index_project(B *qk, IndexState *state, B *compressed, const B *qw, const B *kw,
                              const Step *step) {
    state=state_slot(state,at(step)->lane);
    compressed+=at(step)->base*32;
    qk = at(qk);
    int h = blockIdx.x, t = threadIdx.x, pos = at(step)->pos;
    bool key = h == 4;
    float a = val(qk[h * 128 + t]);
    if (key) {

        if (pos % 4 != 3)
            return;
        float pooled = 0;
        for (int i = 0; i < 4; i++)
            pooled += val(state->pending[(pos - 3 + i) % IndexState::capacity][t]);
        a = bf(pooled / 4);
        pos -= 3;
    }
    float scale = rsqrtf(sum(a * a) / 128 + 1e-6f);
    __shared__ float v[128];
    v[t] = bf(a * scale * (1 + val((key ? kw : qw)[t])));
    __syncthreads();
    float y = v[t];
    if (t < 64) {
        float angle = rotary_position(key ? at(step)->group : at(step)->rope,pos,t) * powf(10000000.f, -float(t % 32) / 32.f);
        y = y * cosf(angle) + (t < 32 ? -1.f : 1.f) * v[t ^ 32] * sinf(angle);
    }
    if (key)
        compressed[(pos / 4) * 128 + t] = y;
    else
        qk[h * 128 + t] = y;
}
__global__ void score_blocks(SparseWorkspace *s, const B *keys, const Step *step) {
    s = at(s);
    step = at(step);
    keys+=step->base*32;
    int count = (step->pos + 1) / 4;
    if (count <= block_budget)
        return;
    int lane = threadIdx.x % 32;
    for (int i = blockIdx.x * 8 + threadIdx.x / 32; i < count; i += gridDim.x * 8) {
        float score = 0;
        for (int h = 0; h < 4; h++) {
            float dot = 0;
            for (int j = lane; j < 128; j += 32)
                dot += val(keys[i * 128 + j]) * val(s->qk[h * 128 + j]);
            score += fmaxf(0.f, warp_sum(dot));
        }
        if (!lane)
            s->relevance[i] = score * rsqrtf(128.f);
    }
}
// Verification positions share a prefix and its compressed keys. Load
// each key once per warp. Preserve the four-term FMA chain, warp sum,
// head order and independent causal boundary for every query.
template <int N>
__global__ void score_verify(Workspace *w, const B *keys) {
    static_assert(N >= 2 && N <= max_verify);
    int lane = threadIdx.x % 32;
    int first = blockIdx.x * 4 + threadIdx.x / 32;
    int count = (w[N - 1].step.pos + 1) / 4;
    if (count <= block_budget || first >= count)
        return;
    keys += w->step.base * 32;
    for (int i = first; i < count; i += gridDim.x * 4) {
        float key[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            key[j] = val(keys[i * 128 + 32 * j + lane]);
#pragma unroll
        for (int r = 0; r < N; ++r) {
            int visible = (w[r].step.pos + 1) / 4;
            if (i >= visible || visible <= block_budget)
                continue;
            float score = 0;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot = fmaf(key[j], val(w[r].sparse.qk[h * 128 + 32 * j + lane]), dot);
                score += fmaxf(0.f, warp_sum(dot));
            }
            if (!lane)
                w[r].sparse.relevance[i] = score * rsqrtf(128.f);
        }
    }
}
// Keep one query per warp across its key scan. Neighbouring blocks
// process the same keys for different queries, with independent bounds.
// Accumulate all four heads in parallel and preserve the reference
// reduction tree and the serial sum of the four rectified scores.
__global__ void scan_keys(Workspace *rows, const B *keys) {
    auto &w = rows[blockIdx.x];
    int count = (w.step.pos + 1) / 4;
    int first = blockIdx.y * 4 + threadIdx.x / 32;
    if (count <= block_budget || first >= count)
        return;
    keys += w.step.base * 32;
    int lane = threadIdx.x % 32;
    float query[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            query[h][j] = val(w.sparse.qk[128 * h + 32 * j + lane]);
#pragma unroll 2
    for (int i = first; i < count; i += gridDim.y * 4) {
        float dot[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float key = val(keys[i * 128 + 32 * j + lane]);
#pragma unroll
            for (int h = 0; h < 4; ++h)
                dot[h] = fmaf(query[h][j], key, dot[h]);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
#pragma unroll
            for (int h = 0; h < 4; ++h)
                dot[h] += __shfl_down_sync(0xffffffff, dot[h], d);
        float score = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h)
            score += fmaxf(0.f, dot[h]);
        if (!lane)
            w.sparse.relevance[i] = score * rsqrtf(128.f);
    }
}

// Merge the current winners with a new tile. Stable sorting preserves the
// lower block index on equal scores across passes. Larger tiles amortize
// sorting the winners again at long sequence lengths.
template <int items> __device__ void select_tiles(SparseWorkspace *s, int count) {
    constexpr int stride = 256 * items - block_budget;
    using Sort = cub::BlockRadixSort<float, 256, items, int>;
    __shared__ typename Sort::TempStorage temp;
    float scores[items];
    int ids[items];
    int t = threadIdx.x;
    for (int start = 0; start + block_budget < count; start += stride) {
#pragma unroll
        for (int j = 0; j < items; j++) {
            int slot = t * items + j;
            if (start && slot < block_budget)
                continue;
            int i = start + slot;
            scores[j] = i < count ? s->relevance[i] : -INFINITY;
            ids[j] = i;
        }
        Sort(temp).SortDescending(scores, ids);
        __syncthreads();
    }
    if (t < block_budget / items)
        for (int j = 0; j < items; j++)
            s->selected[t * items + j] = ids[j];
}
__global__ void select_blocks(SparseWorkspace *s, const Step *step) {
    int count = (at(step)->pos + 1) / 4;
    if (count > 1024)
        select_tiles<16>(at(s), count);
    else if (count > block_budget)
        select_tiles<4>(at(s), count);
}
// Histogram discards only scores strictly below the cutoff bucket.
// If a bucket spans too many winners, fall back to the full stable sort.
// Nonnegative QSA relevance makes exponent/mantissa buckets monotone.
// Keep ties in input order when gathering and use the original FP32 scores.
__global__ void select_medium(SparseWorkspace *s, const Step *step) {
    constexpr int nt = 256, items = 20;
    s = at(s);
    int count = (at(step)->pos + 1) / 4;
    if (count <= block_budget)
        return;
    if (count > 5120) {
        select_tiles<16>(s, count);
        return;
    }
    using Scan = cub::BlockScan<int, nt>;
    using Sort = cub::BlockRadixSort<float, nt, 1024 / nt, int>;
    using Load = cub::BlockLoad<float, nt, items, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
    __shared__ union {
        typename Load::TempStorage load;
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
    } tmp;
    __shared__ int bins[256], ids[1024], cutoff, size;
    const int t = threadIdx.x;
    bins[t] = 0;
    if (count <= 1024) {
        float scores[4];
        int chosen[4];
        for (int i = 0; i < 4; ++i) {
            int ix = t * 4 + i;
            chosen[i] = ix;
            scores[i] = ix < count ? s->relevance[ix] : -INFINITY;
        }
        Sort(tmp.sort).SortDescending(scores, chosen);
        if (t < 128)
            for (int i = 0; i < 4; ++i)
                s->selected[t * 4 + i] = chosen[i];
        return;
    }
    float keys[items];
    __syncthreads();
    Load(tmp.load).Load(s->relevance, keys, count, -1.f);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < items; i++) {
        int b = max(0, min(255, (__float_as_int(keys[i]) >> 19) - (121 << 4)));
        if (b > 0)
            atomicAdd(&bins[b], 1);
    }
    __syncthreads();
    int before = 0;
    int b = 255 - t;
    int mass = bins[b];
    Scan(tmp.scan).ExclusiveSum(mass, before);
    if ((before < 512 && before + mass >= 512) || (b == 0 && before < 512)) {
        cutoff = b;
        size = b == 0 ? count : before + mass;
    }
    __syncthreads();
    if (size > 1024) {
        // Stable merge for a wide cutoff bin or an all-zero row.
        select_tiles<16>(s, count);
        return;
    }
    int threshold = (cutoff + (121 << 4)) << 19;
    unsigned keep = 0;
#pragma unroll
    for (int j = 0; j < items; j++)
        if (__float_as_int(keys[j]) >= threshold)
            keep |= 1u << j;
    Scan(tmp.scan).ExclusiveSum(__popc(keep), before);
    for (int i = 0; i < items; i++)
        if ((keep >> i) & 1)
            ids[before++] = t * items + i;
    __syncthreads();
    int chosen[1024 / nt];
    float scores[1024 / nt];
#pragma unroll
    for (int i = 0; i < 1024 / nt; i++) {
        int idx = t * (1024 / nt) + i;
        chosen[i] = idx < size ? ids[idx] : 0;
        scores[i] = idx < size ? s->relevance[chosen[i]] : -INFINITY;
    }
    Sort(tmp.sort).SortDescending(scores, chosen);
    if (t < nt / 2)
        for (int j = 0; j < 1024 / nt; j++)
            s->selected[t * (1024 / nt) + j] = chosen[j];
}

__device__ int visible(int length) {
    return length / 4 <= block_budget ? length : budget + length % 4;
}
__device__ int token_at(int j, int length, const int *selected) {
    if (length / 4 <= block_budget)
        return j;
    return j < budget ? selected[j / 4] * 4 + j % 4 : length - length % 4 + j - budget;
}
template <class KV> struct alignas(8 * sizeof(KV)) KeyVector {
    KV x[8];
};
template <int heads = 1, class KV>
__global__ void score_keys(const B *q, const KV *keys, const Step *step, SparseWorkspace *s) {
    q = at(q);
    step = at(step);
    s = at(s);
    int lane = threadIdx.x % 32;
    int length = step->pos + 1, n = visible(length);
    int j = blockIdx.y * 8 + threadIdx.x / 32;
    if (j >= n)
        return;
    // Each warp can reuse the same key across two query heads.
    Vec8 queries[heads];
#pragma unroll
    for (int i = 0; i < heads; i++)
        queries[i] = reinterpret_cast<const Vec8 *>(q + (blockIdx.x * heads + i) * 512)[lane];
    for (; j < n; j += gridDim.y * 8) {
        int ix = step->base+token_at(j, length, s->selected);
        auto key = reinterpret_cast<const KeyVector<KV> *>(keys + ix * 256)[lane];
#pragma unroll
        for (int r = 0; r < heads; r++) {
            int h = blockIdx.x * heads + r;
            auto query = queries[r];
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; i++)
                v[i] = val(query.x[i]) * float(key.x[i]);
// Match sum() over the original 256 products. The first three
// additions (distances 16, 8, 4) are now within a thread.
#pragma unroll
            for (int d = 4; d; d >>= 1)
                for (int i = 0; i < d; i++)
                    v[i] += v[i + d];
            float dot = v[0];
            dot += __shfl_down_sync(0xffffffff, dot, 2);
            dot += __shfl_down_sync(0xffffffff, dot, 1);
            dot += __shfl_down_sync(0xffffffff, dot, 16);
            dot += __shfl_down_sync(0xffffffff, dot, 8);
            dot += __shfl_down_sync(0xffffffff, dot, 4);
            if (!lane)
                s->scores[h][j] = bf(dot) / 16;
        }
    }
}
template <class KV>
__global__ void attend(const B *q, const KV *values, const Step *step, const SparseWorkspace *s, B *out,
                       B *peer) {
    q = at(q);
    step = at(step);
    s = at(s);
    values+=step->base*256;
    out = at(out);
    int h = blockIdx.x, t = threadIdx.x, off = h / 8 * 256;
    int length = step->pos + 1, n = visible(length);
    __shared__ float probabilities[visible_max];
    __shared__ int offsets[visible_max];
    // The max is independent of reduction order. Parallelize the
    // transcendentals and divides but preserve the FP32 denominator sum.
    __shared__ float maxima[4], denom;
    float m = -INFINITY;
    for (int j = t; j < n; j += 128) {
        offsets[j] = token_at(j, length, s->selected) * 256 + off;
        m = fmaxf(m, s->scores[h][j]);
    }
    for (int d = 16; d; d >>= 1)
        m = fmaxf(m, __shfl_down_sync(0xffffffff, m, d));
    if (t % 32 == 0)
        maxima[t / 32] = m;
    __syncthreads();
    m = maxima[0];
    for (int i = 1; i < 4; i++)
        m = fmaxf(m, maxima[i]);
    for (int j = t; j < n; j += 128)
        probabilities[j] = expf(s->scores[h][j] - m);
    __syncthreads();
    if (!t) {
        float total = 0;
#pragma unroll 64
        for (int j = 0; j < n; j++)
            total += probabilities[j];
        denom = total;
    }
    __syncthreads();
    for (int j = t; j < n; j += 128)
        probabilities[j] = bf(probabilities[j] / denom);
    __syncthreads();
    // The two half-head blocks walk the same weights. Keep each
    // output channel's accumulation in increasing position order.
    t += blockIdx.y * 128;
    float y = 0;
    if (n >= budget) {
// Every selected group contains four consecutive rows. Reuse the
// first address while retaining left-to-right FP32 accumulation.
#pragma unroll 16
        for (int g = 0; g < block_budget; g++) {
            int start = offsets[g * 4] + t;
#pragma unroll
            for (int k = 0; k < 4; k++)
                y += probabilities[g * 4 + k] * float(values[start + 256 * k]);
        }
        for (int i = budget; i < n; i++)
            y += probabilities[i] * float(values[offsets[i] + t]);
    } else {
#pragma unroll 64
        for (int i = 0; i < n; i++)
            y += probabilities[i] * float(values[offsets[i] + t]);
    }
    B result = bf(y) * bf(sigmoid(val(q[h * 512 + 256 + t])));
    out[permute(h * 256 + t)] = result;
    if (peer)
        at(peer)[permute(h * 256 + t)] = result;
}
