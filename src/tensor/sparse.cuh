// Included by kernels.cuh. A block of four completed keys competes for one
// of 512 slots. The unfinished causal tail is always visible.
// Stage all new positions together. Rolled-back suffixes are overwritten
// before the next group can become visible. Only complete groups are read.
__global__ void stage_index(const B *qk, IndexState *state, const Step *step, SparseWorkspace *s,
                            float *scratch, int pitch, int row_mask) {
    if (!threadIdx.x)
        token_row(s)->relevance = scratch + size_t(blockIdx.z & row_mask) * pitch;
    state->pending[token_row(step)->pos % IndexState::capacity][threadIdx.x] =
        token_row(qk)[512 + threadIdx.x];
}
__global__ void index_project(B *qk, IndexState *state, B *compressed, const B *qw, const B *kw,
                              const Step *step) {
    qk = token_row(qk);
    int h = blockIdx.x, t = threadIdx.x, pos = token_row(step)->pos;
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
        float angle = rotary_position(key ? token_row(step)->group : token_row(step)->rope, pos, t) *
                      powf(10000000.f, -float(t % 32) / 32.f);
        y = y * cosf(angle) + (t < 32 ? -1.f : 1.f) * v[t ^ 32] * sinf(angle);
    }
    if (key)
        compressed[token_row(step)->base * 32 + (pos / 4) * 128 + t] = y;
    else
        qk[h * 128 + t] = y;
}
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
    int count = (token_row(step)->pos + 1) / 4;
    if (count > 1024)
        select_tiles<16>(token_row(s), count);
    else if (count > block_budget)
        select_tiles<4>(token_row(s), count);
}
// Histogram discards only scores strictly below the cutoff bucket.
// If a bucket spans too many winners, fall back to the full stable sort.
// Nonnegative QSA relevance makes exponent/mantissa buckets monotone.
// Keep ties in input order when gathering and use the original FP32 scores.
__global__ void select_medium(SparseWorkspace *s, const Step *step) {
    constexpr int nt = 256, items = 20;
    s = token_row(s);
    int count = (token_row(step)->pos + 1) / 4;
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
    if (t < 256)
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
    int mass = t >= 256 ? 0 : bins[b];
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
