// Keep the eight heads of one query on chip through normalization.
// The 2,052-float stride shifts successive heads by four banks for
// conflict-free stores from each 16 x 8 MMA fragment. The denominator is sequential
// for each head to preserve the split kernel's exact FP32 order.
constexpr int score_stride = (visible_max + 3) / 4 * 4;
constexpr int score_bytes = 8 * score_stride * sizeof(float);
constexpr int score_warps = 24, score_fragments = 3;
template <class KV> __device__ __forceinline__ uint4 key_fragment(const KV *p, int k) {
    if constexpr (std::is_same_v<KV, B>)
        return reinterpret_cast<const uint4 *>(p)[k];
    else {
        Vec8 v;
#pragma unroll
        for (int i = 0; i < 8; i++)
            v.x[i] = float(p[8 * k + i]);
        return *reinterpret_cast<uint4 *>(&v);
    }
}
template <int warps, int R, class KV>
__global__ void __launch_bounds__(warps * 32) score_softmax(Workspace *w, const KV *keys) {
    static_assert(warps % 8 == 0);
    extern __shared__ float sm[];
    w += blockIdx.x;
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, warp = threadIdx.x / 32;
    keys += w->step.base * 256;
    int len = w->step.pos + 1, n = visible(len);
    auto q = reinterpret_cast<const uint4 *>(w->q + g * 512);
    for (int start = warp * 16; start < n; start += 16 * R * warps) {
        float4 acc[R] = {};
        const KV *ka[R], *kb[R];
#pragma unroll
        for (int j = 0; j < R; j++) {
            int ix = start + 16 * j * warps + g;
            ka[j] = (keys + 256 * (ix < n ? token_at(ix, len, w->sparse.selected) : 0));
            kb[j] = (keys + 256 * (ix + 8 < n ? token_at(ix + 8, len, w->sparse.selected) : 0));
        }
#pragma unroll 2
        for (int k = 0; k < 32; k += 4) {
            auto z = q[k + t];
#pragma unroll
            for (int j = 0; j < R; j++) {
                auto x = key_fragment(ka[j], k + t), y = key_fragment(kb[j], k + t);
                mma16(acc[j], x.x, y.x, x.y, y.y, z.x, z.y);
                mma16(acc[j], x.z, y.z, x.w, y.w, z.z, z.w);
            }
        }
#pragma unroll
        for (int j = 0; j < R; j++) {
            int ix = start + 16 * j * warps + g;
            auto p = sm + 2 * t * score_stride;
            if (ix < n) {
                p[ix] = bf(acc[j].x) / 16;
                p[score_stride + ix] = bf(acc[j].y) / 16;
            }
            if (ix + 8 < n) {
                p[ix + 8] = bf(acc[j].z) / 16;
                p[score_stride + ix + 8] = bf(acc[j].w) / 16;
            }
        }
    }
    __syncthreads();
    constexpr int size = warps * 4;
    // Split the block into eight equal groups, one per query head.
    int h = threadIdx.x / size, x = threadIdx.x % size;
    auto p = sm + h * score_stride;
    __shared__ float mx[warps], den[8];
    float m = -INFINITY;
    for (int i = x; i < n; i += size)
        m = fmaxf(m, p[i]);
    for (int d = 16; d; d >>= 1)
        m = fmaxf(m, __shfl_down_sync(~0u, m, d));
    if (!lane)
        mx[warp] = m;
    __syncthreads();
    m = mx[h * (warps / 8)];
    for (int i = 1; i < warps / 8; i++)
        m = fmaxf(m, mx[h * (warps / 8) + i]);
    for (int i = x; i < n; i += size)
        p[i] = expf(p[i] - m);
    __syncthreads();
    if (!x) {
        float total = 0;
#pragma unroll 64
        for (int i = 0; i < n; i++)
            total += p[i];
        den[h] = total;
    }
    __syncthreads();
    for (int i = x; i < n; i += size)
        w->sparse.scores[h][i] = bf(p[i] / den[h]);
}
