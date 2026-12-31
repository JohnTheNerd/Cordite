template <int vec, int tile, class KV>
__global__ void value_vec(Workspace *w, const KV *vals, B *out, B *peer, int id = -1) {
    w = token_row(w);
    vals += w->step.base * 256;
    int length = w->step.pos + 1, n = visible(length), t = threadIdx.x;
    constexpr int threads = 256 / vec;
    float sums[8][vec] = {};
    // Selected groups contain four consecutive values. Issue four loads
    // from one base, then accumulate in the original token order. A causal
    // tail with one to three tokens never reads an uncommitted value.
    static_assert(tile % 4 == 0 && tile / 4 <= threads);
    __shared__ __align__(16) float p[8][tile];
    __shared__ int offset[tile / 4];
    struct alignas(vec * sizeof(KV)) V {
        KV x[vec];
    };
    for (int j = 0; j < n; j += tile) {
        int rem = min(n - j, tile);
        if (j)
            __syncthreads();
        if (t * 4 < rem)
            offset[t] = token_at(j + t * 4, length, w->sparse.selected) * 256;
        for (int i = t; i < tile * 2; i += threads) {
            int k = i % (tile / 4) * 4, h = i / (tile / 4);
            if (k + 3 < rem)
                *reinterpret_cast<float4 *>(p[h] + k) =
                    *reinterpret_cast<const float4 *>(w->sparse.scores[h] + j + k);
            else if (k < rem)
                for (int v = 0; v < rem - k; v++)
                    p[h][k + v] = w->sparse.scores[h][j + k + v];
        }
        __syncthreads();
#pragma unroll 2
        for (int i = 0; i < rem / 4; i++) {
            auto base = reinterpret_cast<const V *>(vals + offset[i]) + t;
            V vecs[4];
#pragma unroll
            for (int v = 0; v < 4; ++v)
                vecs[v] = base[v * threads];
            // Aligned groups of four probabilities, accumulated in token order.
            float4 pp[8];
#pragma unroll
            for (int h = 0; h < 8; h++)
                pp[h] = reinterpret_cast<const float4 *>(p[h])[i];
#pragma unroll
            for (int h = 0; h < 8; h++) {
#pragma unroll
                for (int k = 0; k < vec; k++) {
                    sums[h][k] += float(vecs[0].x[k]) * pp[h].x;
                    sums[h][k] += float(vecs[1].x[k]) * pp[h].y;
                    sums[h][k] += float(vecs[2].x[k]) * pp[h].z;
                    sums[h][k] += float(vecs[3].x[k]) * pp[h].w;
                }
            }
        }
        for (int i = rem & ~3; i < rem; i++) {
            V v = reinterpret_cast<const V *>(vals + offset[i / 4] + 256 * (i % 4))[t];
#pragma unroll
            for (int h = 0; h < 8; h++) {
#pragma unroll
                for (int k = 0; k < vec; k++)
                    sums[h][k] += float(v.x[k]) * p[h][i];
            }
        }
    }
    __shared__ __align__(16) B y[8][256];
    for (int h = 0; h < 8; h++) {
        for (int k = 0; k < vec; k++) {
            int i = t * vec + k;
            y[h][i] = bf(sums[h][k]) * bf(sigmoid(val(w->q[h * 512 + 256 + i])));
        }
    }
    __syncthreads();
    for (int i = t; i < 256; i += threads) {
        auto v = reinterpret_cast<Vec8 *>(y)[i];
        if (id < 0 || id == int(blockIdx.z) / (int(gridDim.z) / 2))
            reinterpret_cast<Vec8 *>(token_row(out))[i] = v;
        if (id != int(blockIdx.z) / (int(gridDim.z) / 2))
            reinterpret_cast<Vec8 *>(token_row(peer))[i] = v;
    }
}
