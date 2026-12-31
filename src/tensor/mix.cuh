// Interleave the two eight-element halves of each K fragment.
// The permutation is its own inverse. Four lanes now load two
// complete m16n8k16 operands in a single 16-byte read per lane.
__device__ int fragment_index(int i) {
    return (i & ~31) + (i % 32 / 8) * 2 + (i % 8 / 2) * 8 + i % 2;
}
__global__ void pack_mix(B *dest, const B *src) {
    int row = blockIdx.x, k = threadIdx.x;
    dest[row * 256 + k] = src[row * 256 + fragment_index(k)];
}
__global__ void pack_low(Workspace *w) {
    w = token_row(w);
    int i = threadIdx.x;
    if (i < 4)
        w->gates[i] = w->high[256 + i];
    w->low[fragment_index(permute(i))] = silu(val(w->high[i]) * .25f);
}
// Compute 32 rows by 64 output channels. Preserve the BF16 projection,
// sigmoid and product boundaries before adding the four branches.
// Publish directly to both ranks. The next graph event joins the streams.
__global__ void mix_tc(Workspace *w, Workspace *peer, const B *mat) {
    constexpr int M = 2, N = 8, W = 1;
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int warp = threadIdx.x / 32;
    int row = (blockIdx.y * W + warp / N) * M * 16;
    int base = (blockIdx.x * N + warp % N) * 8;
    int col = base + g;
    float4 a[M][4] = {};
#pragma unroll 1
    for (int k = 0; k < 32; k += 4) {
        uint4 valx[M], valy[M];
#pragma unroll
        for (int i = 0; i < M; i++) {
            valx[i] = reinterpret_cast<const uint4 *>(w[row + g + i * 16].low)[k + t];
            valy[i] = reinterpret_cast<const uint4 *>(w[row + g + i * 16 + 8].low)[k + t];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            auto r = reinterpret_cast<const uint4 *>(mat + (j * 2048 + col) * 256)[k + t];
#pragma unroll
            for (int i = 0; i < M; i++) {
                auto v = valx[i], y = valy[i];
                mma16(a[i][j], v.x, y.x, v.y, y.y, r.x, r.y);
                mma16(a[i][j], v.z, y.z, v.w, y.w, r.z, r.w);
            }
        }
    }
    __shared__ __align__(16) B sm[W * M * 16][N * 8 + 8];
#pragma unroll
    for (int i = 0; i < M; i++) {
#pragma unroll
        for (int x = 0; x < 2; x++) {
            int ix = g + i * 16 + x * 8;
            auto r = w + row + ix;
            float b = 0, c = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float4 d = a[i][j];
                auto v =
                    *reinterpret_cast<const __nv_bfloat162 *>(r->normalized + j * 2048 + base + 2 * t);
                b += bf(val(v.x) * bf(sigmoid(bf(x ? d.z : d.x))));
                c += bf(val(v.y) * bf(sigmoid(bf(x ? d.w : d.y))));
            }
            *reinterpret_cast<__nv_bfloat162 *>(&sm[warp / N * M * 16 + ix][(warp % N) * 8 + t * 2]) =
                __floats2bfloat162_rn(b * .25f, c * .25f);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < M / 2; i++) {
        int index = threadIdx.x + i * N * W * 32;
        int slot = index / N;
        int ix = blockIdx.y * W * M * 16 + slot;
        int pos = blockIdx.x * N + (index % N);
        auto vec = reinterpret_cast<Vec8 *>(sm[slot])[index % N];
        reinterpret_cast<Vec8 *>(w[ix].x)[pos] = vec;
        reinterpret_cast<Vec8 *>(peer[ix].x)[pos] = vec;
    }
}
