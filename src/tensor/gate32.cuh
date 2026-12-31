// Four warps, each computing 64 routes by 32 output channels.
// Avoid unrolling a second K step to limit register pressure.
template <int bits, int group, int m, int width>
__global__ void __launch_bounds__(128, 1) gate32(Workspace *w, Routes *r, Packed p) {
    if (blockIdx.y >= r->ntiles)
        return;
    auto job = r->jobs[blockIdx.y];
    if (job.y % (16 * m))
        return;
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int expert = (job.x & ~1) + blockIdx.z;
    int start = (blockIdx.x * blockDim.x / 32 + threadIdx.x / 32) * 8 * width;
    int remaining = r->count[job.x] - job.y;
    int slot[m][2];
#pragma unroll
    for (int z = 0; z < m; z++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int x = g + 8 * h + z * 16;
            slot[z][h] = x < remaining ? r->list[job.x][job.y + x] : 0;
        }
    }
    float4 acc[m][2][width] = {};
#pragma unroll 1
    for (int offset = 0; offset < 2048; offset += 256) {
        Params<256 / group> param[2][width];
#pragma unroll
        for (int k = 0; k < 2 * width; k++) {
            int row = expert * 512 + start + g + k % width * 8 + 256 * (k / width);
            param[k / width][k % width] = *reinterpret_cast<const Params<256 / group> *>(
                p.params + row * (2048 / group) + offset / group);
        }
#pragma unroll 1
        for (int j = 0; j < 32; j += 4) {
            // Start loading the INT5 low plane before the activation vectors.
            unsigned raw[2 * width];
            if constexpr (bits == 5) {
#pragma unroll
                for (int k = 0; k < 2 * width; k++) {
                    int row = expert * 512 + start + g + k % width * 8 + 256 * (k / width);
                    auto weights = p.w + (row * 2048 + offset) / 32 * bits;
                    raw[k] = weights[j + t];
                }
            }
            uint4 x[m], y[m];
#pragma unroll
            for (int z = 0; z < m; z++) {
                x[z] = reinterpret_cast<const uint4 *>(w[slot[z][0] / 8].x)[offset / 8 + j + t];
                y[z] = reinterpret_cast<const uint4 *>(w[slot[z][1] / 8].x)[offset / 8 + j + t];
            }
#pragma unroll
            for (int k = 0; k < 2 * width; k++) {
                int row = expert * 512 + start + g + k % width * 8 + 256 * (k / width);
                auto weights = p.w + (row * 2048 + offset) / 32 * bits;
                unsigned lo = bits == 5 ? raw[k] : weights[j + t], hi = 0, v[4];
                if constexpr (bits == 5)
                    hi = reinterpret_cast<const unsigned char *>(weights + 32)[j + t];
#pragma unroll
                for (int l = 0; l < 4; l++)
                    v[l] = unpack2<bits, true>(lo, hi, l,
                                               param[k / width][k % width].pair[l / (group / 64)]);
#pragma unroll
                for (int z = 0; z < m; z++) {
                    auto &a = acc[z][k / width][k % width];
                    mma16(a, x[z].x, y[z].x, x[z].y, y[z].y, v[0], v[1]);
                    mma16(a, x[z].z, y[z].z, x[z].w, y[z].w, v[2], v[3]);
                }
            }
        }
    }
#pragma unroll
    for (int z = 0; z < m; z++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (g + 8 * h + z * 16 >= remaining)
                continue;
            int dest = slot[z][h];
            auto out = w[dest / 8].k + blockIdx.z * 2048 + (dest % 8) * 256;
#pragma unroll
            for (int k = 0; k < width; k++) {
                auto a = acc[z][0][k], b = acc[z][1][k];
                int j = start + k * 8 + t * 2;
                out[permute(j)] = silu(bf(h ? a.z : a.x)) * bf(h ? b.z : b.x);
                out[permute(j + 1)] = silu(bf(h ? a.w : a.y)) * bf(h ? b.w : b.y);
            }
        }
    }
}
