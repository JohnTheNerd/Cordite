// Reuse each unpacked row across two 16-token fragments.
template <int bits, int group, int width = 4>
__global__ void down32(Workspace *w, Routes *r, Packed p, float *peer, int rank) {
    if (blockIdx.y >= r->ntiles)
        return;
    int2 job = r->jobs[blockIdx.y];
    int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    int start = (blockIdx.x * 4 + threadIdx.x / 32) * width * 8;
    int rem = r->count[job.x] - job.y;
    int slots[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        slots[i] = g + 8 * i < rem ? r->list[job.x][job.y + g + 8 * i] : 0;
    float4 parts[2][width][2] = {};
#pragma unroll
    for (int half = 0; half < 2; half++) {
        Params<256 / group> param[width];
        int base = ((job.x & ~1) + half) * 2048 + start + g;
#pragma unroll
        for (int i = 0; i < width; i++)
            param[i] = *reinterpret_cast<const Params<256 / group> *>(p.params +
                                                                      (base + i * 8) * (256 / group));
#pragma unroll 2
        for (int j = 0; j < 32; j += 4) {
            uint4 vec[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int slot = slots[i];
                vec[i] = reinterpret_cast<const uint4 *>(w[slot / 8].k + half * 2048 +
                                                         (slot % 8) * 256)[j + t];
            }
#pragma unroll
            for (int i = 0; i < width; i++) {
                auto words = p.w + (base + i * 8) * 8 * bits;
                unsigned lo = words[j + t], hi = 0, v[4];
                if constexpr (bits == 5)
                    hi = reinterpret_cast<const unsigned char *>(words + 32)[j + t];
#pragma unroll
                for (int k = 0; k < 4; k++)
                    v[k] = unpack2<bits>(lo, hi, k, param[i].pair[k / (group / 64)]);
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    auto &a = parts[half][i][u];
                    uint4 x = vec[u * 2], y = vec[u * 2 + 1];
                    mma16(a, x.x, y.x, x.y, y.y, v[0], v[1]);
                    mma16(a, x.z, y.z, x.w, y.w, v[2], v[3]);
                }
            }
        }
    }
    constexpr int cols = width * 32;
    __shared__ __align__(16) B tile[32][cols + 8];
#pragma unroll
    for (int i = 0; i < width; i++) {
        int col = (threadIdx.x / 32) * width * 8 + 8 * i + 2 * t;
#pragma unroll
        for (int u = 0; u < 2; u++) {
            auto a = parts[0][i][u], b = parts[1][i][u];
            *reinterpret_cast<__nv_bfloat162 *>(&tile[g + 16 * u][col]) =
                __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            *reinterpret_cast<__nv_bfloat162 *>(&tile[g + 16 * u + 8][col]) =
                __floats2bfloat162_rn(a.z + b.z, a.w + b.w);
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < width; j++) {
        int lin = j * 128 + threadIdx.x;
        int slot = lin / (cols / 8), col = lin % (cols / 8) * 8;
        if (slot >= rem)
            continue;
        int dest = r->list[job.x][job.y + slot];
        auto target = r->owners[dest / 8] == rank ? w[dest / 8].other : token_row(peer, dest / 8);
        int pos = (dest % 8) * 2048 + blockIdx.x * cols + col;
        *reinterpret_cast<uint4 *>(reinterpret_cast<B *>(target) + pos) =
            *reinterpret_cast<uint4 *>(&tile[slot][col]);
    }
}
