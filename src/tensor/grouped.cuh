// One block per rank and layer. Only integers are accumulated atomically.
// Group order is immaterial because each slot has a single writer and
// decode_mix reduces the eight expert outputs in ascending expert order.
__global__ void collect_decode(Workspace *w, int rank, int rows) {
    __shared__ int count[128], list[128][9], size;
    int i = threadIdx.x;
    count[i] = 0;
    if (!i)
        size = 0;
    __syncthreads();
    if (i < rows * 8) {
        int expert = w[i / 8].routing.id[i % 8];
        int local = expert / 2;
        if ((expert & 1) == rank) {
            int slot = atomicAdd(&count[local], 1);
            list[local][slot] = i;
        }
    }
    __syncthreads();
    if (count[i]) {
        int n = count[i], off = atomicAdd(&size, (n + 3) / 4);
        for (int k = 0; k < n; k += 4) {
            DecodeJob job = {i * 2 + rank, min(n - k, 4), {}};
            // The four-row kernel handles a tail of three. Duplicate a valid
            // input for its unused accumulator, then suppress that store.
            for (int r = 0; r < 4; r++)
                job.slots[r] = list[i][k + (r < job.count ? r : 0)];
            w->groups.jobs[off++] = job;
        }
    }
    __syncthreads();
    if (!i)
        w->groups.size = size;
}
// Each warp computes one output channel for all rows in a group. Keeping
// rows inside the K loop lets the compiler reuse the unpacked weights.
// Each accumulator still follows the original tile_dot and warp_sum order.
template <int bits, int group, int N>
__device__ __forceinline__ void group_gate(Packed p, Workspace *w, const DecodeJob &job) {
    const int lane = threadIdx.x % 32, row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int ix = ((job.expert & ~1) + row / 256) * 512 + row % 256;
    auto a = p.w + ix * (2048 * bits / 32), z = p.params + ix * (2048 / group);
    float g[N] = {}, u[N] = {};
    const B *x[N];
#pragma unroll
    for (int r = 0; r < N; r++)
        x[r] = w[job.slots[r] / 8].x;
#pragma unroll 2
    for (int k = 0; k < 2048; k += 256) {
#pragma unroll
        for (int r = 0; r < N; r++) {
            g[r] = tile_dot<bits, group>(a + k * bits / 32, z + k / group, x[r] + k, g[r], lane);
            u[r] = tile_dot<bits, group>(a + (k + 256 * 2048) * bits / 32, z + (k + 256 * 2048) / group,
                                         x[r] + k, u[r], lane);
        }
    }
#pragma unroll
    for (int r = 0; r < N; r++) {
        float gate = warp_sum(g[r]), up = warp_sum(u[r]);
        int t = job.slots[r];
        if (!lane && r < job.count)
            w[t / 8].k[row / 256 * 2048 + t % 8 * 256 + permute(row % 256)] = silu(bf(gate)) * bf(up);
    }
}
// Preserve the two half projections and the reference eight-lane sum.
// Publish to the original slots on both cards before decode_mix runs.
template <int bits, int group, int N>
__device__ __forceinline__ void group_down(Packed p, Workspace *w, float *peer, const DecodeJob &job,
                                           B *out) {
    int lane = threadIdx.x % 8;
    int row = blockIdx.x * 16 + threadIdx.x / 8;
    float total[2][N];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int ix = ((job.expert & ~1) + h) * 2048 + row;
        float part[4][N];
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int r = 0; r < N; r++) {
                int t = job.slots[r];
                part[k][r] =
                    tile_dot<bits, group>(p.w + ix * 8 * bits, p.params + ix * (256 / group),
                                          w[t / 8].k + h * 2048 + t % 8 * 256, 0.f, lane + k * 8);
            }
        }
#pragma unroll
        for (int r = 0; r < N; r++) {
            float dot = (part[0][r] + part[2][r]) + (part[1][r] + part[3][r]);
            for (int d = 4; d; d >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, d, 8);
            total[h][r] = dot;
        }
    }
#pragma unroll
    for (int r = 0; r < N; r++)
        if (!lane)
            out[r * 16 + threadIdx.x / 8] = total[0][r] + total[1][r];
    __syncthreads();
    if (threadIdx.x < 2 * job.count) {
        int t = job.slots[threadIdx.x / 2], off = t % 8 * 256 + blockIdx.x * 2 + threadIdx.x % 2;
        Vec8 v = reinterpret_cast<Vec8 *>(out)[threadIdx.x];
        reinterpret_cast<Vec8 *>(w[t / 8].other)[off] = v;
        reinterpret_cast<Vec8 *>(at(peer, t / 8))[off] = v;
    }
}
template <int bits, int group, bool down>
__global__ void grouped_expert(Packed p, Workspace *w, float *peer) {
    if (blockIdx.y >= w->groups.size)
        return;
    DecodeJob job = w->groups.jobs[blockIdx.y];
    if constexpr (down) {
        __shared__ __align__(16) B out[64];
        if (job.count == 1)
            group_down<bits, group, 1>(p, w, peer, job, out);
        else if (job.count == 2)
            group_down<bits, group, 2>(p, w, peer, job, out);
        else
            group_down<bits, group, 4>(p, w, peer, job, out);
    } else {
        if (job.count == 1)
            group_gate<bits, group, 1>(p, w, job);
        else if (job.count == 2)
            group_gate<bits, group, 2>(p, w, job);
        else
            group_gate<bits, group, 4>(p, w, job);
    }
}
