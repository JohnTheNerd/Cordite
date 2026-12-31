// Card 0 owns even experts. Card 1 owns odd experts. Retain the same
// two 256-column FP32 reductions and one BF16 rounding at their sum.
__global__ void rearrange(uint4 *x, uint4 *y, int stride) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= stride * 128)
        return;
    int off = i + i / stride * stride;
    uint4 a = x[off + stride], b = y[off];
    x[off + stride] = b;
    y[off] = a;
}
// Each warp computes the matching gate and up rows in the original order.
template <int bits, int group> __global__ void decode_gate(Packed p, Workspace *w, int rank) {
    w = at(w);
    const int slot = blockIdx.y, expert = w->routing.id[slot];
    if ((expert & 1) != rank)
        return;
    int lane = threadIdx.x % 32, row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int ix = ((expert & ~1) + row / 256) * 512 + row % 256;
    const unsigned *a = p.w + ix * (2048 * bits / 32);
    auto z = p.params + ix * (2048 / group);
    float gate = 0.f, up = 0.f;
#pragma unroll 2
    for (int j = 0; j < 2048; j += 256) {
        gate = tile_dot<bits, group>(a + j * bits / 32, z + j / group, w->x + j, gate, lane);
        up = tile_dot<bits, group>(a + (j + 256 * 2048) * bits / 32, z + (j + 256 * 2048) / group,
                                   w->x + j, up, lane);
    }
    gate = warp_sum(gate);
    up = warp_sum(up);
    if (!lane)
        w->k[row / 256 * 2048 + slot * 256 + permute(row % 256)] = silu(bf(gate)) * bf(up);
}
// Each block finishes both expert halves, then publishes to both ranks.
template <int bits, int group>
__global__ void decode_down(Packed p, Workspace *w, float *peer, int rank) {
    w = at(w);
    const int slot = blockIdx.y, expert = w->routing.id[slot];
    if ((expert & 1) != rank)
        return;
    const int lane = threadIdx.x % 8;
    int row = blockIdx.x * 16 + threadIdx.x / 8;
    float total[2];
#pragma unroll
    for (int half = 0; half < 2; half++) {
        int ix = ((expert & ~1) + half) * 2048 + row;
        float part[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            part[j] = tile_dot<bits, group>(p.w + ix * (256 * bits / 32), p.params + ix * (256 / group),
                                            w->k + half * 2048 + slot * 256, 0.f, lane + 8 * j);
        float dot = (part[0] + part[2]) + (part[1] + part[3]);
        for (int d = 4; d; d >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, d, 8);
        total[half] = dot;
    }
    __shared__ __align__(16) B out[16];
    if (!lane)
        out[threadIdx.x / 8] = total[0] + total[1];
    __syncthreads();
    if (threadIdx.x < 2) {
        int off = slot * 256 + blockIdx.x * 2 + threadIdx.x;
        Vec8 v = reinterpret_cast<Vec8 *>(out)[threadIdx.x];
        reinterpret_cast<Vec8 *>(w->other)[off] = v;
        reinterpret_cast<Vec8 *>(at(peer))[off] = v;
    }
}
__global__ void decode_mix(Workspace *w) {
    w = at(w);
    int i = blockIdx.x * 256 + threadIdx.x;
    float result = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        result = bf(result + bf(val(reinterpret_cast<B *>(w->other)[j * 2048 + i]) *
                                w->routing.weight[j]));
    w->block[i] = bf(result) + bf(val(w->shared[i]) * bf(sigmoid(val(w->shared_gate))));
}
