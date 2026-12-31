// Four columns per warp, eight lanes per column. Each lane owns the
// same 16 state values as the corresponding warp of the reference path.
// Issue loads for later tokens early. Delay only the output reduction,
// keeping both the recurrent update and the two FP32 sum orders intact.
template <int step, int distance>
__global__ void warp_delta(Workspace *w, const DeltaRow *__restrict__ data, float *state,
                           int width = batch_rows) {
    static_assert(distance >= 2 && distance <= 32);
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    // Seven warps per block share cached Q/K loads. 74 blocks fit in
    // one wave on the 82 SMs of the 3090. Only one warp in the last
    // block has work. Exit uniformly before any warp shuffles.
    if (warp >= 512)
        return;
    int h = warp / 32, lane = threadIdx.x % 8, t = threadIdx.x % 32 / 8, j = (warp % 32) * 4 + t;
    float col[16];
    auto base = state + h * 128 * 128 + j;
#pragma unroll
    for (int i = 0; i < 16; i++)
        col[i] = base[(i * 8 + lane) * 128];
    auto rows = data + (h / 2) * batch_rows;
    struct Reg {
        float k[16], q[16];
        float decay, beta, v;
    };
    auto load = [&](int r) {
        Reg p;
        auto &row = rows[r];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            auto k = row.k4[8 * i + lane];
            p.k[4 * i] = k.x;
            p.k[4 * i + 1] = k.y;
            p.k[4 * i + 2] = k.z;
            p.k[4 * i + 3] = k.w;
            auto q = row.q4[8 * i + lane];
            p.q[4 * i] = q.x;
            p.q[4 * i + 1] = q.y;
            p.q[4 * i + 2] = q.z;
            p.q[4 * i + 3] = q.w;
        }
        p.decay = row.decay[h % 2];
        p.beta = row.beta[h % 2];
        p.v = row.v[h % 2][j];
        return p;
    };
    Reg pipe[distance];
#pragma unroll
    for (int i = 0; i < distance; i++)
        pipe[i] = load(i);
    float last = 0;
    auto emit = [&](int r, float a) {
        float result = 0;
#pragma unroll
        for (int i = 0; i < 8; i++)
            result += __shfl_sync(0xffffffff, a, i + t * 8);
        if (!lane)
            w[r].v[h * 128 + j] = result;
    };
    // Seed the first dot. Subsequent dots use the updated column
    // immediately, alongside the current output. Both sums retain their order.
    float dot = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        col[i] *= pipe[0].decay;
        dot += col[i] * pipe[0].k[i];
    }
#pragma unroll step
    for (int r = 0; r < width - 1; r++) {
        Reg p = pipe[0];
#pragma unroll
        for (int i = 1; i < distance; i++)
            pipe[i - 1] = pipe[i];
        pipe[distance - 1] = load(r + distance < width ? r + distance : r);
        float prediction = 0;
#pragma unroll
        for (int i = 0; i < 8; i++)
            prediction += __shfl_sync(0xffffffff, dot, i + t * 8);
        float v = (p.v - prediction) * p.beta;
        if (r)
            emit(r - 1, last);
        dot = 0;
        float out = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float updated = col[i] + __fmul_rn(p.k[i], v);
            out += updated * p.q[i];
            col[i] = updated * pipe[0].decay;
            dot += col[i] * pipe[0].k[i];
        }
        last = out;
    }
    // Flush without decaying the state for a nonexistent next token.
    Reg p = pipe[0];
    float prediction = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        prediction += __shfl_sync(0xffffffff, dot, i + t * 8);
    float v = (p.v - prediction) * p.beta;
    emit(width - 2, last);
    last = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        col[i] += __fmul_rn(p.k[i], v);
        last += col[i] * p.q[i];
    }
    emit(width - 1, last);
#pragma unroll
    for (int i = 0; i < 16; i++)
        base[(i * 8 + lane) * 128] = col[i];
}
