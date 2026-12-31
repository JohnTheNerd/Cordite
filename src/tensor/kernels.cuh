// Prefill-only workspace. Step and the recurrent state prefix share the server ABI.
// Each graph processes complete groups of four so pending index keys are
// scratch. A scalar tail starts at the next group, never inside a group.
constexpr int batch_rows = 8192;
struct IndexState {
    // Keep the previous three keys and one full chunk of new positions
    // distinct, even when verification crosses a group boundary.
    static constexpr int capacity = 16384;
    B pending[capacity][128];
};
struct SparseWorkspace {
    B qk[640];
    int selected[block_budget];
    // Borrow a band of GEMM scratch until top-k has copied the winning IDs.
    float *relevance;
    // Keep each head aligned for four-float loads. Only visible entries are read.
    alignas(16) float scores[8][(visible_max + 3) / 4 * 4];
};

struct alignas(128) Workspace {
    Step step;
    B residual[8192], x[2048], block[2048], gates[4];
    alignas(16) B low[256], high[8192];
    alignas(128) B ple[2048];
    // The residual mixer finishes reading normalized before attention
    // writes q. Draft repair consumes its normalized rows before KV setup.
    union {
        B normalized[8192];
        B q[8192];
    };
    B k[8192], v[2048];
    B y[4096];
    B shared_act[512], shared[2048], shared_gate;
    alignas(16) float scores[256];
    Routing routing;
    // PLE finishes before attention. The peer barrier after attention
    // precedes publication of expert results into the same storage.
    struct Ple {
        B gated[8192], conv_input[8192];
    };
    union alignas(128) {
        Ple embedding;
        float other[partial_n];

        SparseWorkspace sparse;
    };
};

struct State {
    B ple[9 * 8192], conv[30][3 * 4096];
    float delta[30][16 * 128 * 128];
    IndexState index[11];
};

template <class T> __device__ __forceinline__ T *token_row(T *p, int row) {
    return reinterpret_cast<T *>(reinterpret_cast<uintptr_t>(p) + row * sizeof(Workspace));
}
template <class T> __device__ __forceinline__ T *token_row(T *p) {
    return token_row(p, blockIdx.z);
}

// The scalar layout keeps columns k, k+32, ... in a single Vec8.
// Reconstruct contiguous rows so cuBLAS reduces in checkpoint order.
__device__ __forceinline__ void store_columns(B *dest, Vec8 values) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
        dest[32 * j + threadIdx.x % 32] = values.x[j];
}
__global__ void restore_columns(const B *src, B *dest) {
    int first = (blockIdx.x * 8 + threadIdx.x / 32) * 256;
    Vec8 values = *reinterpret_cast<const Vec8 *>(src + first + threadIdx.x % 32 * 8);
    // Each warp owns a disjoint tile, including during in-place plan setup.
    __syncwarp();
    store_columns(dest + first, values);
}

__global__ void restore_planes(const unsigned *data, int n, B *matrix) {
    int t = threadIdx.x, i = blockIdx.x;
    auto v = join_planes(data + i * 1024, data[n * 1024 + i], t / 32, t % 32);
    store_columns(matrix + i * 2048 + t / 32 * 256, v);
}
__global__ void embed(TokenTable src, B *res, const Step *step) {
    res = token_row(res);
    step = token_row(step);
    int i = blockIdx.x * 256 + threadIdx.x;
    res[i] = step->visual ? reinterpret_cast<const B *>(step->visual)[i % 2048]
                          : src[step->token][i % 2048];
}
__global__ void norm(const B *x, const B *w, B *out) {
    x = token_row(x);
    out = token_row(out);
    int start = blockIdx.x * 2048;
    float a = 0, inputs[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float v = val(x[start + threadIdx.x + 256 * j]);
        inputs[j] = v;
        a += v * v;
    }
    float scale = rsqrtf(sum(a) / 2048 + 1e-6f);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = start + threadIdx.x + 256 * j;
        out[i] = inputs[j] * scale * (1 + val(w[i]));
    }
}
// Each residual stream has its own RMS. Keep the BF16 boundary
// between injection and normalization, with no extra pass over memory.
__global__ void residual_norm(Workspace *__restrict__ w, const B *__restrict__ weight) {
    w = token_row(w);
    int t = threadIdx.x;
    int branch = blockIdx.x;
    int start = branch * 2048;
    float scale = 2 * bf(sigmoid(val(w->gates[branch]) * .25f));
    // Vectorize global traffic. Use shared memory to give the reduction
    // its original strided input and preserve its exact FP32 order.
    __shared__ float tile[2048];
    Vec8 a = reinterpret_cast<Vec8 *>(w->residual + start)[t];
    Vec8 b = reinterpret_cast<Vec8 *>(w->block)[t];
    Vec8 c = reinterpret_cast<const Vec8 *>(weight + start)[t];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        a.x[j] = val(a.x[j]) + bf(val(b.x[j]) * scale);
        tile[t * 8 + j] = val(a.x[j]);
    }
    reinterpret_cast<Vec8 *>(w->residual + start)[t] = a;
    __syncthreads();
    float sq = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float x = tile[t + 256 * j];
        sq += x * x;
    }
    float inv = rsqrtf(sum(sq) / 2048 + 1e-6f);
#pragma unroll
    for (int j = 0; j < 8; j++)
        a.x[j] = val(a.x[j]) * inv * (1 + val(c.x[j]));
    reinterpret_cast<Vec8 *>(w->normalized + start)[t] = a;
}
__global__ void inject(B *res, const B *block, const B *gates) {
    res = token_row(res);
    block = token_row(block);
    gates = token_row(gates);
    int i = blockIdx.x * 256 + threadIdx.x;
    float scale = 2 * bf(sigmoid(val(gates[i / 2048]) * 0.25f));
    res[i] = val(res[i]) + bf(val(block[i % 2048]) * scale);
}
__global__ void ple_gate(const B *q, const B *k, const B *v, B *out) {
    q = token_row(q);
    k = token_row(k);
    v = token_row(v);
    out = token_row(out);
    int start = blockIdx.x * 2048;
    float a = 0;
    for (int i = threadIdx.x; i < 2048; i += 256)
        a += bf(val(q[start + i]) * val(k[start + i]));
    float s = bf(bf(sum(a)) * rsqrtf(2048.f));
    float g = s == 0 ? 0.5f : bf(sigmoid(copysignf(bf(sqrtf(fmaxf(fabsf(s), 1e-6f))), s)));
    for (int i = threadIdx.x; i < 2048; i += 256)
        out[start + i] = g * val(v[i]);
}
// Normalize and rotate the eight queries and one key in parallel.
// The key block also publishes the value. Draft repair needs only that block.
template <class KV>
__global__ void rope_kv(Workspace *w, const B *qw, const B *kw, KV *keys, KV *values) {
    w = token_row(w);
    int pos = w->step.pos;
    keys += w->step.base * 256;
    values += w->step.base * 256;
    int t = threadIdx.x;
    bool key = blockIdx.x == 0;
    B *row = key ? w->k : w->q + 512 * (blockIdx.x - 1);
    const B *weight = key ? kw : qw;
    if (key)
        values[pos * 256 + t] = KV(w->v[t]);
    float a = val(row[t]);
    float scale = rsqrtf(sum(a * a) / 256 + 1e-6f);
    __shared__ float v[256];
    v[t] = bf(a * scale * (1 + val(weight[t])));
    __syncthreads();
    float y = v[t];
    if (t < 64) {
        float angle = rotary_position(w->step.rope, pos, t) * powf(10000000.f, -float(t % 32) / 32.f);
        y = bf(y * bf(cosf(angle))) + bf((t < 32 ? -1.f : 1.f) * v[t ^ 32] * bf(sinf(angle)));
    }
    // Eight successive inputs of the reduction tree per lane.
    int offset = (t / 32) * 32 + (t % 4) * 8 + ((t % 32) / 4);
    // Preserve the usual BF16 boundary before long-context storage.
    if (key)
        keys[pos * 256 + offset] = KV(B(y));
    else
        row[offset] = y;
}
#include "sparse.cuh"
__global__ void draft_norm(Workspace *w, TokenTable embeddings, const B *en, const B *hn, bool propose) {
    auto row = token_row(w);
    int t = threadIdx.x;
    bool embedding = blockIdx.x == 0;
    const B *x = embedding ? embeddings[row->step.next] : row->residual;
    int width = embedding ? 2048 : 8192;
    float a = 0;
    for (int i = t; i < width; i += 256)
        a += val(x[i]) * val(x[i]);
    float inv = rsqrtf(sum(a) / width + 1e-6f);
    B *y = embedding ? row->ple : row->normalized;
    const B *weights = embedding ? en : hn;
    for (int i = t; i < width; i += 256)
        y[i] = val(x[i]) * inv * (1 + val(weights[i]));
}
__global__ void draft_add(Workspace *w) {
    w = token_row(w);
    int i = blockIdx.x * 256 + threadIdx.x;
    w->residual[i] = val(w->x[i % 2048]) + val(w->high[i]);
}
__global__ void ple_batch(Workspace *w, const B *kernel, const B *history) {
    int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.z;
    float a = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int p = t + 3 * j - 9;
        B x = p >= 0 ? w[p].embedding.conv_input[i] : history[(w[t].step.pos + j * 3) % 9 * 8192 + i];
        a += val(x) * val(kernel[i * 4 + j]);
    }
    w[t].residual[i] = val(w[t].residual[i]) + bf(val(w[t].embedding.gated[i]) + silu(bf(a)));
}
__global__ void ple_history(Workspace *w, B *history, int rows) {
    int i = blockIdx.x * 256 + threadIdx.x;
    auto row = w + rows - 9 + blockIdx.z;
    history[(row->step.pos % 9) * 8192 + i] = row->embedding.conv_input[i];
}
