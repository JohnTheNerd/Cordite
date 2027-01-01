// Run only on idle devices.
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <limits>
#include <random>

namespace cordite {
#include "tensor/grouped.cuh"
#include "select.cuh"
}
using namespace cordite;
static void check(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
template <int bits> __global__ void extract(const unsigned *words, int stride, unsigned *out) {
    int i = threadIdx.x;
    out[i] = unpack<bits>(words, i, stride);
}
template <int bits> void test(int stride) {
    // Bit-at-a-time packing exercises both orientations and all word boundaries.
    std::vector<unsigned> words(256 * bits / 32 * stride, 0), expected(256), actual(256);
    for (unsigned i = 0; i < 256; i++) {
        unsigned v = (i * 23 + 5) & ((1 << bits) - 1);
        expected[i] = v;
        for (int k = 0; k < bits; k++) {
            unsigned p = bits * i + k;
            words[p / 32 * stride] |= ((v >> k) & 1u) << (p % 32);
        }
    }
    unsigned *input, *output;
    check(cudaMalloc(&input, words.size() * 4));
    check(cudaMalloc(&output, 256 * 4));
    check(cudaMemcpy(input, words.data(), words.size() * 4, cudaMemcpyHostToDevice));
    extract<bits><<<1, 256>>>(input, stride, output);
    check(cudaMemcpy(actual.data(), output, 256 * 4, cudaMemcpyDeviceToHost));
    require(actual == expected, "Integer unpack mismatch");
    if (stride == 1) {
        pack_tiles<bits><<<1, 32>>>(input, 1);
        check(cudaMemcpy(words.data(), input, words.size() * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 256; i++) {
            int lane = i % 32, j = i / 32;
            unsigned v = (words[lane] >> (4 * (j / 2) + 16 * (j % 2))) & 15;
            if constexpr (bits == 5) {
                auto bytes = reinterpret_cast<unsigned char *>(words.data() + 32);
                v |= ((bytes[lane] >> (j / 2 + 4 * (j % 2))) & 1) << 4;
            }
            require(v == expected[i], "Repacked expert mismatch");
        }
    }
    check(cudaFree(input));
    check(cudaFree(output));
}
// Check the actual dot product, including packed zero-point orientation,
// BF16 dequantization and every lane's FP32 accumulation order.
template <int bits, int group>
__global__ void test_dot(const unsigned *tiles, const unsigned *metadata, const B *input, float *out) {
    int i = blockIdx.x;
    out[i * 32 + threadIdx.x] = tile_dot<bits, group>(
        tiles + i * 8 * bits, metadata + i * (256 / group), input, 0.f, threadIdx.x);
}
template <int bits, int group> void test_quantized_dot() {
    constexpr int n = 256, groups = 256 / group, mask = (1 << bits) - 1;
    constexpr int length = n * groups;
    struct Data {
        unsigned zeros[length * bits / 32], tiles[n * 8 * bits], metadata[length];
        B scales[length], input[256];
        float out[n * 32];
    };
    Data *d;
    check(cudaMallocManaged(&d, sizeof(Data)));
    auto put = [](unsigned *words, int row, int stride, unsigned value) {
        for (int k = 0; k < bits; k++) {
            int bit = bits * row + k;
            words[bit / 32 * stride] |= ((value >> k) & 1u) << (bit % 32);
        }
    };
    std::fill_n(d->zeros, length * bits / 32, 0u);
    std::fill_n(d->tiles, n * 8 * bits, 0u);
    auto zero = [](int r, int g) { return (r * 29 + g * 13) & mask; };
    auto quant = [](int r, int i) { return (r * 17 + i * 19 + i / 32) & mask; };
    for (int i = 0; i < 256; i++)
        d->input[(i % 32) * 8 + i / 32] = float(i - 127) / 103;
    for (int r = 0; r < n; r++) {
        for (int g = 0; g < groups; g++) {
            d->scales[r * groups + g] = float(1 + (r + g) % 19) / 113;
            put(d->zeros + g, r, groups, zero(r, g));
        }
        for (int i = 0; i < 256; i++)
            put(d->tiles + r * 8 * bits, i, 1, quant(r, i));
    }
    pack_tiles<bits><<<n / 8, 256>>>(d->tiles, n);
    pack_params<bits><<<length / 256, 256>>>(d->metadata, d->zeros, d->scales, groups, n);
    test_dot<bits, group><<<n, 32>>>(d->tiles, d->metadata, d->input, d->out);
    check(cudaDeviceSynchronize());
    for (int r = 0; r < n; r++)
        for (int lane = 0; lane < 32; lane++) {
            float expected = 0;
            for (int j = 0; j < 8; j++) {
                int i = j * 32 + lane, g = i / group;
                B w = float(quant(r, i) - zero(r, g)) * float(d->scales[r * groups + g]);
                expected = std::fma(float(w), float(d->input[lane * 8 + j]), expected);
            }
            require(expected == d->out[r * 32 + lane], "Expert dot mismatch");
        }
    check(cudaFree(d));
}
__global__ void unpack_planes(const unsigned *data, const unsigned *masks, Vec8 *output) {
    int r = blockIdx.x, t = threadIdx.x;
    output[r * 256 + t] = join_planes(data + r * 1024, masks[r], t / 32, t % 32);
}
void test_planes() {
    // Cover all BF16 encodings, including negative zero and NaN payloads.
    // Two extra rows force all-common and mixed-exponent tiles.
    constexpr size_t rows = 34, n = rows * 2048;
    unsigned short *in, *out;
    unsigned *data, *masks;
    check(cudaMallocManaged(&in, n * 2));
    check(cudaMallocManaged(&out, n * 2));
    check(cudaMallocManaged(&data, n * 2));
    check(cudaMallocManaged(&masks, rows * 4));
    for (unsigned i = 0; i < 65536; i++)
        in[i] = i;
    for (unsigned i = 65536; i < n; i++)
        in[i] = ((109 + (i % 16)) << 7) | ((i % 2) << 15) | (i % 128);
    in[n - 1] = 0;
    split_planes<<<rows, 256>>>(reinterpret_cast<B *>(in), data, masks);
    unpack_planes<<<rows, 256>>>(data, masks, reinterpret_cast<Vec8 *>(out));
    check(cudaDeviceSynchronize());
    require(masks[32] == 0 && masks[33] == 128, "Unexpected BF16 exception mask");
    require(std::equal(in, in + n, out), "BF16 plane round trip");
    check(cudaFree(in));
    check(cudaFree(out));
    check(cudaFree(data));
    check(cudaFree(masks));
}

// Exercise the eight-position path across projection boundaries and compare
// against a separate serial warp reduction for each position.
void test_eight_projections() {
    constexpr int n = 32;
    Workspace *w;
    B *raw;
    unsigned *packed;
    check(cudaMallocManaged(&w, 8 * sizeof(Workspace)));
    check(cudaMallocManaged(&raw, n * 2048 * sizeof(B)));
    check(cudaMallocManaged(&packed, n * 1025 * sizeof(unsigned)));
    std::mt19937 rng(612);
    for (int i = 0; i < n * 2048; i++)
        raw[i] = B(i % 167 == 0 ? 0.f : (int(rng() % 4096) - 2048) * .00005f);
    for (int r = 0; r < 8; r++)
        for (int i = 0; i < 2048; i++)
            w[r].x[i] = B((int(rng() % 1024) - 512) * .003f);
    auto matrix = reinterpret_cast<B *>(packed);
    split_planes<<<n, 256>>>(raw, packed, packed + n * 1024);
    for (int r = 0; r < 8; r++)
        planes_mv<1><<<n / 2, 64>>>(matrix, w[r].x, w[r].logits, n);
    planes_mv<8><<<n / 2, 64>>>(matrix, w->x, w->logits + n, n);
    project<8><<<n * 2, 64>>>(w->x, {matrix, w->q, n}, {matrix, w->k, n}, {matrix, w->v, n},
                              {matrix, w->z, n});
    check(cudaDeviceSynchronize());
    for (int r = 0; r < 8; r++) {
        auto &a = w[r];
        for (int j = 0; j < n; j++) {
            require(a.logits[j] == a.logits[n + j], "Batched vocabulary projection mismatch");
            for (const B *p : {a.q, a.k, a.v, a.z})
                require(float(p[j]) == float(B(a.logits[j])), "Batched attention projection mismatch");
        }
    }
    check(cudaFree(packed));
    check(cudaFree(raw));
    check(cudaFree(w));
}

void shortlist_ties() {
    float *logits;
    Candidate *output;
    check(cudaMallocManaged(&logits, (vocab / 2) * sizeof(float)));
    check(cudaMallocManaged(&output, shortlist * sizeof(Candidate)));
    std::fill_n(logits, vocab / 2, 1.f);
    logits[vocab / 2 - 1] = 2.f;
    local_top<<<tiles, 256>>>(logits, output, vocab / 2);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < keep; i++)
        require(output[i].id == vocab / 2 + i, "Shortlist tie");
    require(output[shortlist - keep].id == vocab - 1, "Last tile maximum");
    // A stale score in the gap must never be used. Penalizing the first
    // remapped ID should instead select its next neighbor on rank one.
    Step *step;
    PresenceMask *mask;
    check(cudaMallocManaged(&step, sizeof(Step)));
    check(cudaMallocManaged(&mask, sizeof(PresenceMask)));
    *step = {};
    *mask = {};
    step->seen = mask->bits;
    step->presence = 1.5f;
    for (int width : {draft_small, draft_wide}) {
        mask->add(width);
        logits[width] = 1000.f;
        local_top<<<tiles, 256>>>(logits, output, vocab / 2, false, step, width);
        check(cudaDeviceSynchronize());
        require(output[0].id == width + 1 && output[0].value == 1.f, "Remapped penalty");
        require(output[width / tile * keep].value == -FLT_MAX, "Stale draft gap");
        require(output[shortlist - keep].id == vocab - 1, "Draft tail mapping");
        logits[width] = 1.f;
    }
    // Without a middle copy, rank one projects only its original tail.
    local_top<<<tiles, 256>>>(logits, output, vocab / 2, false, step, 0);
    check(cudaDeviceSynchronize());
    require(output[0].value == -FLT_MAX && output[shortlist - keep].id == vocab - 1,
            "Local draft tail mapping");
    check(cudaFree(step));
    check(cudaFree(mask));
    check(cudaFree(logits));
    check(cudaFree(output));
}
__global__ void route_test(float *scores, Routing *r) {
    route(scores, r);
}
void ties() {
    float *logits;
    Routing *r;
    check(cudaMalloc(&logits, 256 * sizeof(float)));
    check(cudaMemset(logits, 0, 256 * sizeof(float)));
    check(cudaMalloc(&r, sizeof(Routing)));
    route_test<<<1, 32>>>(logits, r);
    Routing actual;
    check(cudaMemcpy(&actual, r, sizeof(actual), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 8; i++)
        require(actual.id[i] == i && actual.weight[i] == 0.125f, "Routing tie mismatch");
    std::array<float, 256> scores;
    std::array<int, 256> ids;
    for (int shift : {0, 20, 22, 23}) {
        std::iota(ids.begin(), ids.end(), 0);
        for (int i : ids)
            scores[i] = float((i * 17) % 21 - shift);
        scores[35] = -0.f;
        scores[91] = 0.f;
        if (shift == 23) {
            // Seven clear winners and two FP32 scores that tie in BF16.
            for (int j = 0; j < 7; ++j)
                scores[151 - 3 * j] = 2.f + .125f * j;
            scores[42] = 1.f;
            scores[61] = 1.001f;
        }
        auto rounded = [&](int i) { return float(B(scores[i])); };
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return rounded(a) > rounded(b); });
        float peak = rounded(ids[0]), total = 0;
        for (int i = 0; i < 8; i++)
            total += std::exp(rounded(ids[i]) - peak);
        std::sort(ids.begin(), ids.begin() + 8);
        check(cudaMemcpy(logits, scores.data(), sizeof(scores), cudaMemcpyHostToDevice));
        route_test<<<1, 32>>>(logits, r);
        check(cudaMemcpy(&actual, r, sizeof(actual), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 8; i++) {
            require(actual.id[i] == ids[i], "Signed routing or tie mismatch");
            float expected = float(B(std::exp(rounded(ids[i]) - peak) / total));
            require(actual.weight[i] == expected, "BF16 probability or expert ordering mismatch");
        }
    }
    check(cudaFree(r));
    check(cudaFree(logits));
}
__global__ void expand_test(SparseWorkspace *s, Step *pos, int *result) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < visible(pos->pos + 1))
        result[i] = token_at(i, pos->pos + 1, s->selected);
}
void qsa_test() {
    SparseWorkspace *s;
    Step *pos;
    int *result;
    check(cudaMallocManaged(&s, sizeof(SparseWorkspace)));
    check(cudaMallocManaged(&pos, sizeof(Step)));
    check(cudaMallocManaged(&result, sizeof(int) * visible_max));
    for (int length : {2047, 2048, 2049, 2051, 2052, 2055, 4099, 4100, 16384, 16388, 32768, limit - 1,
                       limit, limit + 1, long_limit - 1, long_limit}) {
        pos->pos = length - 1;
        std::vector<int> blocks(length / 4);
        std::iota(blocks.begin(), blocks.end(), 0);
        for (int b : blocks)
            s->relevance[b] = (b * 179) % 101;
        if (length / 4 > 512)
            std::stable_sort(blocks.begin(), blocks.end(),
                             [&](int a, int b) { return s->relevance[a] > s->relevance[b]; });
        select_blocks<<<1, 256>>>(s, pos);
        expand_test<<<9, 256>>>(s, pos, result);
        check(cudaDeviceSynchronize());
        int n = 0;
        for (int b = 0; b < std::min(length / 4, 512); b++)
            for (int j = 0; j < 4; j++)
                require(result[n++] == 4 * blocks[b] + j, "Sparse block ordering");
        for (int j = length - length % 4; j < length; j++)
            require(result[n++] == j, "Missing tail");
    }
    check(cudaFree(s));
    check(cudaFree(pos));
    check(cudaFree(result));
}

// Compare all 32 value heads against a scalar double-precision recurrence.
// The state persists through multiple decay, update and query operations.
__global__ void gated_sample(B *out) {
    *out = gated_output(.7265625f, 1.234375f, .671875f, .25f);
}
void activation_boundaries() {
    // Independent PyTorch BF16 examples. The unrounded fused versions
    // give 0.34765625, 0.328125 and 0.337890625 respectively.
    struct Data {
        Step step;
        B input[4096], kernel[4096 * 4], history[3 * 4096], output[256], gate;
    };
    Data *d;
    check(cudaMallocManaged(&d, sizeof(Data)));
    check(cudaMemset(d, 0, sizeof(Data)));
    check(cudaDeviceSynchronize());
    d->input[0] = .81640625f;
    d->kernel[3] = .671875f;
    d->input[1] = .7265625f;
    d->input[257] = .671875f;
    swiglu<<<1, 256>>>(d->input, d->output, 256);
    conv<1><<<16, 256>>>(d->input, d->kernel, d->history, &d->step);
    gated_sample<<<1, 1>>>(&d->gate);
    check(cudaDeviceSynchronize());
    require(float(d->input[0]) == .345703125f, "Convolution must round before SiLU");
    require(float(d->output[8]) == .330078125f, "SiLU must round before multiplication");
    require(float(d->gate) == .33984375f, "Gated normalization precision");
    check(cudaFree(d));
}

void recurrence() {
    struct Data {
        B qkv[8192], a[32], b[32], logA[32], dt[32], y[4096];
        float state[32 * 128 * 128];
    };
    Data *x;
    check(cudaMallocManaged(&x, sizeof(Data)));
    check(cudaMemset(x, 0, sizeof(Data)));
    check(cudaDeviceSynchronize());
    std::vector<double> state(32 * 128 * 128, 0);
    double max_state = 0, max_output = 0;
    for (int step = 0; step < 5; step++) {
        for (int i = 0; i < 8192; i++)
            x->qkv[i] = float((i * 119 + step * 89) % 173 - 86) / 64;
        for (int h = 0; h < 32; h++) {
            x->a[h] = float(h - 16) / 8;
            x->b[h] = float(step - h) / 12;
            x->dt[h] = float(h - 4) / 32;
            x->logA[h] = float(6 - h) / 16;
        }
        delta<<<128, 256>>>(x->qkv, x->a, x->b, x->logA, x->dt, x->state, x->y);
        check(cudaDeviceSynchronize());
        for (int h = 0; h < 32; h++) {
            int off = h / 2 * 128;
            double q[128], k[128], qq = 1e-6, kk = 1e-6;
            for (int i = 0; i < 128; i++) {
                q[i] = float(x->qkv[off + i]);
                k[i] = float(x->qkv[2048 + off + i]);
                qq += q[i] * q[i];
                kk += k[i] * k[i];
            }
            for (int i = 0; i < 128; i++) {
                q[i] /= std::sqrt(qq * 128);
                k[i] /= std::sqrt(kk);
            }
            double beta = float(B(1. / (1 + std::exp(-double(float(x->b[h]))))));
            double dt = double(float(x->a[h])) + float(x->dt[h]);
            double decay = std::exp(-std::exp(double(float(x->logA[h]))) * std::log1p(std::exp(dt)));
            for (int j = 0; j < 128; j++) {
                double prediction = 0, result = 0;
                for (int i = 0; i < 128; i++) {
                    int index = (h * 128 + i) * 128 + j;
                    state[index] *= decay;
                    prediction += state[index] * k[i];
                }
                double delta_v = (float(x->qkv[4096 + h * 128 + j]) - prediction) * beta;
                for (int i = 0; i < 128; i++) {
                    int index = (h * 128 + i) * 128 + j;
                    state[index] += k[i] * delta_v;
                    max_state = std::max(max_state, std::abs(state[index] - x->state[index]));
                    result += state[index] * q[i];
                }
                max_output = std::max(max_output, std::abs(result - float(x->y[h * 128 + j])));
            }
        }
    }
    check(cudaFree(x));
    std::cout << "recurrence max_state_error=" << max_state << " max_bf16_output_error=" << max_output
              << "\n";
    require(max_state < 1e-5 && max_output < 0.001, "Recurrence regression");
}

// Round BF16 values to E5M2 with an independent host implementation,
// then compare device attention against the same values stored in BF16.
float e5_ref(float x) {
    if (x == 0)
        return x;
    float step = std::ldexp(1.f, std::max(-14, std::ilogb(std::abs(x))) - 2);
    return std::clamp(std::nearbyint(x / step) * step, -57344.f, 57344.f);
}
void long_kv_test() {
    constexpr size_t plane = size_t(long_limit) * 256;
    constexpr size_t last = plane - 256;
    Workspace *w;
    B *ref;
    E5 *compact;
    check(cudaMallocManaged(&w, 2 * sizeof(Workspace)));
    check(cudaMemset(w, 0, 2 * sizeof(Workspace)));
    check(cudaMalloc(&ref, plane * 2 * sizeof(B)));
    check(cudaMalloc(&compact, plane * 2 * sizeof(E5)));
    check(cudaMemset(ref, 0, plane * 2 * sizeof(B)));
    check(cudaMemset(compact, 0, plane * 2 * sizeof(E5)));
    check(cudaDeviceSynchronize());
    w->step.pos = long_limit - 1;
    for (int j = 0; j < block_budget; j++)
        w->sparse.selected[j] = long_limit / 4 - 1 - j;
    for (int i = 0; i < 256; i++) {
        w->k[i] = float((i * 13) % 43 - 21);
        w->v[i] = std::ldexp(float(i % 31 - 15), i / 8 - 20);
        for (int h = 0; h < 8; h++)
            w->q[h * 512 + i] = w->k[i];
    }
    w[1] = w[0];
    rope_kv<<<9, 256>>>(w, w->z, w->z, ref, ref + plane);
    auto v = w + 1;
    rope_kv<<<9, 256>>>(v, v->z, v->z, compact, compact + plane);
    check(cudaDeviceSynchronize());
    for (size_t index : {last, last + plane}) {
        B row[256];
        E5 stored[256];
        check(cudaMemcpy(row, ref + index, sizeof(row), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(stored, compact + index, sizeof(stored), cudaMemcpyDeviceToHost));
        for (int t = 0; t < 256; t++) {
            row[t] = e5_ref(float(row[t]));
            require(float(stored[t]) == float(row[t]), "E5M2 cache conversion");
        }
        check(cudaMemcpy(ref + index, row, sizeof(row), cudaMemcpyHostToDevice));
    }
    auto verify = [](Workspace *a, auto keys) {
        if constexpr (std::is_same_v<decltype(keys), E5 *>)
            score_keys<2><<<dim3(4, 96), 256>>>(a->q, keys, &a->step, &a->sparse);
        else
            score_keys<<<dim3(8, 96), 256>>>(a->q, keys, &a->step, &a->sparse);
        attend<<<dim3(8, 2), 128>>>(a->q, keys + plane, &a->step, &a->sparse, a->y, nullptr);
    };
    verify(w, ref);
    verify(v, compact);
    check(cudaDeviceSynchronize());
    int nonzero = 0;
    for (int h = 0; h < 8; ++h)
        for (int j = 0; j < budget; ++j)
            require(w->sparse.scores[h][j] == v->sparse.scores[h][j], "Long KV scores");
    for (int i = 0; i < 2048; ++i) {
        nonzero += float(w->y[i]) != 0;
        require(float(w->y[i]) == float(v->y[i]), "Long KV attention");
    }
    require(nonzero > 128, "Trivial long KV fixture");
    check(cudaFree(w));
    check(cudaFree(ref));
    check(cudaFree(compact));
}

void selection_ties() {
    for (int d = 0; d < 2; d++) {
        check(cudaSetDevice(d));
        SparseWorkspace *s;
        Step *step;
        check(cudaMallocManaged(&s, sizeof(SparseWorkspace)));
        check(cudaMallocManaged(&step, sizeof(Step)));
        std::mt19937 rng(812);
        int cases = 0;
        for (int mode = 0; mode < 8; mode++)
            for (int n : {513, 1023, 1024, 1025, 1536, 2027, 2048, 2049, 3072, 4027, 4095, 4096, 4097,
                          4301, 4608, 5119, 5120, 5121}) {
                step->pos = 4 * n - 1;
                std::vector<int> ids(n);
                std::iota(ids.begin(), ids.end(), 0);
                for (int i = 0; i < n; i++) {
                    float x = 0;
                    switch (mode) {
                    case 0:
                        x = (rng() % 2000) / 157.5f;
                        break;
                    case 1:
                        x = float(rng() % 5);
                        break;
                    case 2:
                        x = 0;
                        break;
                    case 3:
                        x = std::ldexp(1.f + float(rng() % 16) / 16, int(rng() % 100) - 50);
                        break;
                    case 4:
                        x = i < 512 ? 127.f : 0;
                        break;
                    case 5:
                        x = i < 511 ? 127.f : 0;
                        break;
                    case 6:
                        x = i % 2 ? 0 : 0.00000000000001f;
                        break;
                    case 7:
                        x = i < 1024 ? 1 : 0;
                        break;
                    }
                    s->relevance[i] = x;
                }
                std::stable_sort(ids.begin(), ids.end(),
                                 [&](int i, int j) { return s->relevance[i] > s->relevance[j]; });
                select_medium<<<1, 256>>>(s, step);
                check(cudaDeviceSynchronize());
                require(std::equal(ids.begin(), ids.begin() + 512, s->selected),
                        "Sparse ID ordering mismatch");
                cases++;
            }
        printf("gpu=%d stable cases=%d\n", d, cases);
        check(cudaFree(s));
        check(cudaFree(step));
    }
}

// Exercise empty ranks, 64 distinct local jobs, all eight rows choosing
// the same set, and every possible partial group including a tail of three.
// Compare the entire buffer, including the skipped and future blocks.
template <int N> static void verify_scores(Workspace *w, B *keys) {
    std::mt19937 rng(543 + N);
    std::vector<float> expected(N * (long_limit / 4));
    for (int end : {1024, 2051, 2052, 2054, 4096, 16387, 65536, 261120, long_limit - 128}) {
        for (int i = 0; i < N; i++) {
            w[i].step.base = 128;
            w[i].step.pos = end - N + i;
            for (B &x : w[i].sparse.qk)
                x = float(int(rng() % 2001) - 1000) / 139;
            std::fill_n(w[i].sparse.relevance, long_limit / 4, -1.f);
        }
        score_blocks<<<dim3(128, 1, N), 256>>>(&w->sparse, keys, &w->step);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < N; i++) {
            std::copy_n(w[i].sparse.relevance, long_limit / 4, expected.data() + i * (long_limit / 4));
            std::fill_n(w[i].sparse.relevance, long_limit / 4, -1.f);
        }
        for (bool scan : {false, true}) {
            if (scan)
                scan_keys<<<dim3(N, 512), 128>>>(w, keys);
            else if constexpr (N >= 2)
                score_verify<N><<<1024, 128>>>(w, keys);
            else
                continue;
            check(cudaDeviceSynchronize());
            for (int i = 0; i < N; i++) {
                require(!std::memcmp(expected.data() + i * (long_limit / 4), w[i].sparse.relevance,
                                     sizeof(w[i].sparse.relevance)), "Index score mismatch");
                std::fill_n(w[i].sparse.relevance, long_limit / 4, -1.f);
            }
        }
    }
}

static void stripe_mixers(Workspace *w) {
    B *weights;
    check(cudaMallocManaged(&weights, 260 * 8192 * sizeof(B)));
    std::mt19937 rng(3367);
    for (int i = 0; i < 260 * 8192; ++i)
        weights[i] = float(int(rng() % 1001) - 500) / 32000;
    for (int r = 0; r < max_verify; ++r)
        for (B &x : w[r].normalized)
            x = float(int(rng() % 1001) - 500) / 300;
    for (int n = 2; n <= max_verify; ++n) {
        for (int outputs : {256, 260}) {
            B *inject = outputs == 260 ? weights + 256 * 8192 : nullptr;
            std::vector<B> ref(260 * n);
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < n; ++i) {
                    std::fill_n(w[i].gates, 4, B(-3.f));
                    std::fill_n(w[i].low, 256, B(-3.f));
                }
                if (!pass)
                    hc_down<<<dim3(outputs / 2, 1, n), 64>>>(w->normalized, weights, inject,
                                                              w->low, w->gates);
                else
                    hc_down<1, true><<<outputs, 32 * n>>>(w->normalized, weights, inject,
                                                          w->low, w->gates);
                check(cudaDeviceSynchronize());
                for (int i = 0; i < n; ++i) {
                    auto expected = ref.data() + 260 * i;
                    if (!pass) {
                        std::copy_n(w[i].low, 256, expected);
                        std::copy_n(w[i].gates, 4, expected + 256);
                    } else
                        require(!std::memcmp(expected, w[i].low, sizeof(w[i].low)) &&
                                    !std::memcmp(expected + 256, w[i].gates, sizeof(w[i].gates)),
                                "Striped residual mixer mismatch");
                }
            }
        }
    }
    check(cudaFree(weights));
}

static void verify_scores() {
    Workspace *w;
    B *keys;
    check(cudaMallocManaged(&w, max_verify * sizeof(Workspace)));
    check(cudaMallocManaged(&keys, long_limit * 32 * sizeof(B)));
    for (int i = 0; i < long_limit * 32; i++)
        keys[i] = float((i * 23 + i / 97) % 997 - 498) / 89;
    verify_scores<1>(w, keys);
    verify_scores<2>(w, keys);
    verify_scores<3>(w, keys);
    verify_scores<4>(w, keys);
    verify_scores<5>(w, keys);
    check(cudaFree(keys));
    stripe_mixers(w);
    check(cudaFree(w));
}

static void grouped_routes(int rank) {
    Workspace *w;
    check(cudaMallocManaged(&w, 8 * sizeof(Workspace)));
    for (int rows : {2, 3, 4, 5, 8}) {
        for (int shared = 0; shared <= rows; ++shared) {
            for (int owner : {0, 1}) {
                int counts[256]{}, seen[64]{};
                for (int i = 0; i < 64; ++i) {
                    int expert = 2 * (i / 8 < shared ? i % 8 : i + 8) + owner;
                    w[i / 8].routing.id[i % 8] = expert;
                    if (i < rows * 8 && (expert & 1) == rank)
                        ++counts[expert];
                }
                collect_decode<<<1, 128>>>(w, rank, rows);
                check(cudaDeviceSynchronize());
                int expected = 0;
                for (int n : counts)
                    expected += (n + 3) / 4;
                require(w->groups.size == expected, "Decode group count");
                for (int i = 0; i < expected; ++i) {
                    const auto &job = w->groups.jobs[i];
                    require(job.count > 0 && job.count <= 4, "Decode group size");
                    for (int j = 0; j < job.count; ++j) {
                        int t = job.slots[j];
                        require(t >= 0 && t < 64 && w[t / 8].routing.id[t % 8] == job.expert,
                                "Decode group destination");
                        ++seen[t];
                    }
                }
                for (int t = 0; t < 64; ++t)
                    require(seen[t] == (t < rows * 8 && rank == owner), "Missing or repeated decode slot");
            }
        }
    }
    check(cudaFree(w));
}

namespace cordite::tensor {
#include "tensor/kernels.cuh"
#include "tensor/prefill.cuh"
#include "tensor/warp.cuh"
}
static void causal_tail() {
    // Compare two rank-local 16-query bands with one 32-query band.
    // Include a nonzero KV offset and a partly occupied final key tile.
    constexpr int start = 2304, base = 128, stride = 640;
    constexpr int key_count = (base / 4 + stride) * 128;
    cordite::tensor::Workspace *w;
    B *keys;
    float *scores;
    check(cudaMallocManaged(&w, 32 * sizeof(*w)));
    check(cudaMallocManaged(&keys, key_count * sizeof(B)));
    check(cudaMallocManaged(&scores, 64 * stride * sizeof(float)));
    std::fill_n(scores, 64 * stride, -1.f);
    for (int i = 0; i < key_count; ++i)
        keys[i] = float(i % 37 - 18) / 17;
    for (int i = 0; i < 32; ++i) {
        w[i].step.base = base;
        w[i].step.pos = start + i;
        w[i].sparse.relevance = scores + i * stride;
        for (int j = 0; j < 512; ++j)
            w[i].sparse.qk[j] = float((i * 17 + j) % 43 - 21) / 19;
    }
    cordite::tensor::causal_index<16><<<stride / 64, 128>>>(w, keys);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < 32; ++i)
        w[i].sparse.relevance = scores + (32 + i) * stride;
    for (int offset : {0, 16})
        cordite::tensor::causal_index<8><<<stride / 64, 128>>>(w + offset, keys);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < stride; ++j) {
            float x = scores[i * stride + j];
            require(x == scores[(32 + i) * stride + j], "Tail index score changed");
            require(j < (start + i + 1) / 4 ? x >= 0 : x == -1, "Tail index visibility");
        }
    check(cudaFree(scores));
    check(cudaFree(keys));
    check(cudaFree(w));
}
static void dense_columns() {
    // Exercise separate and aliased conversion plus fused plane restoration.
    constexpr int rows = 32, width = 2048, count = rows * width;
    unsigned short *packed, *out;
    unsigned *planes;
    check(cudaMallocManaged(&packed, count * sizeof(B)));
    check(cudaMallocManaged(&out, count * sizeof(B)));
    check(cudaMallocManaged(&planes, count * sizeof(B) + rows * sizeof(unsigned)));
    for (int i = 0; i < count; ++i)
        packed[i / 256 * 256 + i % 32 * 8 + i % 256 / 32] = i;
    auto verify = [](unsigned short *data) {
        check(cudaDeviceSynchronize());
        for (int i = 0; i < count; ++i)
            require(data[i] == i, "Dense column order");
    };
    auto src = reinterpret_cast<B *>(packed);
    auto dest = reinterpret_cast<B *>(out);
    split_planes<<<rows, 256>>>(src, planes, planes + count / 2);
    cordite::tensor::restore_planes<<<rows, 256>>>(planes, rows, dest);
    verify(out);
    check(cudaMemset(out, 0, count * sizeof(B)));
    cordite::tensor::restore_columns<<<rows, 256>>>(src, dest);
    verify(out);
    cordite::tensor::restore_columns<<<rows, 256>>>(src, src);
    verify(packed);
    check(cudaFree(planes));
    check(cudaFree(out));
    check(cudaFree(packed));
}
static void exact_selection() {
    using W = cordite::tensor::Workspace;
    W *w;
    Workspace *scalar;
    check(cudaMallocManaged(&scalar, sizeof(Workspace)));
    float *x;
    check(cudaMallocManaged(&w, sizeof(W)));
    check(cudaMallocManaged(&x, (long_limit / 4) * sizeof(float)));
    w->sparse.relevance = x;
    std::mt19937 rng(482);
    for (int n : {513, 1024, 1025, 4097, 131071, int(long_limit / 4)}) {
        std::vector<int> order(n);
        for (int mode = 0; mode < 6; mode++) {
            for (int i = 0; i < n; i++) {
                // Equal scores, partial ties with 511 higher scores, a tie
                // across scan tiles, a tight ULP cluster, and a broad tail.
                if (mode == 0)
                    x[i] = (i % 2) ? 0.f : -0.f;
                else if (mode == 1)
                    x[i] = i >= n - 511 ? 2.f : 1.f;
                else if (mode == 2)
                    x[i] = (i % 10 == 0) ? 1.f : 0.f;
                else if (mode == 3)
                    x[i] = 1.f + (rng() % 8192) * 0x1p-23f;
                else if (mode == 4)
                    x[i] = float(rng());
                else
                    x[i] = i == n - 1 ? std::numeric_limits<float>::max() : float(i % 19);
            }
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return x[a] > x[b]; });
            w->step.pos = 4 * n - 1;
            scalar->step.pos = w->step.pos;
            std::copy_n(x, n, scalar->sparse.relevance);
            select_exact<<<1, 512>>>(w);
            select_exact<<<1, 512>>>(scalar);
            check(cudaDeviceSynchronize());
            require(std::equal(order.begin(), order.begin() + block_budget, w->sparse.selected),
                    "Prefill selector order or cutoff mismatch");
            require(std::equal(order.begin(), order.begin() + block_budget, scalar->sparse.selected),
                    "Decode selector order or cutoff mismatch");
            std::fill_n(scalar->sparse.selected, block_budget, -1);
            select_exact<8><<<1, 512>>>(scalar);
            check(cudaDeviceSynchronize());
            require(std::equal(order.begin(), order.begin() + block_budget, scalar->sparse.selected),
                    "Batched selector order or cutoff mismatch");
        }
    }
    check(cudaFree(x));
    check(cudaFree(scalar));
    check(cudaFree(w));
}

// Offline only. Every stage receives fresh reference inputs via stdin.
// The parent owns the HF model. This process holds a single rank's test tensors.
__global__ void isolated_route(Workspace *w) {
    auto &row = w[blockIdx.x];
    route(row.scores, &row.routing);
}

static void layer_ops() {
    using T = cordite::tensor::Workspace;
    int n;
    require(bool(std::cin.read(reinterpret_cast<char *>(&n), sizeof(n))) && n >= 4 && n <= 1024,
            "Invalid replay size");
    Workspace *w;
    T *t;
    State *state;
    cordite::tensor::DeltaRow *data;
    check(cudaMalloc(&w, n * sizeof(*w)));
    check(cudaMalloc(&t, n * sizeof(*t)));
    check(cudaMalloc(&state, sizeof(*state)));
    check(cudaMalloc(&data, 8 * cordite::tensor::batch_rows * sizeof(*data)));
    std::vector<void *> allocated;
    auto read = [&](void *dst, size_t stride, size_t size, int rows) {
        std::vector<char> bytes(rows * size);
        require(bool(std::cin.read(bytes.data(), bytes.size())), "Truncated operation input");
        check(cudaMemcpy2D(dst, stride, bytes.data(), size, size, rows, cudaMemcpyHostToDevice));
    };
    auto matrix = [&](int count) {
        B *m;
        check(cudaMalloc(&m, count * sizeof(B)));
        allocated.push_back(m);
        read(m, count * sizeof(B), count * sizeof(B), 1);
        return m;
    };
    auto input = [&](B *dst, int width) {
        read(dst, sizeof(*w), width * sizeof(B), n);
    };
    auto emit = [&](const void *src, size_t width, size_t stride = sizeof(Workspace)) {
        std::vector<char> bytes(width * n);
        check(cudaMemcpy2D(bytes.data(), width, src, stride, width, n, cudaMemcpyDeviceToHost));
        require(bool(std::cout.write(bytes.data(), bytes.size())), "Operation output failed");
    };
    auto grid = [n](int x) { return dim3(x, 1, n); };
    std::vector<Step> steps(n);
    for (int i = 0; i < n; ++i)
        steps[i].pos = i;
    for (auto [dst, pitch] : {std::pair{&w->step, sizeof(*w)}, std::pair{&t->step, sizeof(*t)}})
        check(cudaMemcpy2D(dst, pitch, steps.data(), sizeof(Step), sizeof(Step), n, cudaMemcpyHostToDevice));

    input(w->residual, 8192);
    auto scale = matrix(8192);
    norm<true><<<grid(4), 256>>>(w->residual, scale, w->normalized);
    emit(w->normalized, 8192 * sizeof(B));
    input(w->normalized, 8192);
    auto down = matrix(256 * 8192);
    auto injection = matrix(4 * 8192);
    hc_down<<<grid(130), 64>>>(w->normalized, down, injection, w->low, w->gates);
    emit(w->low, 256 * sizeof(B));
    emit(w->gates, 4 * sizeof(B));
    input(w->low, 256);
    auto up = matrix(8192 * 256);
    for (int i = 0; i < n; ++i)
        hc_up<1><<<512, 128>>>(w[i].low, up, w[i].normalized, w[i].x);
    emit(w->x, 2048 * sizeof(B));

    input(w->x, 2048);
    auto proj = matrix(4096 * 2048);
    unsigned *planes;
    check(cudaMalloc(&planes, 4096 * 1025 * sizeof(unsigned)));
    split_planes<<<4096, 256>>>(proj, planes, planes + 4096 * 1024);
    for (int i = 0; i < n; ++i)
        planes_mv<1><<<2048, 64>>>(reinterpret_cast<B *>(planes), w[i].x, w[i].q, 4096);
    emit(w->q, 4096 * sizeof(B));
    input(w->q, 4096);
    input(w->a, 16);
    input(w->b, 16);
    auto filter = matrix(4096 * 4);
    auto log_a = matrix(16);
    auto dt = matrix(16);
    auto copy = [&](B *dst, B *src, int width) {
        check(cudaMemcpy2D(dst, sizeof(T), src, sizeof(*w), width * sizeof(B), n, cudaMemcpyDeviceToDevice));
    };
    copy(t->q, w->q, 4096);
    copy(t->q + 6144, w->a, 16);
    copy(t->q + 6160, w->b, 16);
    check(cudaMemset(state, 0, sizeof(*state)));
    cordite::tensor::delta_prepare<<<grid(8), 128>>>(t, log_a, dt, data, filter, state->conv[0]);
    cordite::tensor::warp_delta<6, 3><<<74, 224>>>(t, data, state->delta[0], n);
    emit(t->v, 2048 * sizeof(B), sizeof(T));
    check(cudaMemset(state, 0, sizeof(*state)));
    conv<1><<<16, 256>>>(w->q, filter, state->conv[0], &w->step, nullptr, nullptr, n);
    emit(w->q, 4096 * sizeof(B));
    input(w->q, 4096);
    delta<16><<<64, 256>>>(w->q, w->a, w->b, log_a, dt, state->delta[0], w->v, n);
    emit(w->v, 2048 * sizeof(B));
    input(w->v, 2048);
    input(w->z, 2048);
    auto gated = matrix(128);
    gated_norm<<<grid(16), 128>>>(w->v, gated, w->z, w->y, nullptr);
    emit(w->y, 2048 * sizeof(B));
    input(w->y, 4096);
    auto out = matrix(1024 * 4096);
    for (int i = 0; i < n; ++i)
        dense<4096, 1><<<128, 256>>>(out, w[i].y, w[i].block, 1024);
    emit(w->block, 1024 * sizeof(B));
    input(w->block, 2048);
    input(w->gates, 4);
    inject<<<grid(32), 256>>>(w->residual, w->block, w->gates);
    emit(w->residual, 8192 * sizeof(B));
    input(w->x, 2048);
    auto router = matrix(256 * 2048);
    for (int i = 0; i < n; ++i)
        dense<2048, 1><<<32, 256>>>(router, w[i].x, w[i].scores, 256);
    emit(w->scores, 256 * sizeof(float));
    read(w->scores, sizeof(Workspace), 256 * sizeof(float), n);
    isolated_route<<<n, 32>>>(w);
    emit(w->routing.id, 8 * sizeof(int));
    emit(w->routing.weight, 8 * sizeof(float));
    require(std::cin.peek() == EOF, "Unexpected operation suffix");
    for (auto p : allocated)
        check(cudaFree(p));
    for (void *p : std::vector<void *>{planes, data, state, t, w})
        check(cudaFree(p));
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--layer-ops") {
        layer_ops();
        return 0;
    }
    require(argc == 1, "Unexpected device test option");
    selection_ties();
    for (int d = 0; d < 2; d++) {
        check(cudaSetDevice(d));
        for (int stride : {1, 2, 4, 16, 32}) {
            test<4>(stride);
            test<5>(stride);
        }
        test_quantized_dot<4, 64>();
        test_quantized_dot<4, 128>();
        test_quantized_dot<5, 128>();
        grouped_routes(d);
        verify_scores();
        test_planes();
        test_eight_projections();
        shortlist_ties();
        activation_boundaries();
        dense_columns();
        recurrence();
        ties();
        qsa_test();
        causal_tail();
        exact_selection();
        long_kv_test();
        std::cout << "E5M2 boundary conversion and attention matched at 1048576\n";
        std::cout << "gpu=" << d << " BF16 planes, INT4, INT5, route ties and QSA selection passed\n";
    }
}
