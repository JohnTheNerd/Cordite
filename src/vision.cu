#include "service.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
namespace cordite {
namespace {
using BF = __nv_bfloat16;
constexpr int dim = 1152, patch = 1536, ff = 4304, merged = 4608, maxrows = 1024;
void check(cudaError_t e) {
    require(e == cudaSuccess, cudaGetErrorString(e));
}
void check(cublasStatus_t e) {
    require(e == CUBLAS_STATUS_SUCCESS, "Vision GEMM failed");
}
__device__ int ycoord(int row, int w) {
    return row / 4 / (w / 2) * 2 + (row / 2) % 2;
}
__device__ int xcoord(int row, int w) {
    return row / 4 % (w / 2) * 2 + row % 2;
}
__global__ void patches(const unsigned char *rgb, BF *x, int w) {
    int r = blockIdx.x;
    for (int i = threadIdx.x; i < patch; i += blockDim.x) {
        int y = ycoord(r, w) * 16 + i / 16 % 16, xp = xcoord(r, w) * 16 + i % 16;
        x[r * patch + i] = float(rgb[(y * w * 16 + xp) * 3 + i / 512]) / 127.5f - 1.f;
    }
}
__global__ void position(BF *x, const BF *grid, int h, int w) {
    int r = blockIdx.x;
    float fy = ycoord(r, w) * 47.f / (h - 1), fx = xcoord(r, w) * 47.f / (w - 1);
    int y = int(fy), z = int(fx), y1 = min(y + 1, 47), z1 = min(z + 1, 47);
    fy -= y;
    fx -= z;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float a =
            float(grid[(y * 48 + z) * dim + i]) * (1 - fx) + float(grid[(y * 48 + z1) * dim + i]) * fx;
        float b = float(grid[(y1 * 48 + z) * dim + i]) * (1 - fx) +
                  float(grid[(y1 * 48 + z1) * dim + i]) * fx;
        x[r * dim + i] += BF(a * (1 - fy) + b * fy);
    }
}
__device__ float reduce(float v, bool maximum = false) {
    __shared__ float tmp[256];
    int t = threadIdx.x;
    tmp[t] = v;
    __syncthreads();
    for (int n = 128; n; n /= 2) {
        if (t < n)
            tmp[t] = maximum ? fmaxf(tmp[t], tmp[t + n]) : tmp[t] + tmp[t + n];
        __syncthreads();
    }
    float a = tmp[0];
    __syncthreads();
    return a;
}
__global__ void norm(const BF *in, BF *out, const BF *w, const BF *bias) {
    int offset = blockIdx.x * dim;
    float sum = 0;
    for (int i = threadIdx.x; i < dim; i += 256)
        sum += float(in[offset + i]);
    float mean = reduce(sum) / dim;
    sum = 0;
    for (int i = threadIdx.x; i < dim; i += 256) {
        float d = float(in[offset + i]) - mean;
        sum += d * d;
    }
    float scale = rsqrtf(reduce(sum) / dim + 1e-6f);
    for (int i = threadIdx.x; i < dim; i += 256)
        out[offset + i] = (float(in[offset + i]) - mean) * scale * float(w[i]) + float(bias[i]);
}
__global__ void activate(const float *acc, BF *out, const BF *bias, int n, int act, bool add) {
    for (int k = threadIdx.x; k < n; k += 256) {
        int i = blockIdx.x * n + k;
        BF a = acc[i] + float(bias[k]);
        float x = float(a);
        if (act == 1)
            a = .5f * x * (1.f + tanhf(.7978845608f * x * (1.f + .044715f * x * x)));
        if (act == 2)
            a = .5f * x * (1.f + erff(.7071067812f * x));
        out[i] = add ? out[i] + a : a;
    }
}
__global__ void rotary(BF *qkv, int w) {
    int row = blockIdx.x;
    for (int i = threadIdx.x; i < dim; i += 256) {
        int d = i % 36;
        float p = d < 18 ? ycoord(row, w) : xcoord(row, w);
        float angle = p * powf(10000.f, -float(d % 18) / 18.f);
        BF *x = qkv + row * (3 * dim) + (i / 36) * 72 + d;
        float a = float(x[0]), b = float(x[36]), c = cosf(angle), s = sinf(angle);
        x[0] = a * c - b * s;
        x[36] = a * s + b * c;
    }
}
__global__ void attend(const BF *qkv, BF *out, int n) {
    __shared__ float scores[maxrows];
    __shared__ float q[72];
    int head = blockIdx.x % 16, row = blockIdx.x / 16, t = threadIdx.x;
    qkv += head * 72;
    if (t < 72)
        q[t] = float(qkv[row * dim * 3 + t]);
    __syncthreads();
    float high = -INFINITY;
    for (int j = t; j < n; j += 256) {
        float dot = 0;
        for (int d = 0; d < 72; d++)
            dot += q[d] * float(qkv[j * dim * 3 + dim + d]);
        scores[j] = dot * rsqrtf(72.f);
        high = fmaxf(high, scores[j]);
    }
    high = reduce(high, true);
    float total = 0;
    for (int j = t; j < n; j += 256)
        total += (scores[j] = expf(scores[j] - high));
    total = reduce(total);
    if (t < 72) {
        float v = 0;
        for (int j = 0; j < n; j++)
            v += scores[j] * float(qkv[j * dim * 3 + 2 * dim + t]);
        out[row * dim + head * 72 + t] = v / total;
    }
}
struct Encoder final : Vision {
    explicit Encoder(int device) : device(device) {}
    const int device;
    std::mutex mutex;
    cudaStream_t stream{};
    cublasHandle_t handle{};
    std::map<std::string, BF *> weights;
    BF *arena = nullptr, *x, *tmp, *wide;
    float *acc;
    uint8_t *rgb;
    void load(const Catalog &catalog) {
        check(cudaSetDevice(device));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cublasCreate(&handle));
        check(cublasSetStream(handle, stream));
        check(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        size_t count = 0;
        std::vector<std::pair<std::string, const Tensor *>> plan;
        auto tensor = [&](std::string key, Shape shape) {
            auto &t = catalog.get("model.visual." + key, "BF16", shape);
            count += t.bytes / 2;
            plan.emplace_back(key, &t);
        };
        auto param = [&](std::string k, Shape shape) {
            tensor(k + ".weight", shape);
            tensor(k + ".bias", {shape[0]});
        };
        param("patch_embed.proj", {dim, 3, 2, 16, 16});
        tensor("pos_embed.weight", {2304, dim});
        for (int i = 0; i < 27; i++) {
            auto p = "blocks." + std::to_string(i) + ".";
            param(p + "norm1", {dim});
            param(p + "norm2", {dim});
            param(p + "attn.qkv", {dim * 3, dim});
            param(p + "attn.proj", {dim, dim});
            param(p + "mlp.linear_fc1", {ff, dim});
            param(p + "mlp.linear_fc2", {dim, ff});
        }
        param("merger.norm", {dim});
        param("merger.linear_fc1", {merged, merged});
        param("merger.linear_fc2", {2048, merged});
        check(cudaMalloc(&arena, 2 * (count + maxrows * (2 * dim + merged * 3 + 384))));
        BF *cursor = arena;
        for (auto &[k, t] : plan) {
            std::vector<BF> host(t->bytes / 2);
            t->file->read(t->offset, host.data(), t->bytes);
            check(cudaMemcpy(cursor, host.data(), t->bytes, cudaMemcpyHostToDevice));
            weights[k] = cursor;
            cursor += host.size();
        }
        x = cursor;
        tmp = x + dim * maxrows;
        wide = tmp + dim * maxrows;
        acc = reinterpret_cast<float *>(wide + merged * maxrows);
        rgb = reinterpret_cast<uint8_t *>(acc + merged * maxrows);
    }
    ~Encoder() {
        cudaSetDevice(device);
        if (handle)
            cublasDestroy(handle);
        if (stream)
            cudaStreamDestroy(stream);
        if (arena)
            cudaFree(arena);
    }
    Image encode(const std::string &bytes) override {
        std::lock_guard lock(mutex);
        check(cudaSetDevice(device));
        auto pixels = decode_image(bytes);
        int h = pixels.h / 16, w = pixels.w / 16, n = h * w;
        require(n <= maxrows && n > 0 && !(h % 2 || w % 2), "Invalid grid");
        check(cudaMemcpyAsync(rgb, pixels.data.data(), n * 768, cudaMemcpyHostToDevice, stream));
        auto linear = [&](std::string key, BF *in, BF *out, int k, int d, int act = 0,
                          bool add = false) {
            float alpha = 1, beta = 0;
            check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, d, n, k, &alpha,
                               weights.at(key + ".weight"), CUDA_R_16BF, k, in, CUDA_R_16BF, k, &beta,
                               acc, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            activate<<<n, 256, 0, stream>>>(acc, out, weights.at(key + ".bias"), d, act, add);
        };
        auto layernorm = [&](std::string key) {
            norm<<<n, 256, 0, stream>>>(x, tmp, weights.at(key + ".weight"), weights.at(key + ".bias"));
        };
        patches<<<n, 256, 0, stream>>>(rgb, wide, w);
        linear("patch_embed.proj", wide, x, patch, dim);
        position<<<n, 256, 0, stream>>>(x, weights.at("pos_embed.weight"), h, w);
        for (int i = 0; i < 27; i++) {
            auto p = "blocks." + std::to_string(i) + ".";
            layernorm(p + "norm1");
            linear(p + "attn.qkv", tmp, wide, dim, dim * 3);
            rotary<<<n, 256, 0, stream>>>(wide, w);
            attend<<<n * 16, 256, 0, stream>>>(wide, tmp, n);
            linear(p + "attn.proj", tmp, x, dim, dim, 0, true);
            layernorm(p + "norm2");
            linear(p + "mlp.linear_fc1", tmp, wide, dim, ff, 1);
            linear(p + "mlp.linear_fc2", wide, x, ff, dim, 0, true);
        }
        layernorm("merger.norm");
        n /= 4;
        linear("merger.linear_fc1", tmp, wide, merged, merged, 2);
        linear("merger.linear_fc2", wide, x, merged, 2048);
        check(cudaGetLastError());
        void *out = nullptr;
        check(cudaHostAlloc(&out, n * 4096, cudaHostAllocPortable | cudaHostAllocMapped));
        Image result{h / 2, w / 2, std::shared_ptr<void>(out, [](void *p) { cudaFreeHost(p); })};
        check(cudaMemcpyAsync(out, x, n * 4096, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return result;
    }
};
} // namespace
std::unique_ptr<Vision> make_vision(const Catalog &catalog, int device) {
    auto encoder = std::make_unique<Encoder>(device);
    encoder->load(catalog);
    return encoder;
}
} // namespace cordite
