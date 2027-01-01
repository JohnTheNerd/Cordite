#ifdef CORDITE_PACK_TEST
#include "engram_pack.hpp"
#endif
#include "kernels.cuh"
#include "placement.hpp"
#include "prefix.hpp"
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nvml.h>
#ifdef CORDITE_STATIC
#include <dlfcn.h>
#endif
#include <cublas_v2.h>
#include <optional>
#include <random>
#include <thread>

namespace cordite {
#include "select.cuh"
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
static void check(cudaError_t err, const char *op) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(err));
}
#define CUDA(call) check((call), #call)

#ifdef CORDITE_LAYER_TEST
// Single offline scheduler, one fixture at a time. Only the final row
// survives. No device-side arithmetic is changed for the comparison.
static LayerSample *layer_samples = nullptr;
const LayerSample *prepare_layer_samples() {
    CUDA(cudaHostAlloc(&layer_samples, 40 * sizeof(LayerSample), cudaHostAllocPortable));
    return layer_samples;
}
void release_layer_samples() {
    CUDA(cudaFreeHost(layer_samples));
    layer_samples = nullptr;
}
template <typename R> void capture_layer(R &rank, int layer) {
    auto &dest = layer_samples[layer];
    auto *row = rank.w + rank.rows - 1;
    CUDA(cudaSetDevice(rank.id));
    CUDA(cudaMemcpyAsync(dest.hidden, row->residual, sizeof(dest.hidden), cudaMemcpyDeviceToHost,
                         rank.stream));
    CUDA(cudaMemcpyAsync(dest.routes, row->routing.id, sizeof(dest.routes), cudaMemcpyDeviceToHost,
                         rank.stream));
}
#endif

static bool topology(bool report, bool *nvlink = nullptr, bool *display = nullptr,
                     std::array<int, 2> *free_mib = nullptr) {
    int n = 0;
    CUDA(cudaGetDeviceCount(&n));
    require(n >= 2, "Two CUDA devices required");
    bool peer = true;
    char bus[2][32]{};
    for (int d = 0; d < 2; d++) {
        cudaDeviceProp p{};
        CUDA(cudaGetDeviceProperties(&p, d));
        require(p.major == 8 && p.minor == 6, "Expected SM86");
        CUDA(cudaDeviceGetPCIBusId(bus[d], 32, d));
        int access = 0;
        CUDA(cudaDeviceCanAccessPeer(&access, d, 1 - d));
        peer &= access != 0;
        if (report) {
            std::string pci = bus[d];
            std::transform(pci.begin(), pci.end(), pci.begin(), [](char c) { return std::tolower(c); });
            int node = -1;
            std::ifstream("/sys/bus/pci/devices/" + pci + "/numa_node") >> node;
            std::cout << "gpu=" << d << " name=" << p.name << " sm=86 vram=" << p.totalGlobalMem
                      << " numa=" << node << " peer=" << access << "\n";
        }
    }
    bool link = false;
    // NVML belongs to the host driver. A missing library uses the conservative topology.
#ifdef CORDITE_STATIC
    static void *library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
#define LOAD_NVML(name) auto name = reinterpret_cast<decltype(&::name)>(library ? dlsym(library, #name) : nullptr)
    LOAD_NVML(nvmlInit_v2);
    LOAD_NVML(nvmlDeviceGetHandleByPciBusId_v2);
    LOAD_NVML(nvmlDeviceGetP2PStatus);
    LOAD_NVML(nvmlDeviceGetMemoryInfo);
    LOAD_NVML(nvmlDeviceGetDisplayActive);
    LOAD_NVML(nvmlShutdown);
#undef LOAD_NVML
    bool available = nvmlInit_v2 && nvmlDeviceGetHandleByPciBusId_v2 && nvmlDeviceGetP2PStatus &&
                     nvmlDeviceGetMemoryInfo && nvmlDeviceGetDisplayActive && nvmlShutdown;
#else
    constexpr bool available = true;
#endif
    if (available && nvmlInit_v2() == NVML_SUCCESS) {
        nvmlDevice_t a, b;
        nvmlGpuP2PStatus_t status;
        if (nvmlDeviceGetHandleByPciBusId_v2(bus[0], &a) == NVML_SUCCESS &&
            nvmlDeviceGetHandleByPciBusId_v2(bus[1], &b) == NVML_SUCCESS &&
            nvmlDeviceGetP2PStatus(a, b, NVML_P2P_CAPS_INDEX_NVLINK, &status) == NVML_SUCCESS)
            link = status == NVML_P2P_STATUS_OK;
        if (display)
            for (int i = 0; i < 2; ++i) {
                nvmlDevice_t gpu;
                nvmlEnableState_t state;
                if (nvmlDeviceGetHandleByPciBusId_v2(bus[i], &gpu) != NVML_SUCCESS)
                    continue;
                nvmlMemory_t info{};
                if (free_mib && nvmlDeviceGetMemoryInfo(gpu, &info) == NVML_SUCCESS)
                    (*free_mib)[i] = info.free >> 20;
                display[i] = nvmlDeviceGetDisplayActive(gpu, &state) != NVML_SUCCESS ||
                             state != NVML_FEATURE_DISABLED;
            }
        nvmlShutdown();
    }
    if (nvlink)
        *nvlink = peer && link;
    std::cerr << "transport=" << (peer ? (link ? "nvlink-peer" : "cuda-peer") : "pinned-host") << "\n";
    return peer;
}
void hardware() {
    topology(true);
}

// The inactive suffix of the long KV pool holds two immutable windows per live slot.
__global__ void load_window(Workspace *w, const uint4 *windows) {
    int row = blockIdx.x;
    int base = w->step.prepared * chunk_rows + row;
    reinterpret_cast<uint4 *>(w[row].ple)[threadIdx.x] = windows[base * 256 + threadIdx.x];
}
#include "tensor/decode.cuh"
#include "tensor/grouped.cuh"
#ifdef CORDITE_PACK_TEST
#include "pack_gpu.cuh"
#endif
struct Rank {
    bool expert_parallel = false;
    ExecutionOptions options{};
    TokenTable tokens{}, projected{};
    size_t state_bytes = 0;
    int state_stride = max_verify;
    uint4 *windows = nullptr;
#ifdef CORDITE_PACK_TEST
    Lookup pack{};
#endif
    DeviceRows *device_rows = nullptr;
    Workspace *peer_work = nullptr;
    bool shard_windows = false;
    size_t pool_allocated = 0;
    int id;
    int rows = 1;
    dim3 grid(int x, int y = 1) const { return dim3(x, y, rows); }
    bool independent = false;
    bool compact = false, verify = false, mtp = false;
    cudaStream_t stream{};
    char *arena = nullptr;
    Workspace *w = nullptr;
    State *st = nullptr;
    State *snapshots = nullptr;
    B *pool = nullptr;
    B *draft_middle = nullptr;
    static constexpr size_t middle_bytes = size_t(draft_extra) * 1025 * sizeof(unsigned);
    B *peer_y = nullptr;
    float *peer_partial = nullptr;
    B *peer_block = nullptr;
    size_t capacity = 0;
    // Each layer keeps an independent BF16 compressed index for QSA.
    // The shared position budget selects one storage type for the entire run.
    size_t layer_bytes() const {
        return capacity * (512 * (capacity > limit ? sizeof(E5) : sizeof(B)) + 32 * sizeof(B));
    }
    size_t pool_bytes() const { return (mtp ? 11 : 10) * layer_bytes(); }
    template <class KV> KV *layer_keys(int layer) const {
        return reinterpret_cast<KV *>(pool + layer * (layer_bytes() / sizeof(B)));
    }
    float *staging = nullptr;
    std::map<std::string, void *> weights;
    explicit Rank(int r) : id(r) {}
    Rank(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(id);
        if (stream)
            cudaStreamSynchronize(stream);
        if (staging)
            cudaFreeHost(staging);
        if (draft_middle)
            cudaFree(draft_middle);
        if (arena)
            cudaFree(arena);
        if (w)
            cudaFree(w);
        if (pool)
            cudaFree(pool);
        if (st)
            cudaFree(st);
        if (snapshots && !expert_parallel)
            cudaFree(snapshots);
        if (stream)
            cudaStreamDestroy(stream);
    }

    void checkpoint(int slot, bool save) {
        CUDA(cudaSetDevice(id));
        if (slot < 0)
            CUDA(cudaMemsetAsync(st, 0, sizeof(State), stream));
        else {
            auto stored = snapshots + slot;
            CUDA(cudaMemcpyAsync(save ? stored : st, save ? st : stored, sizeof(State),
                                 cudaMemcpyDeviceToDevice, stream));
        }
        CUDA(cudaStreamSynchronize(stream));
    }
    void allocate(const Model &model, bool peer, size_t length, bool cache, int lanes = 1,
                  size_t long_scratch = 0) {

        mtp = model.mtp;
        capacity = (length + 3) / 4 * 4;
        CUDA(cudaSetDevice(id));
        if (peer)
            CUDA(cudaDeviceEnablePeerAccess(1 - id, 0));
        else
            CUDA(cudaHostAlloc(&staging, (2 * partial_n + 1536) * chunk_rows * sizeof(float),
                               cudaHostAllocPortable));
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (cache && !expert_parallel)
            CUDA(cudaMalloc(&snapshots, lanes * PrefixCheckpoints::slots * sizeof(State)));
        state_bytes = lanes * (mtp ? max_verify : 1) * sizeof(State);
        if (expert_parallel) {
            const size_t per_lane = (max_verify + PrefixCheckpoints::slots) * sizeof(State);
            state_bytes =
                std::max(lanes * per_lane, std::min(lanes, long_banks) * per_lane + long_scratch);
        }
        size_t free, total;
        CUDA(cudaMemGetInfo(&free, &total));
        require(free > model.rank_bytes + state_bytes + chunk_rows * sizeof(Workspace) + pool_bytes() +
                           (512ull << 20),
                "Insufficient VRAM");
        CUDA(cudaMalloc(&arena, model.rank_bytes + (expert_parallel ? (8 << 20) : 0)));
        CUDA(cudaMalloc(&w, chunk_rows * sizeof(Workspace)));
        CUDA(cudaMalloc(&st, state_bytes));
        pool_allocated = pool_bytes();
        CUDA(cudaMalloc(&pool, pool_allocated));

        size_t offset = 0;
        if (expert_parallel) {
            auto reserve = [&](std::string key, size_t n) {
                weights[key] = arena + offset;
                offset += n * 4096;
            };
            for (int i = 0; i < 40; i++) {
                auto base = "layers." + std::to_string(i) + ".";
                for (std::string hc : {"mlp_hyper_connection.", "attn_hyper_connection."}) {
                    reserve(base + hc + "input_mix_weight_down.weight", 256 * 4);
                    reserve(base + hc + "block_inject_weight.weight", 4 * 4);
                    CUDA(cudaMemset(arena + offset, 0, 4 * 4 * 4096));
                    offset += 4 * 4 * 4096;
                }
                reserve(base + "mlp.shared_expert.up_proj.weight", 512);
                reserve(base + "mlp.shared_expert.gate_proj.weight", 512);
                reserve(base + "mlp.shared_expert_gate.weight", 1);
                CUDA(cudaMemset(arena + offset, 0, 7 * 4096));
                offset += 7 * 4096;
            }
        }
        for (auto &p : model.weights) {
            if (weights.contains(p.name))
                continue;
            if (!p.device_bytes())
                continue;
            weights[p.name] = arena + offset;
            if (p.name.ends_with("_scale"))
                weights[p.name.substr(0, p.name.size() - 6) + "_zero_point"] =
                    arena + offset + p.rank_bytes();
            offset += p.device_bytes();
        }
    }
    void prepare(const Model &model) {
        // During upload state is uninitialized. Reuse that storage for
        // a single projection, then clear it before capturing graphs.
        auto meta = reinterpret_cast<unsigned *>(st);
        for (auto &param : model.weights)
            if (param.name.ends_with("_scale")) {
                auto base = param.name.substr(0, param.name.size() - 6);
                auto zero = static_cast<unsigned *>(weights.at(base + "_zero_point"));
                auto scale = weight(param.name);
                bool down = base.ends_with("down_proj");
                int n = down ? 2048 : 512;
                int groups = param.tensor.shape[2] / (down ? 2 : 1);
                int count = param.rank_bytes() / 2;
                int layer = std::stoi(base.substr(7));
                require(param.device_bytes() <= sizeof(State), "Metadata exceeds scratch space");
                if (model.formats[layer].bits == 4)
                    pack_params<4><<<count / 256, 256>>>(meta, zero, scale, groups, n);
                else
                    pack_params<5><<<count / 256, 256>>>(meta, zero, scale, groups, n);
                CUDA(cudaGetLastError());
                CUDA(cudaMemcpy(scale, meta, param.device_bytes(), cudaMemcpyDeviceToDevice));
            }
        CUDA(cudaMemset(st, 0, (mtp ? max_verify : 1) * sizeof(State)));
    }
    B *weight(const std::string &name) { return static_cast<B *>(weights.at(name)); }
    Packed packed(const std::string &name) {
        return {static_cast<unsigned *>(weights.at(name + "_packed")),
                static_cast<unsigned *>(weights.at(name + "_scale"))};
    }
    template <class F> void dispatch(F launch) {
        switch (rows) {
        case 1:
            return launch.template operator()<1>();
        case 2:
            return launch.template operator()<2>();
        case 3:
            return launch.template operator()<3>();
        case 4:
            return launch.template operator()<4>();
        case 5:
            return launch.template operator()<5>();
        case 6:
            return launch.template operator()<6>();
        case 7:
            return launch.template operator()<7>();
        case tail_rows:
            return launch.template operator()<tail_rows>();
        case chunk_rows:
            return launch.template operator()<chunk_rows>();
        default:
            throw std::logic_error("Unsupported graph width");
        }
    }
    template <class Out> void mv(const std::string &name, const B *x, Out *y, int n, int d) {
        auto matrix = weight(name + ".weight");
        if (name == "lm_head" || name == "mtp.layers.0.self_attn.k_proj" ||
            name == "mtp.layers.0.self_attn.v_proj") {
            dispatch([&]<int N>() {
                constexpr int size = N >= 5 ? 128 : 64;
                planes_mv<N><<<n * 32 / size, size, 0, stream>>>(matrix, x, y, n);
            });
            return;
        }
        int blocks = (n + 7) / 8;
        dispatch([&]<int N>() {
            switch (d) {
            case 512:
                dense<512, N><<<blocks, 256, 0, stream>>>(matrix, x, y, n);
                break;
            case 2048:
                dense<2048, N><<<blocks, 256, 0, stream>>>(matrix, x, y, n);
                break;
            case 4096:
                dense<4096, N><<<blocks, 256, 0, stream>>>(matrix, x, y, n, peer_block);
                break;
            default:
                throw std::logic_error("Unsupported projection width");
            }
        });
    }
    Projection proj(const std::string &name, B *output, int n) {
        return {weight(name + ".weight"), output, n};
    }
    void inject_norm(const std::string &p) {
        residual_norm<<<grid(4), 256, 0, stream>>>(w, weight(p + "hc_norm.weight"));
    }
    void read_hc(const std::string &p, bool last = false, bool ready = false) {
        if (!ready)
            norm<true>
                <<<grid(4), 256, 0, stream>>>(w->residual, weight(p + "hc_norm.weight"), w->normalized);
        auto down = weight(p + "input_mix_weight_down.weight");
        auto injection = last ? nullptr : weight(p + "block_inject_weight.weight");
        // Eight warps per block, each reusing a row across four tokens.
        // Only the non-terminal mixer needs the four extra injection rows.
        if (rows == 8)
            hc_down<4><<<dim3(last ? 32 : 33, 1, 2), 256, 0, stream>>>(
                w->normalized, down, injection, w->low, w->gates);
        else if (verify && rows >= 2 && rows <= max_verify && options.stripe_mix)
            hc_down<1, true><<<last ? 256 : 260, rows * 32, 0, stream>>>(
                w->normalized, down, injection, w->low, w->gates);
        else if (verify && rows >= 2 && rows <= max_verify && options.share_mix) {
            // Reuse an 8192-element row across all consecutive verifier
            // positions. Keep the original warp reduction for each output.
            dispatch([&]<int N>() {
                if constexpr (N >= 2 && N <= max_verify)
                    hc_down<N><<<last ? 128 : 130, 64, 0, stream>>>(
                        w->normalized, down, injection, w->low, w->gates);
            });
        } else
            hc_down<<<grid(last ? 128 : 130), 64, 0, stream>>>(
                w->normalized, down, injection, w->low, w->gates);
        dispatch([&]<int N>() {
            hc_up<N><<<512, 128, 0, stream>>>(w->low, weight(p + "input_mix_weight_up.weight"),
                                              w->normalized, w->x);
        });
    }
    void write_hc() { inject<<<grid(32), 256, 0, stream>>>(w->residual, w->block, w->gates); }
    void ple(const std::string &p) {
        transpose_tiles<<<grid(8), 256, 0, stream>>>(w->ple);
        mv(p + "key_proj", w->ple, w->k, 8192, 2048);
        mv(p + "value_proj", w->ple, w->v, 2048, 2048);
        norm<<<grid(4), 256, 0, stream>>>(w->residual, weight(p + "norm_query.weight"), w->q);
        norm<<<grid(4), 256, 0, stream>>>(w->k, weight(p + "norm_key.weight"), w->k);
        ple_gate<<<grid(4), 256, 0, stream>>>(w->q, w->k, w->v, w->gated);
        norm<<<grid(4), 256, 0, stream>>>(w->gated, weight(p + "norm_conv.weight"), w->conv_input);
        conv<3><<<dim3(32, 1, independent ? rows : 1), 256, 0, stream>>>(
            w->conv_input, weight(p + "conv1d.weight"), st->ple, &w->step, w->residual, w->gated,
            independent ? 1 : rows, verify);
    }
    void linear(const std::string &p, int layer) {
        dispatch([&]<int N>() {
            project<N><<<772 * 4, 64, 0, stream>>>(
                w->x, proj(p + "in_proj_qkv", w->q, 4096), proj(p + "in_proj_z", w->z, 2048),
                proj(p + "in_proj_a", w->a, 16), proj(p + "in_proj_b", w->b, 16));
        });
        conv<1><<<dim3(16, 1, independent ? rows : 1), 256, 0, stream>>>(
            w->q, weight(p + "conv1d.weight"), st->conv[layer], &w->step, nullptr, nullptr,
            independent ? 1 : rows, verify);
        delta<16><<<dim3(64, 1, independent ? rows : 1), 256, 0, stream>>>(
            w->q, w->a, w->b, weight(p + "A_log"), weight(p + "dt_bias"), st->delta[layer], w->v,
            independent ? 1 : rows, verify, &w->step);
        gated_norm<<<grid(16), 128, 0, stream>>>(w->v, weight(p + "norm.weight"), w->z,
                                                 w->y + id * 2048, peer_y);
    }
    void index_keys(const std::string &p, int layer, B *compressed) {
        auto prefix = p + "indexer.";
        mv(prefix + "index_qk_proj", w->x, w->sparse.qk, 640, 2048);
        stage_index<<<grid(1), 128, 0, stream>>>(w->sparse.qk, &st->index[layer], &w->step);
        index_project<<<grid(5), 128, 0, stream>>>(w->sparse.qk, &st->index[layer], compressed,
                                                   weight(prefix + "q_layernorm.weight"),
                                                   weight(prefix + "k_layernorm.weight"), &w->step);
    }
    void full(const std::string &p, int layer) {
        if (capacity > limit)
            full_typed<E5>(p, layer);
        else
            full_typed<B>(p, layer);
    }
    template <class KV> void full_typed(const std::string &p, int layer) {
        auto keys = layer_keys<KV>(layer);
        auto values = keys + capacity * 256;
        auto compressed = reinterpret_cast<B *>(values + capacity * 256);
        auto s = &w->sparse;
        if (capacity > budget) {
            index_keys(p, layer, compressed);
            if (options.scan_index && (verify || rows == 1))
                scan_keys<<<dim3(rows, 512), 128, 0, stream>>>(w, compressed);
            else if (verify && options.share_index) {
                dispatch([&]<int N>() {
                    if constexpr (N >= 2 && N <= max_verify)
                        score_verify<N><<<1024, 128, 0, stream>>>(w, compressed);
                });
            } else
                score_blocks<<<grid(128), 256, 0, stream>>>(s, compressed, &w->step);
            if (capacity > 20480 && options.batch_select && (verify || rows == 1))
                select_exact<8><<<grid(1), 512, 0, stream>>>(w);
            else if (capacity > 20480)
                select_exact<<<grid(1), 512, 0, stream>>>(w);
            else if (rows <= max_verify && capacity > 4096)
                select_medium<<<grid(1), 256, 0, stream>>>(s, &w->step);
            else
                select_blocks<<<grid(1), 256, 0, stream>>>(s, &w->step);
        }
        dispatch([&]<int N>() {
            project<N><<<576 * 4, 64, 0, stream>>>(w->x, proj(p + "q_proj", w->q, 4096),
                                                   proj(p + "k_proj", w->k, 256),
                                                   proj(p + "v_proj", w->v, 256), Projection{});
        });
        rope_kv<<<grid(9), 256, 0, stream>>>(w, weight(p + "q_norm.weight"),
                                             weight(p + "k_norm.weight"), keys, values);
        if (capacity > budget && rows <= max_verify)
            score_keys<2><<<grid(4, 96), 256, 0, stream>>>(w->q, keys, &w->step, s);
        else
            score_keys<<<grid(8, capacity > 512 ? 96 : 32), 256, 0, stream>>>(w->q, keys, &w->step, s);
        attend<<<grid(8, 2), 128, 0, stream>>>(w->q, values, &w->step, s, w->y + id * 2048, peer_y);
    }
    template <int bits, int group> void routed(const std::string &p, float *result) {
        if (expert_parallel) {
            if ((independent && (rows == 8 || (options.group_decode && rows >= 4))) ||
                (verify && options.group_verify)) {
                collect_decode<<<1, 128, 0, stream>>>(w, id, rows);
                grouped_expert<bits, group, false><<<dim3(128, rows * 8), 128, 0, stream>>>(
                    packed(p + "experts.gate_up_proj"), w, nullptr);
                grouped_expert<bits, group, true><<<dim3(128, rows * 8), 128, 0, stream>>>(
                    packed(p + "experts.down_proj"), w, peer_partial);
                return;
            }
            decode_gate<bits, group>
                <<<grid(256, 8), 64, 0, stream>>>(packed(p + "experts.gate_up_proj"), w, id);
            decode_down<bits, group><<<grid(128, 8), 128, 0, stream>>>(packed(p + "experts.down_proj"),
                                                                       w, peer_partial, id);
            return;
        }
        expert<bits, group, false><<<grid(256, 8), 64, 0, stream>>>(
            packed(p + "experts.gate_up_proj"), w->x, &w->routing, w->pair, nullptr);
        swiglu<<<grid(8), 256, 0, stream>>>(w->pair, w->activated, 256);
        expert<bits, group, true><<<grid(128, 8), 128, 0, stream>>>(
            packed(p + "experts.down_proj"), w->activated, &w->routing, nullptr, result, peer_partial);
    }
    void ffn(const std::string &p, Format fmt, int slot) {
        dispatch([&]<int N>() {
            router_shared<N><<<321, 128, 0, stream>>>(
                w->x, weight(p + "gate.weight"), weight(p + "shared_expert.gate_proj.weight"),
                weight(p + "shared_expert.up_proj.weight"), weight(p + "shared_expert_gate.weight"),
                w->scores, w->shared_act, &w->shared_gate);
            route_shared<N>
                <<<256 + N, 256, 0, stream>>>(w, weight(p + "shared_expert.down_proj.weight"));
        });
        if (fmt.bits == 16) {
            draft_expert<false><<<dim3(64, 8), 256, 0, stream>>>(w, weight(p + "experts.gate_up_proj"));
            swiglu<<<8, 256, 0, stream>>>(w->pair, w->activated, 256);
            draft_expert<true>
                <<<dim3(128, 8), 128, 0, stream>>>(w, weight(p + "experts.down_proj"), peer_partial);
        } else if (fmt.bits == 5)
            routed<5, 128>(p, w->partial[slot]);
        else if (fmt.group == 64)
            routed<4, 64>(p, w->partial[slot]);
        else
            routed<4, 128>(p, w->partial[slot]);
    }
    // Alternate staging slots when peer stores are unavailable.
    void stage(int slot) {
        if (staging)
            CUDA(cudaMemcpy2DAsync(staging + slot * partial_n * chunk_rows, partial_n * sizeof(float),
                                   w->partial[slot], sizeof(Workspace), partial_n * sizeof(float), rows,
                                   cudaMemcpyDeviceToHost, stream));
    }
    void receive(Rank &other, int layer) {
        int slot = layer % 2;
        size_t bytes = partial_n * sizeof(float);
        // Both producers publish to the consumer before the stream waits.
        if (staging) {
            CUDA(cudaMemcpy2DAsync(w->other, sizeof(Workspace),
                                   other.staging + slot * partial_n * chunk_rows, bytes, bytes, rows,
                                   cudaMemcpyHostToDevice, stream));
        }
        if (expert_parallel && layer != 40)
            decode_mix<<<grid(8), 256, 0, stream>>>(w);
        else
            combine<<<grid(8), 256, 0, stream>>>(w->partial[slot], w->other, &w->routing, w->shared,
                                                 &w->shared_gate, w->block);
        if (layer > 0 && layer < 39)
            inject_norm("layers." + std::to_string(layer + 1) + ".attn_hyper_connection.");
        else
            write_hc();
    }
    void attention(int i) {
        auto p = "layers." + std::to_string(i) + ".";
        if (i == 1)
            ple(p + "ple.");
        read_hc(p + "attn_hyper_connection.", false, i > 1);
        if (i % 4 == 3)
            full(p + "self_attn.", i / 4);
        else
            linear(p + "linear_attn.", i - i / 4);
        if (staging)
            CUDA(cudaMemcpy2DAsync(staging + 2 * partial_n * chunk_rows, 4096, w->y + id * 2048,
                                   sizeof(Workspace), 4096, rows, cudaMemcpyDeviceToHost, stream));
    }
    void output_projection(int i, Rank &other) {
        auto p = i == 40 ? std::string("mtp.layers.0.") : "layers." + std::to_string(i) + ".";
        B *dest = w->y + (1 - id) * 2048;
        if (staging)
            CUDA(cudaMemcpy2DAsync(dest, sizeof(Workspace), other.staging + 2 * partial_n * chunk_rows,
                                   4096, 4096, rows, cudaMemcpyHostToDevice, stream));

        mv(p + (i == 40 || i % 4 == 3 ? "self_attn.o_proj" : "linear_attn.out_proj"), w->y,
           w->block + id * 1024, 1024, 4096);
        if (staging)
            CUDA(cudaMemcpy2DAsync(staging + (2 * partial_n + 1024) * chunk_rows, 2048,
                                   w->block + id * 1024, sizeof(Workspace), 2048, rows,
                                   cudaMemcpyDeviceToHost, stream));
    }
    void feedforward(int i, const Model &m, Rank &other) {
        auto p = i == 40 ? std::string("mtp.layers.0.") : "layers." + std::to_string(i) + ".";
        B *dest = w->block + (1 - id) * 1024;
        if (staging)
            CUDA(cudaMemcpy2DAsync(dest, sizeof(Workspace),
                                   other.staging + (2 * partial_n + 1024) * chunk_rows, 2048, 2048,
                                   rows, cudaMemcpyHostToDevice, stream));
        inject_norm(p + "mlp_hyper_connection.");
        read_hc(p + "mlp_hyper_connection.", false, true);
        ffn(p + "mlp.", i == 40 ? Format{16, 0} : m.formats[i], i % 2);
        stage(i % 2);
    }
    void start(const Step *step, const Embedding *embeddings) {
        CUDA(cudaMemcpy2DAsync(&w->step, sizeof(Workspace), step, sizeof(Step), sizeof(Step), rows,
                               cudaMemcpyHostToDevice, stream));
        if (device_rows) {
            embed_cached<<<grid(32), 256, 0, stream>>>(tokens, w,
                                                       peer_work, device_rows);
            return;
        }
        embed<<<grid(32), 256, 0, stream>>>(tokens, w->residual, &w->step);
#ifdef CORDITE_PACK_TEST
        if (pack.source) {
            if (!pack.mapped)
                CUDA(cudaMemcpyAsync(pack.transfer, embeddings, rows * 16 * packed_stride,
                                     cudaMemcpyHostToDevice, stream));
            launch_pack(pack, pack.transfer, w, peer_work, rows, stream);
            return;
        }
#endif
        if (windows && (rows == chunk_rows || shard_windows)) {
            load_window<<<rows, 256, 0, stream>>>(w, windows);
            return;
        }
        CUDA(cudaMemcpy2DAsync(w->ple, sizeof(Workspace), embeddings, sizeof(Embedding),
                               sizeof(Embedding), this->rows, cudaMemcpyHostToDevice, stream));
    }
    void draft_prepare(bool propose) {
        const bool cached = projected.low != nullptr;
        draft_norm<<<grid(2), 256, 0, stream>>>(
            w, cached ? projected : tokens,
            cached ? nullptr : weight("mtp.pre_fc_norm_embedding.weight"),
            weight("mtp.pre_fc_norm_hidden.weight"), propose);
        dispatch([&]<int N>() {
            draft_input<N><<<512, 128, 0, stream>>>(
                w, cached ? nullptr : weight("mtp.fc_embedding.weight"), weight("mtp.fc_hidden.weight"));
        });
        read_hc("mtp.layers.0.attn_hyper_connection.");
        const std::string p = "mtp.layers.0.self_attn.";
        if (propose) {
            full(p, 10);
        } else {
            // Rebuild committed draft KV with the target's actual hidden states.
            // Later proposals overwrite any uncommitted suffix.
            if (capacity > limit)
                draft_kv<E5>(p);
            else
                draft_kv<B>(p);
        }
    }
    template <class KV> void draft_kv(const std::string &p) {
        auto keys = layer_keys<KV>(10);
        if (capacity > budget)
            index_keys(p, 10, reinterpret_cast<B *>(keys + capacity * 512));
        mv(p + "k_proj", w->x, w->k, 256, 2048);
        mv(p + "v_proj", w->x, w->v, 256, 2048);
        rope_kv<<<grid(1), 256, 0, stream>>>(w, nullptr, weight(p + "k_norm.weight"), keys,
                                             keys + capacity * 256);
    }
    // External event nodes are legal only during capture. Terminal
    // prefill also calls finish directly, outside the replay graph.
    void finish(float *logits, bool draft = false, cudaEvent_t head_start = nullptr,
                cudaEvent_t head_end = nullptr, int width = vocab / 2) {
        read_hc(draft ? "mtp.hyper_connection_mixer." : "hyper_connection_mixer.", true);
        if (head_start)
            CUDA(cudaEventRecordWithFlags(head_start, stream, cudaEventRecordExternal));
        if (width < vocab / 2) {
            require(draft && compact && rows == 1 && (!id || !width || draft_middle),
                    "Invalid draft head");
            draft_projection<<<(width + draft_tail) / 2, 64, 0, stream>>>(
                weight("lm_head.weight"), draft_middle, w->x, w->logits, width);
        } else
            mv("lm_head", w->x, w->logits, vocab / 2, 2048);
        if (head_end)
            CUDA(cudaEventRecordWithFlags(head_end, stream, cudaEventRecordExternal));
        if (compact && options.direct_top) {
            // Replay owns mapped pinned memory. The graph join and host
            // wait still precede sampling, even for a one-row proposal.
            auto out = reinterpret_cast<Candidate *>(logits) + id * shortlist;
            local_top<<<grid(tiles), 256, 0, stream>>>(w->logits, out, id * vocab / 2, true,
                                                       &w->step, width);
        } else if (compact) {
            local_top<<<grid(tiles), 256, 0, stream>>>(w->logits, w->candidates, id * vocab / 2,
                                                       false, &w->step, width);
            CUDA(cudaMemcpy2DAsync(reinterpret_cast<char *>(logits) + id * sizeof(w->candidates),
                                   vocab * sizeof(float), w->candidates, sizeof(Workspace),
                                   sizeof(w->candidates), rows, cudaMemcpyDeviceToHost, stream));
        } else {
            CUDA(cudaMemcpy2DAsync(logits + id * vocab / 2, vocab * sizeof(float), w->logits,
                                   sizeof(Workspace), sizeof(w->logits), rows, cudaMemcpyDeviceToHost,
                                   stream));
        }
    }
    void forward(int token, int pos, const Model &m, Rank &other, std::barrier<> &sync,
                 const Embedding &rows, float *logits, Probe *probe) {
        Step step{token, pos};
        start(&step, &rows);
        for (int i = 0; i < 40; i++) {
            attention(i);
            CUDA(cudaStreamSynchronize(stream));
            sync.arrive_and_wait();
            output_projection(i, other);
            CUDA(cudaStreamSynchronize(stream));
            sync.arrive_and_wait();
            feedforward(i, m, other);
            CUDA(cudaStreamSynchronize(stream));
            sync.arrive_and_wait();
            receive(other, i);
            if (probe && !id) {
                B residual[8192];
                CUDA(cudaMemcpyAsync(residual, w->residual, sizeof(residual), cudaMemcpyDeviceToHost,
                                     stream));
                CUDA(cudaMemcpyAsync(probe->routes.data() + 8 * i, w->routing.id, 8 * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream));
                CUDA(cudaStreamSynchronize(stream));
                double sq = 0;
                for (auto x : residual)
                    sq += float(x) * float(x);
                probe->rms[i] = std::sqrt(sq / 8192.);
            }
        }
        if (logits)
            finish(logits);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(stream));
    }
};

#include "graph.cuh"

static void upload(const Model &model, Rank *ranks) {
    constexpr size_t chunk = 16 << 20;
    std::vector<char> buffer(chunk), slice(chunk / 2);
    for (auto &p : model.weights) {
        auto &t = p.tensor;
        auto repack = [&](int id) {
            bool matrix = t.shape.size() == 2 && t.shape[1] >= 256 && p.name != "embed_tokens.weight";
            bool draft = p.name.starts_with("mtp.layers.") && p.name.ends_with("_proj");
            if (matrix || draft) {
                require(t.dtype == "BF16" && p.rank_bytes() % 512 == 0, "Invalid vector matrix");
                transpose_tiles<<<p.rank_bytes() / 512, 256>>>(ranks[id].weight(p.name));
                if (p.planes()) {
                    require(t.shape[1] == 2048 && p.rank_bytes() % 4096 == 0, "Bad plane dimensions");
                    auto src = ranks[id].weight(p.name);
                    auto masks = reinterpret_cast<unsigned *>(src + p.rank_bytes() / 2);
                    int rows = p.rank_bytes() / 4096;
                    constexpr int batch = 2048;
                    static_assert(batch * 4096 < sizeof(State));
                    auto tmp = reinterpret_cast<unsigned *>(ranks[id].st);
                    for (int j = 0; j < rows; j += batch) {
                        int n = std::min(rows - j, batch);
                        split_planes<<<n, 256>>>(src + j * 2048, tmp, masks + j);
                        CUDA(cudaGetLastError());
                        CUDA(cudaMemcpy(src + j * 2048, tmp, n * 4096, cudaMemcpyDeviceToDevice));
                    }
                }
                CUDA(cudaGetLastError());
            }
        };
        if (p.stripe == t.bytes) {
            for (int id = 0; id < 2; id++) {
                CUDA(cudaSetDevice(id));
                auto dest = static_cast<char *>(ranks[id].weights.at(p.name));
                for (size_t start = 0; start < t.bytes / 2; start += chunk) {
                    size_t n = std::min(chunk, t.bytes / 2 - start);
                    t.file->read(t.offset + id * t.bytes / 2 + start, buffer.data(), n);
                    CUDA(cudaMemcpy(dest + start, buffer.data(), n, cudaMemcpyHostToDevice));
                }
                repack(id);
            }
            continue;
        }
        // Q and K each span a quarter of a GDN projection, V the remaining half.
        // Process Q+K in one chunk and V in the next, splitting each by head.
        bool qkv = p.name.ends_with("linear_attn.in_proj_qkv.weight") ||
                   p.name.ends_with("linear_attn.conv1d.weight");
        size_t step = qkv ? t.bytes / 2 : p.stripe ? chunk / p.stripe * p.stripe : chunk;
        require(step > 0, "Stripe exceeds loader buffer");
        for (size_t start = 0; start < t.bytes; start += step) {
            size_t n = std::min(step, t.bytes - start);
            t.file->read(t.offset + start, buffer.data(), n);
            for (int id = 0; id < 2; id++) {
                CUDA(cudaSetDevice(id));
                char *dest = static_cast<char *>(ranks[id].weights.at(p.name));
                auto stride = qkv && !start ? p.stripe / 2 : p.stripe;
                if (!stride) {
                    CUDA(cudaMemcpy(dest + start, buffer.data(), n, cudaMemcpyHostToDevice));
                } else {
                    for (size_t off = 0; off < n; off += stride)
                        std::memcpy(slice.data() + off / 2, buffer.data() + off + id * stride / 2,
                                    stride / 2);
                    CUDA(cudaMemcpy(dest + start / 2, slice.data(), n / 2, cudaMemcpyHostToDevice));
                }
            }
        }
        for (int id = 0; id < 2; id++) {
            CUDA(cudaSetDevice(id));
            repack(id);
        }
        if (p.name.ends_with("_packed")) {
            int bits = t.shape[2] * 32 / (p.name.ends_with("down_proj_packed") ? 512 : 2048);
            int count = p.rank_bytes() / (32 * bits);
            for (int id = 0; id < 2; id++) {
                CUDA(cudaSetDevice(id));
                auto ptr = static_cast<unsigned *>(ranks[id].weights.at(p.name));
                if (bits == 4)
                    pack_tiles<4><<<(count + 7) / 8, 256>>>(ptr, count);
                else
                    pack_tiles<5><<<(count + 7) / 8, 256>>>(ptr, count);
                CUDA(cudaGetLastError());
            }
        }
    }
    for (int id = 0; id < 2; id++) {
        CUDA(cudaSetDevice(id));
        ranks[id].prepare(model);
        B *tokens = ranks[id].weight("embed_tokens.weight");
        ranks[id].tokens = {tokens, tokens + vocab / 2 * 2048};
        CUDA(cudaDeviceSynchronize());
    }

    if (ranks[0].expert_parallel) {
        CUDA(cudaSetDevice(0));
        for (auto &p : model.weights) {
            if (p.name.starts_with("mtp.") || p.name.find(".experts.") == std::string::npos ||
                !p.device_bytes())
                continue;
            require(p.device_bytes() % (256 * 16) == 0, "Invalid expert split");
            int stride = p.device_bytes() / (256 * 16);
            rearrange<<<(stride * 128 + 255) / 256, 256>>>(
                static_cast<uint4 *>(ranks[0].weights.at(p.name)),
                static_cast<uint4 *>(ranks[1].weights.at(p.name)), stride);
        }
        CUDA(cudaDeviceSynchronize());
    }
}
// Keep adaptive proposals available on host transport and tight layouts.
// Balancing is optional. Never take space reserved for vision or base graphs.
static void prepare_draft(Rank *ranks, bool nvlink, bool vision_on_second) {
    if (nvlink) {
        CUDA(cudaSetDevice(1));
        size_t free, total;
        CUDA(cudaMemGetInfo(&free, &total));
        const size_t reserve = (512ull + (vision_on_second ? 896 : 0)) << 20;
        if (free > Rank::middle_bytes + reserve) {
            auto status = cudaMalloc(&ranks[1].draft_middle, Rank::middle_bytes);
            if (status == cudaErrorMemoryAllocation)
                cudaGetLastError(); // Optional copy lost a race with another allocation.
            else
                CUDA(status);
        }
        if (ranks[1].draft_middle) {
            auto src = reinterpret_cast<const unsigned *>(ranks[0].weight("lm_head.weight"));
            auto dst = reinterpret_cast<unsigned *>(ranks[1].draft_middle);
            CUDA(cudaMemcpyPeer(dst, 1, src + draft_small * 1024, 0, size_t(draft_extra) * 4096));
            CUDA(cudaMemcpyPeer(dst + draft_extra * 1024, 1, src + (vocab / 2) * 1024 + draft_small,
                                0, draft_extra * sizeof(unsigned)));
        }
        CUDA(cudaSetDevice(0));
    }
    std::cerr << "draft_projection=" << (ranks[1].draft_middle ? "balanced" : "local") << "\n";
}
#include "resident.cuh"
Placement placement(bool use_tensor) {
    Placement p;
    p.peer = topology(false, &p.nvlink, p.display, &p.free_mib);
    // Match Rank::allocate. Budget the larger, staged long workspace even
    // when staging is disabled. Prepared matrices live inside the KV pool.
    constexpr size_t lane = (max_verify + PrefixCheckpoints::slots) * sizeof(State);
    constexpr size_t scratch = tensor::long_storage + tensor::long_rows * sizeof(Embedding);
    for (int i = 1; i <= 8; ++i) {
        size_t bytes = i * lane;
        if (p.peer && use_tensor)
            bytes = std::max(bytes, std::min(i, long_banks) * lane + scratch);
        p.savings[i - 1] = int((int64_t(8 * lane) - int64_t(bytes)) / (1 << 20));
    }
    return p;
}
#ifdef CORDITE_PACK_TEST
void select_pack(Resident &gpu, int mode) { static_cast<GraphRuntime &>(gpu).select_pack(mode); }
void check_pack(Resident &gpu) { static_cast<GraphRuntime &>(gpu).check_pack(); }
void report_pack(Resident &gpu) { static_cast<GraphRuntime &>(gpu).report_pack(); }
#endif
void generate(const Model &model, Engrams &table, const std::vector<int> &prompt, int count,
              const Sampling &sampling, bool host, const std::function<void(int)> &output, Probe *probe,
              bool graphs, int repeat) {
    require(count > 0 && !prompt.empty(), "Unsupported length");
    const bool long_kv = use_long_kv(prompt.size() + count, sampling.long_kv);
    if (const auto *score = sampling.score)
        require(graphs && !probe && !model.mtp && repeat == 1 && !sampling.benchmark &&
                    score->observed == 0 && score->expected.size() == size_t(count),
                "Scoring requires a single target graph pass");
    auto *batch = sampling.batch;
    size_t longest = prompt.size();
    bool cache = false;
    if (batch) {
        require(!batch->empty() && batch->size() <= 64 && graphs && !probe && !sampling.score &&
                    !sampling.benchmark && repeat == 1,
                "Invalid sequential batch");
        for (auto &item : *batch) {
            require(!item.prompt.empty() &&
                        use_long_kv(item.prompt.size() + count, sampling.long_kv) == long_kv,
                    "Separate BF16 and long-context requests into different batches");
            longest = std::max(longest, item.prompt.size());
            cache |= !item.salt.empty() && item.prompt.size() > chunk_rows;
            item.output.clear();
            item.cached = 0;
        }
        repeat = int(batch->size());
    }
    std::cerr << "kv_storage=" << (long_kv ? "fp8_e5m2" : "bf16") << " index=bf16" << "\n";
    auto start = Clock::now();
    bool link = false;
    bool peer = topology(false, &link) && !host;
    if (host)
        std::cerr << "override=pinned-host\n";
    Rank ranks[2] = {Rank(0), Rank(1)};
    bool tensor_enabled =
        peer && sampling.tensor_core && graphs && !probe && longest >= first_tensor_rows;
    for (auto &rank : ranks) {
        rank.expert_parallel = tensor_enabled;
        rank.allocate(model, peer, tensor_enabled ? long_limit : longest + count, cache, 1,
                      tensor_enabled && long_kv ? tensor::long_storage : 0);
        if (tensor_enabled) {
            rank.capacity = long_kv ? long_limit : limit;
            rank.snapshots = rank.st + max_verify;
        }
    }
    bool compact = !sampling.score && !probe && !sampling.frequency && sampling.repetition == 1 &&
                   (sampling.temperature == 0 || sampling.top_k <= keep);
    bool reduced = model.mtp && compact && sampling.draft_vocab != DraftVocab::full;
    for (auto &rank : ranks)
        rank.compact = compact;
    if (peer)
        for (int r = 0; r < 2; r++) {
            ranks[r].peer_y = ranks[1 - r].w->y + r * 2048;
            ranks[r].peer_partial = ranks[1 - r].w->other;
            ranks[r].peer_block = ranks[1 - r].w->block + r * 1024;
        }
    upload(model, ranks);
    if (reduced)
        prepare_draft(ranks, peer && link, false);
    std::unique_ptr<tensor::Plan> plan;
    HotStats hot;
    Prefetch prefetch(ranks, hot);
    if (tensor_enabled) {
        plan = std::make_unique<tensor::Plan>(ranks);
        plan->init();
        std::cerr << "tensor_prefill_rows=" << plan->width << "\n";
    }
    std::cerr << "upload_s=" << elapsed(start) << " rank_device_bytes="
              << model.rank_bytes + chunk_rows * sizeof(Workspace) + ranks[0].state_bytes +
                     (tensor_enabled ? 8ull << 20
                      : cache        ? PrefixCheckpoints::slots * sizeof(State)
                                     : 0) +
                     ranks[0].pool_allocated
              << "\n";
    std::vector<float> logits(vocab);
    std::vector<int> ids = prompt;
    std::optional<PromptLookup> lookup;
    if (sampling.lookup && !batch)
        lookup.emplace(prompt);
    Embedding embedding;
    std::mt19937_64 rng(sampling.seed);
    auto uniform = [&] { return std::generate_canonical<double, 53>(rng); };
    std::map<int, int> seen;
    auto probabilities = [&](const float *values, int extra = 0) {
        if (!compact) {
            if (values != logits.data())
                std::copy_n(values, vocab, logits.begin());
            sampling.penalize(logits, seen, extra ? ids.data() + ids.size() - extra : nullptr, extra);
            return distribution(logits, sampling);
        }
        return merge_tiles(values, sampling);
    };
    auto draw = [&](const float *values) { return probabilities(values).draw(uniform()); };
    if (graphs) {
        require(!probe, "Layer probes require eager execution");
        Replay replay(ranks);
        auto capture = Clock::now();
        replay.capture(model, true);
        if (longest > 1)
            replay.capture(model, 0);
        size_t prefill = longest - 1;
        if (prefill >= chunk_rows)
            replay.capture(model, Replay::chunk_graph);
        if ((batch && prefill >= tail_rows) || prefill % chunk_rows >= tail_rows)
            replay.capture(model, Replay::tail_graph);
        if (model.mtp) {
            replay.capture(model, Replay::draft_graph);
            if (reduced) {
                replay.capture(model, Replay::small_draft);
                replay.capture(model, Replay::wide_draft);
            }
            for (int d = 1; d <= 4; d++)
                if (!sampling.depth || sampling.depth == d)
                    replay.capture(model, Replay::verification(d));
        }
        std::cerr << "capture_s=" << elapsed(capture) << "\n";
        PrefixCheckpoints checkpoints;
        const auto &initial = prompt;
        for (int trial = 0; trial < repeat; trial++) {
            BatchItem *request = batch ? &batch->at(trial) : nullptr;
            const auto &prompt = request ? request->prompt : initial;
            if (trial || batch) {
                ids = prompt;
                rng.seed(sampling.seed);
                if (batch && sampling.lookup)
                    lookup.emplace(prompt);
            }
            auto first = Clock::now(), decode = first;
            int start_pos = 0;
            if (trial) {
                int slot =
                    cache ? checkpoints.match(batch->at(trial - 1), *request, plan ? plan->width : 0)
                          : -1;
                start_pos = checkpoints.length(slot);
                if (request)
                    request->cached = start_pos;
                for (auto &rank : ranks)
                    rank.checkpoint(slot, false);
                CUDA(cudaSetDevice(0));
                if (!batch)
                    first = decode = Clock::now();
            }
            seen.clear();
            DraftPolicy draft;
            draft.start(prompt, reduced ? sampling.draft_vocab : DraftVocab::full);
            PresenceMask presence{};
            presence.amount = compact ? sampling.presence : 0.f;
            auto emit = [&](int token) {
                if (presence.amount)
                    presence.add(token);
                else if (sampling.penalized())
                    seen[token]++;
                if (request)
                    request->output.push_back(token);
                else if (!sampling.score && trial + 1 == repeat)
                    output(token);
            };
            int n = 0, source = 0, rounds = 0, accepted = 0, state_slot = 0;
            DraftWindow window;
            int copied = 0;
            std::array<int, 5> histogram{};
            double read_s = 0, replay_s = 0, sample_s = 0;
            int excluded = 0;
            auto steady = first;
            auto mark = [&] {
                // Exclude the entire verification batch that contains token 128.
                if (sampling.benchmark && !excluded && n >= 128) {
                    excluded = n;
                    steady = Clock::now();
                }
            };
            for (int pos = start_pos; pos < int(prompt.size()) + count - 1; pos++) {
                auto &input = *replay.buffer;
                auto a = Clock::now();
                int depth = sampling.depth ? sampling.depth : window.depth;
                int verify_rows = depth + 1;
                if (model.mtp && n > 0 && n + verify_rows <= count) {
                    // Seeded replay rewinds the proposal draws. Rejection
                    // sampling instead uses fresh acceptance and residual draws.
                    auto saved = rng;
                    std::array<Distribution, max_verify - 1> proposals;
                    for (int j = 0; j < verify_rows - 1; j++) {
                        // Always rebuild the previous token's draft KV with
                        // its actual successor. A prompt match may replace the
                        // remaining proposals with point distributions. The
                        // verifier still commits only a valid target prefix.
                        if (j == 1 && lookup) {
                            int from = lookup->continuation(ids, depth - j);
                            if (from >= 0) {
                                for (int k = j; k < depth; k++) {
                                    int token = prompt[from + k - j];
                                    ids.push_back(token);
                                    proposals[k] = {{token}, {1.0}};
                                    ++copied;
                                }
                                break;
                            }
                        }
                        input.step[0] = {0, pos - 1 + j, ids[pos + j], j ? -1 : source};
                        if (presence.amount)
                            input.penalty(0, presence, ids.data() + pos + 1, j);
                        replay.run(Replay::proposal(draft.head, Replay::draft_graph));
                        proposals[j] = probabilities(input.logits, j);
                        ids.push_back(proposals[j].draw(uniform()));
                        // Commit to verifying this proposal, then decide whether
                        // to pay for another. An early stop never discards a draw.
                        if (sampling.staged && rounds >= 24 &&
                            proposals[j].probability(ids.back()) < 0.8) {
                            depth = j + 1;
                            verify_rows = depth + 1;
                            break;
                        }
                    }
                    if (!sampling.rejection)
                        rng = saved;
                    auto start_read = Clock::now();
                    table.fetch_many(ids.data(), pos, verify_rows, input.embedding);
                    for (int j = 0; j < verify_rows; j++) {
                        int t = pos + j;
                        input.step[j] = {ids[t], t, j + 1 < verify_rows ? ids[t + 1] : 0};
                        if (presence.amount)
                            input.penalty(j, presence, ids.data() + pos + 1, j);
                    }
                    auto ready = Clock::now();
                    input.step[0].state_slot = state_slot;
                    replay.run(Replay::verification(depth));
                    auto draw_begin = Clock::now();
                    int used = 0;
                    bool done = false;
                    for (int j = 0; j < verify_rows; j++) {
                        auto target = probabilities(input.logits + j * vocab);
                        int token;
                        if (sampling.rejection && j + 1 < verify_rows) {
                            double accept = uniform();
                            token = verify_sample(ids[pos + j + 1], proposals[j], target, accept,
                                                  uniform());
                        } else
                            token = target.draw(uniform());
                        if (reduced && sampling.draft_vocab == DraftVocab::adaptive)
                            draft.observe(target);
                        ++used;
                        ++n;
                        emit(token);
                        done = !sampling.benchmark && (token == eos || token == im_end);
                        if (done || j + 1 == verify_rows || token != ids[pos + j + 1]) {
                            ids.resize(pos + used);
                            ids.push_back(token);
                            break;
                        }
                    }
                    mark();
                    source = used - 1;
                    accepted += source;
                    histogram[depth]++;
                    if (!sampling.depth && depth == window.depth)
                        window.observe(source);
                    rounds++;
                    pos += source;
                    double draw_s = elapsed(draw_begin);
                    sample_s += draw_s;
                    // Slot zero holds the final row. Earlier prefixes are
                    // numbered by length. KV and the index ring are addressed
                    // by position and never read beyond the accepted prefix.
                    state_slot = used == verify_rows ? 0 : used;
                    double io = std::chrono::duration<double>(ready - start_read).count();
                    read_s += io;
                    replay_s += elapsed(a) - io - draw_s;
                    if (done)
                        break;
                    continue;
                }
                int left = int(prompt.size()) - 1 - pos;
                int wide = tensor_extent(plan ? plan->width : 0, prompt.size(), pos,
                                         request && !request->salt.empty());
                int rows = left >= chunk_rows ? chunk_rows : left >= tail_rows ? tail_rows : 1;
                auto b = Clock::now();
                if (wide) {
                    rows = wide;
                    std::vector<Input> inputs(rows);
                    for (int r = 0; r < rows; r++)
                        inputs[r] = {0, 0, pos + r, 0, ids.data(), int(prompt.size()), {}, {}};
                    bool last = pos + rows == int(prompt.size());
                    plan->run(model, table, inputs, last, prefetch);
                    if (last)
                        plan->finish(input.logits, compact);
                } else {
                    for (int r = 0; r < rows; r++) {
                        int t = pos + r;
                        input.step[r] = {ids[t], t, t + 1 < int(prompt.size()) ? ids[t + 1] : 0};
                    }
                    table.fetch_many(ids.data(), pos, rows, input.embedding);
                    b = Clock::now();
                    input.step[0].state_slot = state_slot;
                    state_slot = 0;
                    if (n && presence.amount)
                        input.penalty(0, presence, nullptr, 0);
                    replay.run(rows == chunk_rows  ? Replay::chunk_graph
                               : rows == tail_rows ? Replay::tail_graph
                                                   : int(pos + 1 >= int(prompt.size())));
                }
                pos += rows - 1;
                bool next = pos + 1 >= int(prompt.size());
                if (!next) {
                    if (cache && !request->salt.empty() && (wide || rows == chunk_rows)) {
                        int slot = checkpoints.record(pos + 1, prompt.size(), wide);
                        if (slot >= 0) {
                            for (auto &rank : ranks)
                                rank.checkpoint(slot, true);
                            CUDA(cudaSetDevice(0));
                        }
                    }
                    continue;
                }
                auto c = Clock::now();
                int token = sampling.score ? sampling.score->observe(input.logits) : draw(input.logits);
                if (n) {
                    read_s += std::chrono::duration<double>(b - a).count();
                    replay_s += std::chrono::duration<double>(c - b).count();
                    sample_s += elapsed(c);
                }
                if (!n++) {
                    std::cerr << "prompt_tokens=" << prompt.size() << " ttft_s=" << elapsed(first)
                              << "\n";
                    decode = Clock::now();
                }
                ids.push_back(token);
                emit(token);
                mark();
                if (!sampling.score && !sampling.benchmark && (token == eos || token == im_end))
                    break;
            }
            double duration = elapsed(decode);
            if (sampling.benchmark && n > excluded)
                std::cerr << "sustained_tokens=" << n - excluded << " sustained_s=" << elapsed(steady)
                          << "\n";
            if (lookup)
                std::cerr << "lookup_proposals=" << copied << "\n";
            if (rounds)
                std::cerr << "verify_rounds=" << rounds
                          << " mean_accepted_length=" << 1. + double(accepted) / rounds
                          << " depth_rounds=" << histogram[1] << "," << histogram[2] << ","
                          << histogram[3] << "," << histogram[4] << "\n";
            if (!sampling.score && n > 1)
                std::cerr << "generated=" << n << " decode_tps=" << (n - 1) / duration
                          << " fetch_ms=" << 1000 * read_s / (n - 1)
                          << " gpu_wait_ms=" << 1000 * replay_s / (n - 1)
                          << " sampling_ms=" << 1000 * sample_s / (n - 1) << "\n";
        }
        return;
    }
    std::barrier sync(2);
    std::exception_ptr errors[2];
    std::atomic<bool> failed{false};
    bool stop = false;
    auto run = [&](int id) {
        try {
            CUDA(cudaSetDevice(id));
            auto first = Clock::now(), decode = first;
            int generated = 0;
            for (int pos = 0; pos < int(prompt.size()) + count - 1; pos++) {
                if (id == 0)
                    table.fetch(ids[pos], pos ? ids[pos - 1] : eos, pos > 1 ? ids[pos - 2] : eos,
                                embedding);
                sync.arrive_and_wait();
                if (failed)
                    return;
                bool next = pos + 1 >= int(prompt.size());
                ranks[id].forward(ids[pos], pos, model, ranks[1 - id], sync, embedding,
                                  next ? logits.data() : nullptr, probe);
                sync.arrive_and_wait();
                if (failed)
                    return;
                if (id == 0 && next) {
                    if (probe)
                        probe->logits = logits;
                    int token = draw(logits.data());
                    if (sampling.penalized())
                        seen[token]++;
                    if (!generated++) {
                        std::cerr << "prompt_tokens=" << prompt.size() << " ttft_s=" << elapsed(first)
                                  << "\n";
                        decode = Clock::now();
                    }
                    ids.push_back(token);
                    stop = token == eos || token == im_end;
                    output(token);
                }
                sync.arrive_and_wait();
                if (failed || stop)
                    break;
            }
            if (!id && generated > 1)
                std::cerr << "generated=" << generated
                          << " decode_tps=" << (generated - 1) / elapsed(decode) << "\n";
        } catch (...) {
            errors[id] = std::current_exception();
            failed = true;
            sync.arrive_and_drop();
        }
    };
    std::thread worker(run, 1);
    run(0);
    worker.join();
    for (auto &e : errors)
        if (e)
            std::rethrow_exception(e);
}
} // namespace cordite
