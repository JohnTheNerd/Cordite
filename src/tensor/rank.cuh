// Included by gpu.cu after the scalar rank.
namespace tensor {
#include "kernels.cuh"
#include "prefill.cuh"

#include "down32.cuh"
#include "gate32.cuh"
#include "mix.cuh"
#include "score.cuh"
#include "valuevec.cuh"
#include "warp.cuh"
static void blas(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(cublasGetStatusString(rc));
}
enum class Layout { scalar, planes, contiguous };
struct Rank {
    cublasHandle_t handle = nullptr;
    B *scratch = nullptr;

    int id, rows = 0;
    dim3 grid(int x, int y = 1) const { return dim3(x, y, rows); }
    bool single_shared() const { return rows >= 1024 && rows % 256 == 0; }
    cudaStream_t stream{};
    Workspace *w = nullptr;
    State *st = nullptr;
    B *pool = nullptr, *peer_y = nullptr, *peer_block = nullptr;
    float *peer_partial = nullptr;
    size_t capacity = limit;
    std::map<std::string, void *> weights;
    explicit Rank(int i) : id(i) {}
    Rank(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(id);
        if (handle)
            cublasDestroy(handle);
    }
    void start_split() {
        rows /= 2;
        w += rows * id;
    }
    void end_split() {
        w -= rows * id;
        rows *= 2;
    }
    void half_hc(int layer, bool mlp, Rank &partner) {
        start_split();
        auto p = "layers." + std::to_string(layer) +
                 (mlp ? ".mlp_hyper_connection." : ".attn_hyper_connection.");
        {
            inject_norm(p);
            read_hc(p, false, true, partner.w + id * rows);
        }
        end_split();
    }
    TokenTable tokens{};
    std::map<std::string, B *> packed_mix;
    Layout attention_layout = Layout::planes;
    Layout prepared = Layout::scalar;
    template <class Out>
    void gemm(const B *matrix, const B *x, Out *y, int n, int d, Layout layout = Layout::scalar,
              int count = 0) {
        const int m = count ? count : rows;
        // Preserve routing data at the start of scratch across the shared expert.
        constexpr int region = 16 << 20; // 32 MiB in BF16 elements
        static_assert(sizeof(Routes) <= region * sizeof(B));
        require(n * d <= region && n * d % 2048 == 0, "Invalid dense projection dimensions");
        if (layout == Layout::planes) {
            require(d == 2048, "Invalid plane width");
            restore_planes<<<n, 256, 0, stream>>>(reinterpret_cast<const unsigned *>(matrix), n,
                                                  scratch);
            matrix = scratch;
        } else if (layout == Layout::scalar) {
            restore_columns<<<n * d / 2048, 256, 0, stream>>>(matrix, scratch + region);
            matrix = scratch + region;
        }
        // Prefill producers keep their rows in checkpoint order. Only the
        // packed routed experts require the scalar activation permutation.
        const float one = 1.f, zero = 0;
        blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, d, &one, matrix,
                          CUDA_R_16BF, d, x, CUDA_R_16BF, sizeof(Workspace) / sizeof(B), &zero, y,
                          sizeof(Out) == 4 ? CUDA_R_32F : CUDA_R_16BF, sizeof(Workspace) / sizeof(Out),
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    B *weight(const std::string &name) { return static_cast<B *>(weights.at(name)); }
    Packed packed(const std::string &name) {
        return {static_cast<unsigned *>(weights.at(name + "_packed")),
                static_cast<unsigned *>(weights.at(name + "_scale"))};
    }

    void mv(const std::string &name, const B *x, B *y, int n, int d) {
        gemm(weight(name + ".weight"), x, y, n, d);
    }
    void inject_norm(const std::string &p) {
        residual_norm<<<grid(4), 256, 0, stream>>>(w, weight(p + "hc_norm.weight"));
    }
    void read_hc(const std::string &p, bool last = false, bool ready = false,
                 Workspace *peer = nullptr) {
        if (!ready)
            norm<<<grid(4), 256, 0, stream>>>(w->residual, weight(p + "hc_norm.weight"), w->normalized);
        bool fused = !last && !p.starts_with("mtp.");
        if (fused) {
            gemm(weight(p + "input_mix_weight_down.weight"), w->normalized, w->high, 264, 8192,
                 prepared);
        } else {
            gemm(weight(p + "input_mix_weight_down.weight"), w->normalized, w->high, 256, 8192);
            if (!last)
                gemm(weight(p + "block_inject_weight.weight"), w->normalized, w->gates, 4, 8192);
        }
        if (fused && peer && rows >= 1024 && rows % 32 == 0) {
            // Scratch is available between projection and attention/MLP.
            auto matrix = scratch;
            if (auto it = packed_mix.find(p); it != packed_mix.end())
                matrix = it->second;
            else
                pack_mix<<<8192, 256, 0, stream>>>(matrix, weight(p + "input_mix_weight_up.weight"));
            pack_low<<<grid(1), 256, 0, stream>>>(w);
            mix_tc<<<dim3(32, rows / 32), 256, 0, stream>>>(w, peer, matrix);
            return;
        }
        prep_low<<<grid(1), 256, 0, stream>>>(w, fused);
        gemm(weight(p + "input_mix_weight_up.weight"), w->low, w->high, 8192, 256);
        mix_high<<<grid(8), 256, 0, stream>>>(w, peer);
    }
    void write_hc() { inject<<<grid(32), 256, 0, stream>>>(w->residual, w->block, w->gates); }
    void ple(const std::string &p) {
        mv(p + "key_proj", w->ple, w->k, 8192, 2048);
        mv(p + "value_proj", w->ple, w->v, 2048, 2048);
        norm<<<grid(4), 256, 0, stream>>>(w->residual, weight(p + "norm_query.weight"), w->q);
        norm<<<grid(4), 256, 0, stream>>>(w->k, weight(p + "norm_key.weight"), w->k);
        ple_gate<<<grid(4), 256, 0, stream>>>(w->q, w->k, w->v,
                                                  w->embedding.gated);
        norm<<<grid(4), 256, 0, stream>>>(w->embedding.gated, weight(p + "norm_conv.weight"),
                                         w->embedding.conv_input);
        ple_batch<<<grid(32), 256, 0, stream>>>(w, weight(p + "conv1d.weight"), st->ple);
        ple_history<<<dim3(32, 1, 9), 256, 0, stream>>>(w, st->ple, rows);
    }
    void linear(const std::string &p, int layer) {
        auto join = [&](std::string name, int n, int start) {
            restore_planes<<<n, 256, 0, stream>>>(
                reinterpret_cast<const unsigned *>(weight(p + "in_proj_" + name + ".weight")), n,
                scratch + 2048 * start);
        };
        join("qkv", 4096, 0);
        join("z", 2048, 4096);
        join("a", 16, 6144);
        join("b", 16, 6160);
        gemm(scratch, w->x, w->q, 6176, 2048, Layout::contiguous);
        auto buf = reinterpret_cast<DeltaRow *>(scratch);
        static_assert(sizeof(DeltaRow) * batch_rows * 8 < 256 * 1024 * 1024);
        require(rows >= 3, "Short delta batch");
        delta_prepare<<<grid(8), 128, 0, stream>>>(w, weight(p + "A_log"), weight(p + "dt_bias"), buf,
                                                   weight(p + "conv1d.weight"), st->conv[layer]);
        batch_history<<<dim3(16, 1, 3), 256, 0, stream>>>(w, st->conv[layer], rows);
        warp_delta<6, 3><<<74, 224, 0, stream>>>(w, buf, st->delta[layer], rows);
        publish_gated<<<grid(8), 256, 0, stream>>>(w, weight(p + "norm.weight"), w->y + id * 2048,
                                                   peer_y, (layer >= 2) ? id : -1);
    }
    // Reserve at most 256 MiB of the existing scratch buffer for relevance.
    // One FP32 score per four KV positions costs capacity bytes per row.
    // Powers of two preserve the causal kernel's 32-query groups.
    int index_rows() const {
        static_assert((batch_rows & (batch_rows - 1)) == 0);
        static_assert(limit * chunk_rows <= (256ull << 20));
        int n = batch_rows;
        while (n * capacity > (256ull << 20))
            n /= 2;
        return n;
    }
    void index_keys(const std::string &p, int layer, B *compressed, int skip = 0) {
        auto prefix = p + "indexer.";
        mv(prefix + "index_qk_proj", w->x, w->sparse.qk, 640, 2048);
        auto out = w + skip;
        // A repaired draft group has the original GEMM shape, but only
        // the final four rows may write the index or the shared KV pool.
        stage_index<<<dim3(1, 1, rows - skip), 128, 0, stream>>>(
            out->sparse.qk, &st->index[layer], &out->step, &out->sparse,
            reinterpret_cast<float *>(scratch), int(capacity / 4), index_rows() - 1);
        index_project<<<dim3(5, 1, rows - skip), 128, 0, stream>>>(
            out->sparse.qk, &st->index[layer], compressed, weight(prefix + "q_layernorm.weight"),
            weight(prefix + "k_layernorm.weight"), &out->step);
    }
    template <class KV> KV *layer_keys(int layer) {
        size_t stride = capacity * (512 * sizeof(KV) + 32 * sizeof(B));
        return reinterpret_cast<KV *>(reinterpret_cast<char *>(pool) + layer * stride);
    }
    void select_index(int i, Rank &peer) {
        static_assert(min_tensor_rows == 32);
        int layer = i / 4;
        B *compressed = capacity > limit ? reinterpret_cast<B *>(layer_keys<E5>(layer) + capacity * 512)
                                         : layer_keys<B>(layer) + capacity * 512;
        index_keys("layers." + std::to_string(i) + ".self_attn.", layer, compressed);
        // The two ranks have identical index queries. Assign each query
        // to one rank and exchange the ordered winners before attention.
        const int band = index_rows(), first = id * (rows / 2), end = first + rows / 2;
        for (int start = first; start < end; start += band) {
            const int count = std::min(band, end - start);
            Workspace *part = w + start;
            // At minimum width each rank owns only eight query pairs.
            const int tiles = (capacity / 4 + 63) / 64;
            if (count == 16)
                causal_index<8><<<tiles, 128, 0, stream>>>(part, compressed);
            else
                causal_index<16><<<dim3(tiles, 1, count / 32), 128, 0, stream>>>(part, compressed);
            dim3 blocks(1, 1, count);
            if (capacity > 20480)
                select_exact<<<blocks, 512, 0, stream>>>(part);
            else if (capacity > 4096)
                select_medium<<<blocks, 256, 0, stream>>>(&part->sparse, &part->step);
            else
                select_blocks<<<blocks, 256, 0, stream>>>(&part->sparse, &part->step);
        }
        publish_selection<<<rows / 2, 128, 0, stream>>>(w + first, peer.w + first);
    }
    template <class KV> void full(const std::string &p, int layer) {
        auto keys = layer_keys<KV>(layer);
        auto values = keys + capacity * 256;
        gemm(weight(p + "q_proj.weight"), w->x, w->q, 4096, 2048, attention_layout);
        gemm(weight(p + "k_proj.weight"), w->x, w->k, 256, 2048, attention_layout);
        gemm(weight(p + "v_proj.weight"), w->x, w->v, 256, 2048, attention_layout);
        rope_kv<<<grid(9), 256, 0, stream>>>(w, weight(p + "q_norm.weight"),
                                             weight(p + "k_norm.weight"), keys, values);
        score_softmax<score_warps, score_fragments>
            <<<rows, score_warps * 32, score_bytes, stream>>>(w, keys);
        value_vec<4, 256><<<grid(1), 64, 0, stream>>>(w, values, w->y + id * 2048, peer_y, id);
    }
    template <int bits, int group> void routed(const std::string &p) {
        auto routes = reinterpret_cast<Routes *>(scratch);
        CUDA(cudaMemsetAsync(routes->count, 0, sizeof(routes->count), stream));
        CUDA(cudaMemsetAsync(&routes->ntiles, 0, 4, stream));
        classify<<<rows * 8 / 256, 256, 0, stream>>>(w, routes, id, single_shared());
        plan_routes<<<1, 256, 0, stream>>>(routes);
        int max_jobs = rows / 4 + 128;
        gate32<bits, group, 4, 4>
            <<<dim3(2, max_jobs, 2), 128, 0, stream>>>(w, routes, packed(p + "experts.gate_up_proj"));
        down32<bits, group, 4><<<dim3(16, max_jobs), 128, 0, stream>>>(
            w, routes, packed(p + "experts.down_proj"), peer_partial, id);
    }
    void ffn(const std::string &p, Format fmt, int slot) {
        gemm(weight(p + "gate.weight"), w->x, w->scores, 256, 2048, prepared);

        route_prefill<<<grid(1), 32, 0, stream>>>(w);
        const bool single = single_shared();
        const int count = single ? rows / 2 : rows;
        if (single) {
            auto routes = reinterpret_cast<Routes *>(scratch);
            assign_shared<<<rows / 256, 256, 0, stream>>>(w, routes, rows / 2);
            pack_routed<<<rows, 256, 0, stream>>>(w, routes, id);
        }
        gemm(weight(p + "shared_expert.up_proj.weight"), single ? w->y : w->x, w->high, 1032, 2048,
             Layout::scalar, count);
        apply_shared<<<dim3(2, 1, count), 256, 0, stream>>>(w);
        gemm(weight(p + "shared_expert.down_proj.weight"), w->shared_act, w->shared, 2048, 512,
             Layout::scalar, count);

        if (!single)
            pack_routed<<<rows, 256, 0, stream>>>(w, nullptr, id);
        if (fmt.bits == 5)
            routed<5, 128>(p);
        else if (fmt.group == 64)
            routed<4, 64>(p);
        else
            routed<4, 128>(p);
    }

    void receive(Rank &other, int layer) {
        if (layer == 0)
            write_hc();
        if (layer != 39)
            return;
        start_split();
        write_hc();
        CUDA(cudaMemcpy2DAsync(other.w[rows * id].residual, sizeof(Workspace), w->residual,
                               sizeof(Workspace), sizeof(w->residual), rows, cudaMemcpyDeviceToDevice,
                               stream));
        end_split();
    }
    void attention(int i) {
        auto p = "layers." + std::to_string(i) + ".";
        if (i == 1)
            ple(p + "ple.");
        if (i < 2)
            read_hc(p + "attn_hyper_connection.");
        if (i % 4 == 3) {
            if (capacity > limit)
                full<E5>(p + "self_attn.", i / 4);
            else
                full<B>(p + "self_attn.", i / 4);
        } else
            linear(p + "linear_attn.", i - i / 4);
    }
    void output_projection(int i) {
        auto name = "layers." + std::to_string(i) +
                    (i % 4 == 3 ? ".self_attn.o_proj.weight" : ".linear_attn.out_proj.weight");
        auto matrix = weight(name);
        if (i >= 2) {
            start_split();
            gemm(matrix, w->y, w->block, 2048, 4096, Layout::contiguous);
            end_split();
        } else {
            gemm(matrix + id * 1024 * 4096, w->y, w->block + id * 1024, 1024, 4096,
                 Layout::contiguous);
            copy_proj<<<grid(1), 128, 0, stream>>>(w->block + id * 1024, peer_block);
        }
    }
    void feedforward(int i, const Model &m) {
        auto p = "layers." + std::to_string(i) + ".";
        if (i < 2) {
            inject_norm(p + "mlp_hyper_connection.");
            read_hc(p + "mlp_hyper_connection.", false, true);
        }
        ffn(p + "mlp.", m.formats[i], i % 2);
    }
    template <class KV> void draft_prepare(int skip = 0) {
        draft_norm<<<grid(2), 256, 0, stream>>>(w, tokens,
                                                weight("mtp.pre_fc_norm_embedding.weight"),
                                                weight("mtp.pre_fc_norm_hidden.weight"), false);
        gemm(weight("mtp.fc_embedding.weight"), w->ple, w->x, 2048, 2048);
        for (int j = 0; j < 4; j++)
            gemm(weight("mtp.fc_hidden.weight"), w->normalized + 2048 * j, w->high + 2048 * j, 2048,
                 2048);
        draft_add<<<grid(32), 256, 0, stream>>>(w);
        read_hc("mtp.layers.0.attn_hyper_connection.");
        const std::string p = "mtp.layers.0.self_attn.";
        // Rebuild committed draft KV with the target's actual hidden states.
        // Later proposals overwrite any uncommitted suffix.
        auto keys = layer_keys<KV>(10);
        if (capacity > budget)
            index_keys(p, 10, reinterpret_cast<B *>(keys + capacity * 512), skip);
        gemm(weight(p + "k_proj.weight"), w->x, w->k, 256, 2048, Layout::planes);
        gemm(weight(p + "v_proj.weight"), w->x, w->v, 256, 2048, Layout::planes);
        rope_kv<<<dim3(1, 1, rows - skip), 256, 0, stream>>>(
            w + skip, nullptr, weight(p + "k_norm.weight"), keys, keys + capacity * 256);
    }
};
} // namespace tensor
