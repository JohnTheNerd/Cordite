#include "rank.cuh"
namespace tensor {
// Included after rank.cuh. The scheduler is the sole owner of both graphs.
constexpr int minimum = min_tensor_rows;
constexpr size_t mib = 1u << 20;
constexpr size_t recurrent = offsetof(State, index);
static_assert(recurrent == offsetof(cordite::State, index));
static_assert(offsetof(State, delta) == offsetof(cordite::State, delta));
constexpr size_t projection = size_t(2048) * 4096 * sizeof(B);
constexpr size_t scratch_bytes = 288 * mib;
constexpr size_t state_bytes = (sizeof(State) + 255) & ~size_t(255);
// Short-tier workspace reuse saves 384 MiB. Spend 370 MiB of that
// space on checkpoint-order projections. Long graphs restore on demand.
constexpr size_t fixed_bytes = state_bytes + scratch_bytes + 40 * projection;
constexpr int mix_elements = 264 * 8192, gate_elements = 256 * 2048;
constexpr size_t prepared_bytes = 40 * (2 * mix_elements + gate_elements) * sizeof(B);
static_assert(prepared_bytes <= batch_rows * 3 * 8192 * sizeof(B));
constexpr size_t storage = batch_rows * sizeof(Workspace) + fixed_bytes + prepared_bytes;
constexpr int long_rows = 1024;
constexpr size_t long_storage = long_rows * sizeof(Workspace) + fixed_bytes;
static_assert(long_storage <=
              size_t(8 - long_banks) * (max_verify + PrefixCheckpoints::slots) * sizeof(cordite::State));
constexpr int reserved_mib = (storage + mib - 1) / mib;
static_assert(reserved_mib < hot_limit_mib);
// Extra copies exist only in short-context storage. Keep the scalar
// layouts for narrow graphs, MTP repair and the long-context tier.
constexpr int mix_mib = 38 * 2 * 4, attention_mib = 10 * (4096 + 256 + 256) / 256;
static_assert(reserved_mib + mix_mib + attention_mib < hot_limit_mib);
struct Plan {
    cordite::Rank *scalar;
    Rank ranks[2] = {Rank(0), Rank(1)};
    struct Buffer {
        Step step[batch_rows];
        Embedding embedding[batch_rows];
    };
    Buffer *input = nullptr;
    // One group per serving lane plus a capture-stable staging group.
    // CLI graphs do not use this storage.
    struct Tail {
        B hidden[4][8192];
    };
    Tail *tails[2]{};
    int slots = 0;
    // At most one speculative host read, never a second scheduler thread.
    // Verify the entire dependency span (including the two predecessor
    // tokens) before using it after a cancellation or lane interleave.
    std::vector<Embedding> ahead;
    std::vector<int> span;
    int next_slot = -1, next_pos = -1;
    // Current graph consumes Workspace::ple. Upload the following graph
    // into one contiguous rolling window per rank, outside both workspaces.
    Embedding *window[2]{};
    cudaStream_t upload[2]{};
    bool staged = false;
    cudaEvent_t events[2]{};
    std::map<int, cudaGraphExec_t> graphs;

    const int width;
    explicit Plan(cordite::Rank *pair)
        : scalar(pair), width(pair[0].capacity > limit ? long_rows : batch_rows) {}
    Plan(const Plan &) = delete;
    ~Plan() {
        cudaSetDevice(0);
        for (auto [n, graph] : graphs)
            if (graph)
                cudaGraphExecDestroy(graph);
        for (auto e : events)
            if (e)
                cudaEventDestroy(e);
        for (int i = 1; i >= 0; --i) {
            cudaSetDevice(i);
            if (upload[i]) {
                cudaStreamSynchronize(upload[i]);
                cudaStreamDestroy(upload[i]);
            }
            if (tails[i])
                cudaFree(tails[i]);
        }
        if (input)
            cudaFreeHost(input);
    }
    int reservation() const {
        return reserved_mib + (scalar[0].options.prepare_prefill && width == batch_rows
                                   ? mix_mib + attention_mib : 0);
    }
    int window_mib() const { return staged ? width * sizeof(Embedding) / mib : 0; }
    void init(int lanes = 0, bool stage = false) {
        slots = lanes;
        staged = stage;
        CUDA(cudaSetDevice(0));
        CUDA(cudaHostAlloc(&input, sizeof(Buffer), cudaHostAllocPortable));
        for (auto &r : ranks) {
            auto &s = scalar[r.id];
            CUDA(cudaSetDevice(r.id));
            if (slots)
                CUDA(cudaMalloc(&tails[r.id], (slots + 1) * sizeof(Tail)));
            CUDA(cudaEventCreateWithFlags(&events[r.id], cudaEventDisableTiming));
            r.stream = s.stream;
            r.pool = s.pool;
            // Workspace grows from the end of the pool. Short KV and hot
            // rows grow from the start. Long KV destroys this plan first.
            r.capacity = s.capacity;
            char *base;
            if (r.capacity > limit) {
                // Long-context state banks grow from the start of the arena.
                // The resident runtime checks their end against this workspace.
                base = reinterpret_cast<char *>(s.st) + s.state_bytes - long_storage;
            } else {
                require(s.pool_allocated >= s.pool_bytes() + (reservation() + window_mib()) * mib,
                        "Missing prefill workspace");
                base = reinterpret_cast<char *>(s.pool) + s.pool_allocated - reservation() * mib;
            }
            if (staged) {
                window[r.id] = reinterpret_cast<Embedding *>(base - width * sizeof(Embedding));
                CUDA(cudaStreamCreateWithFlags(&upload[r.id], cudaStreamNonBlocking));
            }
            r.w = reinterpret_cast<Workspace *>(base);
            base += width * sizeof(Workspace);
            r.st = reinterpret_cast<State *>(base);
            base += state_bytes;
            r.scratch = reinterpret_cast<B *>(base);
            base += scratch_bytes;
            r.weights = s.weights;
            r.tokens = s.tokens;
            // The split residual kernel needs both halves of each output
            // projection. Assemble the existing BF16 tiles once per tier.
            for (int i = 0; i < 40; i++) {
                auto name = "layers." + std::to_string(i) +
                            (i % 4 == 3 ? ".self_attn.o_proj.weight" : ".linear_attn.out_proj.weight");
                r.weights.at(name) = base;
                for (int j = 0; j < 2; j++)
                    CUDA(cudaMemcpyAsync(base + j * (projection / 2), scalar[j].weight(name),
                                         projection / 2, cudaMemcpyDeviceToDevice, r.stream));
                auto matrix = reinterpret_cast<B *>(base);
                restore_columns<<<2048 * 4096 / 2048, 256, 0, r.stream>>>(matrix, matrix);
                base += projection;
            }
            if (width == batch_rows) {
                auto prepare = [&](const std::string &name, int elements) {
                    auto matrix = reinterpret_cast<B *>(base);
                    restore_columns<<<elements / 2048, 256, 0, r.stream>>>(r.weight(name), matrix);
                    r.weights.at(name) = matrix;
                    base += elements * sizeof(B);
                };
                for (int i = 0; i < 40; ++i) {
                    auto p = "layers." + std::to_string(i) + ".";
                    prepare(p + "attn_hyper_connection.input_mix_weight_down.weight", mix_elements);
                    prepare(p + "mlp_hyper_connection.input_mix_weight_down.weight", mix_elements);
                    prepare(p + "mlp.gate.weight", gate_elements);
                }
                r.prepared = Layout::contiguous;
                if (s.options.prepare_prefill) {
                    for (int i = 2; i < 40; ++i)
                        for (auto part : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
                            auto p = "layers." + std::to_string(i) + "." + part;
                            auto dst = reinterpret_cast<B *>(base);
                            pack_mix<<<8192, 256, 0, r.stream>>>(
                                dst, r.weight(p + "input_mix_weight_up.weight"));
                            r.packed_mix.emplace(p, dst);
                            base += 8192 * 256 * sizeof(B);
                        }
                    for (int i = 3; i < 40; i += 4) {
                        auto p = "layers." + std::to_string(i) + ".self_attn.";
                        for (auto part : {"q_proj.weight", "k_proj.weight", "v_proj.weight"}) {
                            int n = part[0] == 'q' ? 4096 : 256;
                            auto src = reinterpret_cast<const unsigned *>(r.weight(p + part));
                            auto dst = reinterpret_cast<B *>(base);
                            restore_planes<<<n, 256, 0, r.stream>>>(src, n, dst);
                            r.weights.at(p + part) = dst;
                            base += n * 2048 * sizeof(B);
                        }
                    }
                    r.attention_layout = Layout::contiguous;
                    require(base <= reinterpret_cast<char *>(s.pool) + s.pool_allocated,
                            "Prepared weights exceed prefill storage");
                }
            }
            CUDA(cudaStreamSynchronize(r.stream));
            CUDA(cudaFuncSetAttribute(score_softmax<score_warps, score_fragments, B>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, score_bytes));
            CUDA(cudaFuncSetAttribute(score_softmax<score_warps, score_fragments, E5>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, score_bytes));
            blas(cublasCreate(&r.handle));
            blas(cublasSetStream(r.handle, r.stream));
            blas(cublasSetMathMode(r.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
            blas(cublasSetWorkspace(r.handle, r.scratch + (128 << 20), 32 << 20));
        }
        for (auto &r : ranks) {
            auto w = ranks[1 - r.id].w;
            r.peer_y = w->y + r.id * 2048;
            r.peer_partial = w->other;
            r.peer_block = w->block + r.id * 1024;
        }
    }
    void signal(int id) {
        CUDA(cudaSetDevice(id));
        CUDA(cudaEventRecord(events[id], ranks[id].stream));
    }
    void wait(int id) {
        CUDA(cudaSetDevice(id));
        CUDA(cudaStreamWaitEvent(ranks[id].stream, events[1 - id], 0));
    }
    template <class F> void both(F f, bool sync = true) {
        for (int i = 0; i < 2; i++) {
            CUDA(cudaSetDevice(i));
            f(ranks[i]);
            if (sync)
                signal(i);
        }
        if (sync)
            for (int i = 0; i < 2; i++)
                wait(i);
    }
    void capture(const Model &model, int n, bool hot, bool head = false) {
        auto &exec = graphs[head ? -n : n];
        cudaGraph_t graph = nullptr;
        CUDA(cudaSetDevice(0));
        CUDA(cudaStreamBeginCapture(ranks[0].stream, cudaStreamCaptureModeThreadLocal));
        try {
            signal(0);
            wait(1);
            both(
                [&](Rank &r) {
                    r.rows = n;
                    if (staged && !head)
                        return;
                    CUDA(cudaMemcpy2DAsync(&r.w->step, sizeof(Workspace), input->step, sizeof(Step),
                                           sizeof(Step), n, cudaMemcpyHostToDevice, r.stream));
                    if (auto *cache = scalar[r.id].device_rows) {
                        embed_cached<<<r.grid(32), 256, 0, r.stream>>>(r.tokens,
                                                                      r.w, ranks[1 - r.id].w, cache);
                        return;
                    }
                    tensor::embed<<<r.grid(32), 256, 0, r.stream>>>(r.tokens,
                                                                    r.w->residual, &r.w->step);
#ifdef CORDITE_PACK_TEST
                    auto &pack = scalar[r.id].pack;
                    if (pack.mapped)
                        launch_pack(pack, nullptr, r.w, ranks[1 - r.id].w, n, r.stream);
#endif
                    if (!hot && !staged)
                        CUDA(cudaMemcpy2DAsync(r.w->ple, sizeof(Workspace), input->embedding,
                                               sizeof(Embedding), sizeof(Embedding), n,
                                               cudaMemcpyHostToDevice, r.stream));
                },
                false);
            // Layer one is the first consumer. Keep GEMM widths and all
            // layer arithmetic identical on either side of the boundary.
            for (int i = staged && !head ? 1 : 0; i < (head ? 1 : 40); i++) {
                if (i >= 2)
                    both([&](Rank &r) { r.half_hc(i, false, ranks[1 - r.id]); });
#ifdef CORDITE_LAYER_TEST
                // Interior layers fuse the prior MLP injection into the
                // following attention normalization. Rank 1 owns the last row.
                if (i >= 2)
                    capture_layer(ranks[1], i - 1);
#endif
                if (i % 4 == 3 && ranks[0].capacity > budget)
                    both([&](Rank &r) { r.select_index(i, ranks[1 - r.id]); });
                both([&](Rank &r) { r.attention(i); });
                both([&](Rank &r) { r.output_projection(i); }, i < 2);
                if (i >= 2)
                    both([&](Rank &r) { r.half_hc(i, true, ranks[1 - r.id]); });
                both([&](Rank &r) { r.feedforward(i, model); });
                both([&](Rank &r) {
                    auto routes =
                        r.single_shared() ? reinterpret_cast<const Routes *>(r.scratch) : nullptr;
                    owner_combine<<<dim3(8, 1, n), 256, 0, r.stream>>>(r.w, ranks[1 - r.id].w, r.id,
                                                                       i > 0, routes);
                });
                both([&](Rank &r) { r.receive(ranks[1 - r.id], i); }, i == 39);
#ifdef CORDITE_LAYER_TEST
                if (i == 0 || i == 39)
                    capture_layer(ranks[1], i);
#endif
            }
            if (!head)
                both(
                [&](Rank &r) {
                    // Draft repair overwrites the residual. Preserve the target
                    // before the final head and any subsequent speculative step.
                    auto w = scalar[r.id].w;
                    CUDA(cudaMemcpyAsync(w->target, r.w[n - 1].residual, sizeof(w->target),
                                         cudaMemcpyDeviceToDevice, r.stream));
                    if (slots)
                        CUDA(cudaMemcpy2DAsync(tails[r.id] + slots, sizeof(w->target),
                                               r.w[n - 4].residual, sizeof(Workspace),
                                               sizeof(w->target), 4, cudaMemcpyDeviceToDevice, r.stream));
                    if (!model.mtp)
                        return;
                    if (r.capacity > limit)
                        r.draft_prepare<E5>();
                    else
                        r.draft_prepare<B>();
                },
                false);
            signal(1);
            wait(0);
            CUDA(cudaGetLastError());
        } catch (...) {
            cudaSetDevice(0);
            cudaStreamEndCapture(ranks[0].stream, &graph);
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        CUDA(cudaStreamEndCapture(ranks[0].stream, &graph));
        auto status = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        CUDA(status);
    }

    void finish(float *logits, bool compact) {
        for (int i = 0; i < 2; i++) {
            CUDA(cudaSetDevice(i));
            auto &r = scalar[i];
            r.rows = 1;
            r.compact = compact;
            r.finish(logits);
        }
        for (int i = 1; i >= 0; --i) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaStreamSynchronize(scalar[i].stream));
        }
    }
    // Keep the original GEMM dimensions on append. cuBLAS can select
    // different reduction trees for a four-row projection. Only publish
    // the affected group, including its pooled sparse index key.
    bool resume(std::span<const Input> group, int n) {
        require(group.size() == 4 && n >= minimum && n <= width && !(n & (n - 1)),
                "Invalid terminal group");
        const auto &last = group.back();
        const int end = last.pos + 1;
        require(last.slot >= 0 && last.slot < slots && end % 4 == 0 && end >= n &&
                    end <= last.length && last.base >= 0 &&
                    size_t(last.base + end) <= scalar[0].capacity,
                "Invalid terminal position");
        const bool exact = end == last.length;
        if (!exact)
            for (int i = 0; i < 4; i++) {
                const auto &x = group[i];
                int t = end - 4 + i;
                input->step[i] = {last.ids[t], t, last.ids[t + 1], -1, 0, 0, last.base,
                                  x.rope, x.group};
            }
        both([&](Rank &r) {
            auto tail = tails[r.id] + last.slot;
            if (exact) {
                auto w = scalar[r.id].w;
                CUDA(cudaMemcpyAsync(w->target, tail->hidden[3], sizeof(w->target),
                                     cudaMemcpyDeviceToDevice, r.stream));
                CUDA(cudaMemcpyAsync(w->residual, w->target, sizeof(w->target),
                                     cudaMemcpyDeviceToDevice, r.stream));
                return;
            }
            r.rows = n;
            int skip = n - 4;
            auto out = r.w + skip;
            CUDA(cudaMemset2DAsync(&r.w->step, sizeof(Workspace), 0, sizeof(Step), skip, r.stream));
            CUDA(cudaMemset2DAsync(r.w->residual, sizeof(Workspace), 0, sizeof(out->residual), skip,
                                   r.stream));
            CUDA(cudaMemcpy2DAsync(&out->step, sizeof(Workspace), input->step, sizeof(Step),
                                   sizeof(Step), 4, cudaMemcpyHostToDevice, r.stream));
            CUDA(cudaMemcpy2DAsync(out->residual, sizeof(Workspace), tail, sizeof(out->residual),
                                   sizeof(out->residual), 4, cudaMemcpyDeviceToDevice, r.stream));
            if (r.capacity > limit)
                r.draft_prepare<E5>(skip);
            else
                r.draft_prepare<B>(skip);
        });
        // input->step may be reused immediately by a following graph.
        for (int i = 1; i >= 0; --i) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaStreamSynchronize(ranks[i].stream));
        }
        return exact;
    }
    void stage_window(Engrams &table, const Input &x, int pos, int n) {
#ifdef CORDITE_PACK_TEST
        auto &pack = scalar[0].pack;
        if (pack.mapped)
            return;
        if (pack.source) {
            constexpr size_t stride = 16 * packed_stride;
            auto host = reinterpret_cast<char *>(input->embedding);
            for (int offset = 0; offset < n; offset += 2048) {
                int rows = std::min(n - offset, 2048);
                for (int j = offset; j < offset + rows; ++j) {
                    int t = pos + j;
                    auto ids = table.hash(x.ids[t], t ? x.ids[t - 1] : eos, t > 1 ? x.ids[t - 2] : eos);
                    pack.gather(host + j * stride, ids.data());
                }
                for (int i = 0; i < 2; ++i) {
                    CUDA(cudaSetDevice(i));
                    CUDA(cudaMemcpyAsync(reinterpret_cast<char *>(window[i]) + offset * stride,
                                         host + offset * stride, rows * stride,
                                         cudaMemcpyHostToDevice, upload[i]));
                }
            }
            for (int i = 1; i >= 0; --i) {
                CUDA(cudaSetDevice(i));
                CUDA(cudaStreamSynchronize(upload[i]));
            }
            return;
        }
#endif
        // As soon as a tile is committed in token order, upload it on both
        // devices. The pinned tile remains immutable until both copies finish.
        auto publish = [&](size_t offset, size_t count) {
            for (int i = 0; i < 2; ++i) {
                CUDA(cudaSetDevice(i));
                CUDA(cudaMemcpyAsync(window[i] + offset, input->embedding + offset,
                                     count * sizeof(Embedding), cudaMemcpyHostToDevice, upload[i]));
            }
        };
        try {
            table.prefill(x.ids, pos, n, x.length, input->embedding, publish);
            for (int i = 1; i >= 0; --i) {
                CUDA(cudaSetDevice(i));
                CUDA(cudaStreamSynchronize(upload[i]));
            }
        } catch (...) {
            for (int i = 1; i >= 0; --i) {
                cudaSetDevice(i);
                cudaStreamSynchronize(upload[i]);
            }
            cudaStreamSynchronize(ranks[0].stream);
            throw;
        }
    }
    template <class Prefetch>
    void run(const Model &model, Engrams &table, std::span<const Input> rows, bool last,
             Prefetch &cache, int first_rows = 0) {
        int n = int(rows.size());
        const auto &x = rows.front();
        require(x.pos % 4 == 0 && x.base % 4 == 0 && n >= minimum && n <= width && !(n & (n - 1)) &&
                    x.pos >= 0 && x.pos + n <= x.length && x.base >= 0 &&
                    size_t(x.base + x.pos + n) <= scalar[0].capacity,
                "Invalid Tensor Core extent");
        if (staged && !graphs.contains(-n))
            capture(model, n, false, true);
        if (!graphs.contains(n))
            capture(model, n, cache.stats.mib != 0);
        for (int i = 0; i < n; i++) {
            auto &a = rows[i];
            int t = x.pos + i;
            require(a.slot == x.slot && a.pos == t && a.base == x.base && a.ids == x.ids,
                    "Mixed prefill rows");
            input->step[i] = {
                x.ids[t], t,       t + 1 < x.length ? x.ids[t + 1] : 0, -1, 0, 0, x.base, a.rope,
                a.group,  a.visual};
#ifdef CORDITE_PACK_TEST
            if (scalar[0].pack.mapped)
                input->step[i].history(a.ids, t);
#endif
            if (cache.stats.device)
                input->step[i].history(a.ids, t);
        }
        const bool ready = x.pos >= 2 && x.slot == next_slot && x.pos == next_pos &&
                           int(span.size()) == n + 2 &&
                           std::equal(span.begin(), span.end(), x.ids + x.pos - 2);
        next_slot = -1;
        if (ready && !staged)
            std::copy_n(ahead.data(), n, input->embedding);
        if (!staged && !ready && !cache.stats.device && !cache.stats.mib)
            table.prefill(x.ids, x.pos, n, x.length, input->embedding);
        if (!ready && !cache.stats.device && cache.stats.mib) {
            for (int i = 0; i < n; i += chunk_rows) {
                // Write into the graph input directly, including peer stores
                // on NVLink. Do not disturb the per-slot scalar lookahead.
                uint4 *direct[2];
                for (int r = 0; r < 2; r++)
                    direct[r] = reinterpret_cast<uint4 *>(ranks[r].w[i].ple);
                cache.fill(table, x, x.pos + i, false, direct);
            }
        }
        // Copy each lane locally. The fork and join bracket both devices.
        // Every wide replay starts and ends on a complete index group.
        both(
            [&](Rank &r) {
                CUDA(cudaMemcpyAsync(r.st, scalar[r.id].st + x.slot * scalar[r.id].state_stride, recurrent,
                                     cudaMemcpyDeviceToDevice, r.stream));
            },
            false);
        signal(1);
        wait(0);
        if (staged) {
            CUDA(cudaGraphLaunch(graphs.at(-n), ranks[0].stream));
            if (!ready)
                stage_window(table, x, x.pos, n);
            signal(0);
            wait(1);
            // Restore the original projection stride. The transfer streams
            // may reuse their windows immediately after these copies.
            both([&](Rank &r) {
#ifdef CORDITE_PACK_TEST
                auto &pack = scalar[r.id].pack;
                if (pack.source) {
                    if (!pack.mapped)
                        launch_pack(pack, window[r.id], r.w, ranks[1 - r.id].w, n, r.stream);
                } else
#endif
                CUDA(cudaMemcpy2DAsync(r.w->ple, sizeof(Workspace), window[r.id],
                                       sizeof(Embedding), sizeof(Embedding), n,
                                       cudaMemcpyDeviceToDevice, r.stream));
                signal(r.id);
                CUDA(cudaStreamWaitEvent(upload[r.id], events[r.id], 0));
            }, false);
            wait(0);
        }
        CUDA(cudaGraphLaunch(graphs.at(n), ranks[0].stream));
        signal(0);
        wait(1);
        both(
            [&](Rank &r) {
                auto &s = scalar[r.id];
                CUDA(cudaMemcpyAsync(s.st + x.slot * s.state_stride, r.st, recurrent,
                                     cudaMemcpyDeviceToDevice, r.stream));
                if (last && slots)
                    CUDA(cudaMemcpyAsync(tails[r.id] + x.slot, tails[r.id] + slots, sizeof(Tail),
                                         cudaMemcpyDeviceToDevice, r.stream));
                if (last)
                    CUDA(cudaMemcpyAsync(s.w->residual, s.w->target, sizeof(s.w->residual),
                                         cudaMemcpyDeviceToDevice, r.stream));
            },
            false);
        signal(1);
        wait(0);
        try {
            // With GPU rows, the active graph owns both staging areas.
            // Keep that path synchronous and respect exclusive placement.
            int pos = x.pos + n;
            int count = tensor_extent(width, x.length, pos, false, first_rows);
#ifdef CORDITE_PACK_TEST
            if (scalar[0].pack.mapped)
                count = 0;
#endif
            if (!cache.stats.mib && count) {
                span.assign(x.ids + pos - 2, x.ids + pos + count);
                if (staged)
                    stage_window(table, x, pos, count);
                else {
                    ahead.resize(count);
                    table.prefill(x.ids, pos, count, x.length, ahead.data());
                }
                next_slot = x.slot;
                next_pos = pos;
            }
        } catch (...) {
            cudaStreamSynchronize(ranks[0].stream);
            throw;
        }
        CUDA(cudaStreamSynchronize(ranks[0].stream));
    }
};
} // namespace tensor
