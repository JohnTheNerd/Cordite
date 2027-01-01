// Included in gpu.cu. The scheduler is the only owner of the streams.
#include "tensor/plan.cuh"

#include "hot.cuh"
class GraphRuntime final : public Resident {
    Rank ranks[2] = {Rank(0), Rank(1)};
    const Model &model;
    Engrams &table;
    int slots;
    bool allowed;
    bool can_shard = false;
    // The local original half never moves. Its duplicate on the other
    // GPU becomes storage for the projected half owned by that peer.
    // Called only after upload or at an offline comparison boundary.
    void embeddings(bool shard) {
        constexpr int half = vocab / 2 * 2048, batch = 2048;
        static_assert(batch * 2048 * sizeof(B) <= sizeof(State));
        B *a = ranks[0].weight("embed_tokens.weight");
        B *b = ranks[1].weight("embed_tokens.weight");
        if (shard == bool(ranks[0].projected.low))
            return;
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            B *local = r.id ? b + half : a;
            B *other = r.id ? b : a + half;
            if (shard) {
                auto tmp = reinterpret_cast<B *>(r.st);
                for (int j = 0; j < vocab / 2; j += batch) {
                    int n = std::min(batch, vocab / 2 - j);
                    normalize_tokens<<<n, 256, 0, r.stream>>>(
                        local + j * 2048, r.weight("mtp.pre_fc_norm_embedding.weight"), tmp);
                    project_tokens<<<dim3(256, n), 256, 0, r.stream>>>(
                        tmp, r.weight("mtp.fc_embedding.weight"), other + j * 2048);
                }
                CUDA(cudaMemsetAsync(r.st, 0, sizeof(State), r.stream));
                r.tokens = {a, b + half};
                r.projected = {a + half, b};
            } else {
                CUDA(cudaMemcpyAsync(other, r.id ? a : b + half, half * sizeof(B),
                                     cudaMemcpyDeviceToDevice, r.stream));
                B *base = r.id ? b : a;
                r.tokens = {base, base + half};
                r.projected = {};
            }
        }
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            CUDA(cudaStreamSynchronize(r.stream));
        }
    }
    int hot_mib;
    size_t long_workspace() const {
        return tensor::long_storage +
               (table.options.stage ? tensor::long_rows * sizeof(Embedding) : 0);
    }
#ifdef CORDITE_PACK_TEST
    int pack_mode = 0;
    struct Registration {
        void *base = nullptr;
        Bytes *extra = nullptr;
        ~Registration() {
            if (extra)
                cudaFreeHost(extra);
            if (base) {
                cudaSetDevice(0);
                cudaHostUnregister(base);
            }
        }
    } registration;
#endif
    Prefetch prefetch{ranks, hot};
    std::unique_ptr<Replay> replay;
    std::unique_ptr<tensor::Plan> plan;

  public:
    GraphRuntime(const Model &m, Engrams &table, int slots, bool host, bool extended, int hot_mib,
                 bool shard_hot, bool tensor_core, ExecutionOptions options)
        : model(m), table(table), slots(slots), allowed(extended), hot_mib(hot_mib) {
        require(slots > 0 && slots <= 8 && model.mtp, "Invalid runtime configuration");
        first_rows = table.options.first_rows;
        require(!table.options.compress || !hot_mib, "Lossless engram storage requires hot_mib = 0");
        bool link = false;
        bool display[2]{true, true};
        hot.automatic = hot_mib == auto_hot || hot_mib == device_hot;
        bool peer = topology(false, &link, hot.automatic ? display : nullptr) && !host;
        require(!(table.options.stage || table.options.prefetch) || (peer && tensor_core && !hot_mib),
                "Engram staging and prefetch require peer Tensor Core prefill and hot_mib = 0");
        can_shard = peer && link;
        prefetch.shard = (shard_hot || hot.automatic) && peer && link;
        for (int i = 0; i < 2; ++i)
            prefetch.dev[i].display = display[i];
        for (auto &r : ranks) {
            r.options = options;
            r.expert_parallel = peer && tensor_core;
            r.allocate(model, peer, (extended || r.expert_parallel) ? long_limit : limit, true, slots,
                       extended ? long_workspace() : 0);
        }
        if (peer)
            for (int i = 0; i < 2; i++) {
                ranks[i].peer_y = ranks[1 - i].w->y + i * 2048;
                ranks[i].peer_partial = ranks[1 - i].w->other;
                ranks[i].peer_block = ranks[1 - i].w->block + i * 1024;
            }
        upload(model, ranks);
        if (options.reduced_draft)
            prepare_draft(ranks, can_shard, options.vision_on_second);
        embeddings(can_shard && options.shard_draft);
        if (hot_mib == device_hot && extended && prefetch.shard)
            prefetch.map(table);
        tier(false);
    }
#ifdef CORDITE_PACK_TEST
#include "pack_runtime.cuh"
#endif
    bool supports_shortlists() const override { return true; }
    bool supports_reduced_draft() const override { return ranks[0].options.reduced_draft; }
    bool batch_pair() const override { return ranks[0].options.batch_pair; }
    bool supports_presence() const override { return ranks[0].options.presence_top; }
    void maintain_hot(bool idle) override { prefetch.maintain(idle); }
    void prefetch_prompt(const int *tokens, int pos, int count) override {
        if (table.options.prefetch)
            table.prefetch_prompt(tokens, pos, count);
    }
    void reset_lookup(bool device) override {
        require(prefetch.mapped_table, "No mapped table");
        prefetch.use_mapping = device;
        tier(false);
        prefetch.next_growth = {};
        maintain_hot(true);
        require(hot.sharded && hot.device == device, "Lookup mode unavailable");
        hot.hits = hot.uploads = hot.chunks = hot.overlapped = tensor_tokens = 0;
        table.cache.hits = table.cache.misses = 0;
    }
    std::array<float, 2> replay_times() const override {
        require(replay->begin, "Replay profiling disabled");
        std::array<float, 2> ms{};
        CUDA(cudaEventElapsedTime(&ms[0], replay->head_start, replay->head_end));
        CUDA(cudaEventElapsedTime(&ms[1], replay->begin, replay->end));
        return ms;
    }
    void reset_execution(ExecutionOptions options) override {
        require(!options.shard_draft || can_shard, "NVLink required for sharded draft test");
        for (auto &r : ranks)
            r.options = options;
        embeddings(options.shard_draft);
        tier(false);
        prefetch.next_growth = {};
        maintain_hot(true);
    }
    void verification_kernels(ExecutionOptions test) override {
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            CUDA(cudaStreamSynchronize(r.stream));
            r.options.share_mix = test.share_mix;
            r.options.share_index = test.share_index;
            r.options.stripe_mix = test.stripe_mix;
            r.options.scan_index = test.scan_index;
            r.options.batch_select = test.batch_select;
        }
        for (int offset : {0, Replay::fast}) {
            for (auto &r : ranks)
                r.compact = offset != 0;
            for (int graph : {1, Replay::draft_graph, Replay::verification(1), Replay::verification(2),
                              Replay::verification(3), Replay::verification(4)}) {
                int mode = offset + graph;
                CUDA(cudaSetDevice(0));
                CUDA(cudaGraphExecDestroy(replay->graphs[mode]));
                replay->graphs[mode] = nullptr;
                replay->capture(model, mode);
            }
        }
        capture_drafts();
    }
    // Both callers finish the normal capture loop in compact mode.
    void capture_drafts() {
        if (!ranks[0].options.reduced_draft)
            return;
        for (int mode : {Replay::small_draft, Replay::wide_draft}) {
            CUDA(cudaSetDevice(0));
            if (replay->graphs[mode]) {
                CUDA(cudaGraphExecDestroy(replay->graphs[mode]));
                replay->graphs[mode] = nullptr;
            }
            replay->capture(model, mode);
        }
    }
    int tensor_rows() const override { return plan ? plan->width : 0; }
    void tier(bool extended) override {
        require(!extended || allowed, "Long tier disabled");
        prefetch.collect();
        for (int i = 0; i < 2; ++i)
            prefetch.release_extra(i);
        // Between launches only. The scheduler rebuilds all live histories.
        replay.reset();
        plan.reset();
        for (auto &r : ranks)
            r.capacity = extended ? long_limit : limit;
        int hot_budget = allowed && !extended ? (hot.automatic ? hot_limit_mib : hot_mib) : 0;
        if (ranks[0].expert_parallel) {
            bool shared = extended && slots > long_banks;
            // With eight slots: eight independent live states, four temporary
            // prefixes for one verifier and one saved prompt per lane.
            int live = shared ? slots + max_verify - 1 : slots * max_verify;
            int snapshots = slots * (shared ? 1 : PrefixCheckpoints::slots);
            for (auto &r : ranks) {
                r.state_stride = shared ? 1 : max_verify;
                r.snapshots = r.st + live;
                require((live + snapshots) * sizeof(State) +
                                (extended ? long_workspace() : 0) <=
                            r.state_bytes,
                        "Overlapping prefill arena");
            }
            plan = std::make_unique<tensor::Plan>(ranks);
            plan->init(slots, table.options.stage);
            hot_budget = std::min(hot_budget, hot_limit_mib - plan->reservation() - plan->window_mib());
        }
        hot.capacity = allowed && !extended
                           ? hot_limit_mib - (plan ? plan->reservation() + plan->window_mib() : 0)
                           : 0;
        prefetch.configure(hot_budget, slots);
#ifdef CORDITE_PACK_TEST
        configure_pack(extended);
#endif
        replay = std::make_unique<Replay>(ranks);
        for (int offset : {0, Replay::fast}) {
            for (auto &r : ranks)
                r.compact = offset != 0;
            for (int mode = 0; mode <= Replay::verification(4); mode++) {
                if (offset && (mode == 0 || mode == Replay::chunk_graph || mode == Replay::tail_graph))
                    continue;
                replay->capture(model, offset + mode);
            }
            for (int n = 2; n <= slot_limit(); n++)
                replay->capture(model, offset + Replay::multi + n);
        }
        capture_drafts();
    }
    int slot_limit() const { return slots; }
    bool shared_rollback() const override { return ranks[0].state_stride == 1; }
    int commit_prefix(int slot, int state) override {
        if (!state || !shared_rollback())
            return state;
        require(slot >= 0 && slot < slots && state > 0 && state < max_verify, "Invalid MTP prefix");
        // Preserve the lane's sparse index ring. Only convolution and GDN
        // history need rollback. The next verification may reuse this bank.
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            CUDA(cudaMemcpyAsync(r.st + slot, r.st + slots + state - 1, tensor::recurrent,
                                 cudaMemcpyDeviceToDevice, r.stream));
        }
        for (int i = 1; i >= 0; --i) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaStreamSynchronize(ranks[i].stream));
        }
        return 0;
    }
    bool move_kv(int from, int to, int count) override {
        require(from >= 0 && to >= 0 && count > 0 && !(from % 4 || to % 4 || count % 4) &&
                    size_t(std::max(from, to) + count) <= ranks[0].capacity,
                "Invalid KV movement");
        if (from == to)
            return true;
        // Only between replays. Preserve per-slot draft targets in rows
        // 8..15. Rows 16..31 are scratch for the 32-row prefill graph.
        static_assert(chunk_rows > 16);
        constexpr size_t scratch = (chunk_rows - 16) * sizeof(Workspace);
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            auto copy = [&](char *start, size_t stride) {
                auto src = start + from * stride;
                auto dst = start + to * stride;
                size_t bytes = count * stride;
                if (std::abs(from - to) >= count) {
                    CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, r.stream));
                    return;
                }
                // cudaMemcpy requires disjoint spans. Stage overlaps in
                // memmove order on this rank's stream, with no allocation.
                for (size_t done = 0; done < bytes;) {
                    size_t n = std::min(scratch, bytes - done);
                    size_t offset = to < from ? done : bytes - done - n;
                    CUDA(cudaMemcpyAsync(r.w + 16, src + offset, n, cudaMemcpyDeviceToDevice, r.stream));
                    CUDA(cudaMemcpyAsync(dst + offset, r.w + 16, n, cudaMemcpyDeviceToDevice, r.stream));
                    done += n;
                }
            };
            size_t stride = 256 * (r.capacity > limit ? sizeof(E5) : sizeof(B));
            for (int layer = 0; layer < 11; ++layer) {
                auto keys = r.layer_keys<char>(layer);
                auto values = keys + r.capacity * stride;
                copy(keys, stride);
                copy(values, stride);
                copy(values + r.capacity * stride, 32 * sizeof(B));
            }
        }
        for (int i = 1; i >= 0; --i) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaStreamSynchronize(ranks[i].stream));
        }
        return true;
    }
    void checkpoint(int slot, int snapshot, bool save) override {
        require(slot >= 0 && slot < slot_limit() && snapshot >= -1 &&
                    snapshot < PrefixCheckpoints::slots,
                "Invalid checkpoint");
        if (!save)
            prefetch.ready[slot] = {};
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            State *current = r.st + slot * r.state_stride;
            if (snapshot < 0)
                CUDA(cudaMemsetAsync(current, 0, sizeof(State), r.stream));
            else {
                int index = shared_rollback() ? slot : slot * PrefixCheckpoints::slots + snapshot;
                State *copy = r.snapshots + index;
                CUDA(cudaMemcpyAsync(save ? copy : current, save ? current : copy, sizeof(State),
                                     cudaMemcpyDeviceToDevice, r.stream));
            }
        }
        // The checkpoint copies are independent across tensor-parallel ranks.
        for (int i = 1; i >= 0; --i) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaStreamSynchronize(ranks[i].stream));
        }
    }
    const float *resume_terminal(std::span<const Input> group, int width) override {
        require(bool(plan), "Missing tensor plan");
        if (!plan->resume(group, width))
            return nullptr;
        plan->finish(replay->buffer->logits, false);
        return replay->buffer->logits;
    }
    void stash(int slot, int row) override {
        // Prefill never writes the saved LM head input in rows 8 through 15.
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            CUDA(cudaMemcpyAsync(r.w[8 + slot].target, r.w[row].target, sizeof(r.w->target),
                                 cudaMemcpyDeviceToDevice, r.stream));
        }
        CUDA(cudaSetDevice(0));
    }
    const float *run(Pass pass, std::span<const Input> rows, int source) override {
        int n = int(rows.size());
        // A full scalar chunk is also the smallest Tensor Core graph.
        // Unaligned continuations and scalar-only plans keep the scalar path.
        if (pass == Pass::prefill &&
            (n > chunk_rows || (n == min_tensor_rows && plan && tensor_tail(rows.front().pos)))) {
            auto &x = rows.front();
            require(plan && x.slot >= 0 && x.slot < slot_limit(), "Invalid Tensor Core request");
            bool last = x.pos + n == x.length;
            plan->run(model, table, rows, last, prefetch, first_rows);
            tensor_tokens += n;
            if (!last)
                return nullptr;
            plan->finish(replay->buffer->logits, false);
            return replay->buffer->logits;
        }
        const bool draft = pass == Pass::draft;
        int mode = pass == Pass::prefill  ? (n == 32  ? Replay::chunk_graph
                                             : n == 8 ? Replay::tail_graph
                                                      : 0)
                   : draft                ? Replay::draft_graph
                   : pass == Pass::verify ? Replay::verification(n - 1)
                   : n == 1               ? 1
                                          : Replay::multi + n;
        if (pass != Pass::prefill && rows[0].compact)
            mode += Replay::fast;
        if (draft && rows[0].compact && ranks[0].options.reduced_draft) {
            mode = Replay::proposal(rows[0].draft_head, mode);
        }
        require(n >= 1 && n <= chunk_rows && (pass != Pass::decode || n <= slot_limit()) &&
                    mode >= 0 && mode < int(std::size(replay->graphs)) &&
                    replay->graphs[mode],
                "Uncaptured graph");
        auto &in = *replay->buffer;
        // Independent slots have unrelated histories. Hash each lane separately,
        // then coalesce duplicate rows and dispatch all misses to the reader pool once.
        std::array<uint32_t, 8 * 16> planned;
        for (int i = 0; i < n; i++) {
            auto &x = rows[i];
            require(x.slot >= 0 && x.slot < slot_limit() && x.base >= 0 && x.base % 4 == 0 &&
                        x.pos >= 0 && x.pos < x.length && size_t(x.base + x.pos) < ranks[0].capacity &&
                        x.state >= 0 && x.state < max_verify,
                    "Invalid row");
            int pos = x.pos;
            in.step[i] = {x.ids[pos], pos,     pos + 1 < x.length ? x.ids[pos + 1] : 0,
                          source,     x.state, x.slot * ranks[0].state_stride,
                          x.base,     x.rope,  x.group,
                          x.visual};
            if (pass != Pass::prefill && rows.front().compact && supports_presence()) {
                if (x.presence) {
                    // Draft inputs are one token behind verification inputs.
                    // Each row sees only its own hypothetical committed prefix.
                    int end = pos + int(draft);
                    require(end < x.length && x.proposals <= end + 1, "Invalid proposal history");
                    in.penalty(i, *x.presence, x.ids + end + 1 - x.proposals, x.proposals);
                }
            }
            if (hot.device)
                in.step[i].history(x.ids, pos);
            if (shared_rollback()) {
                require(!x.state, "Uncommitted shared prefix");
                in.step[i].rollback_offset = slots - 1 - x.slot;
            }
#ifdef CORDITE_PACK_TEST
            if (ranks[0].pack.source) {
                in.step[i].history(x.ids, pos);
                if (!draft && !ranks[0].pack.mapped) {
                    auto ids = table.hash(x.ids[pos], pos ? x.ids[pos - 1] : eos,
                                          pos > 1 ? x.ids[pos - 2] : eos);
                    ranks[0].pack.gather(reinterpret_cast<char *>(in.embedding) + i * 16 * packed_stride,
                                         ids.data());
                }
                continue;
            }
#endif
            if (pass == Pass::decode && !hot.sharded) {
                auto ids = table.hash(x.ids[pos], pos ? x.ids[pos - 1] : eos,
                                      pos > 1 ? x.ids[pos - 2] : eos);
                std::copy(ids.begin(), ids.end(), planned.begin() + i * 16);
            }
        }
#ifdef CORDITE_PACK_TEST
        if (ranks[0].pack.source) {
            CUDA(cudaSetDevice(0));
            replay->run(mode);
            return in.logits;
        }
#endif
        if (hot.device) {
            CUDA(cudaSetDevice(0));
            replay->run(mode);
            return in.logits;
        }
        if (mode == Replay::chunk_graph && hot.mib) {
            const auto &x = rows[0];
            auto &loc = prefetch.ready[x.slot];
            if (loc.pos != x.pos)
                prefetch.fill(table, x, x.pos, false);
            in.step[0].prepared = 2 * x.slot + loc.bank;
            loc.pos = -1;
            CUDA(cudaSetDevice(0));
            CUDA(cudaGraphLaunch(replay->graphs[mode], ranks[0].stream));
            if (x.pos + 2 * chunk_rows < x.length)
                prefetch.fill(table, x, x.pos + chunk_rows, true);
            CUDA(cudaStreamSynchronize(ranks[0].stream));
            return in.logits;
        }
        if (hot.sharded && !draft) {
            // An independent batch can span many slots. Use the inactive bank
            // of slot zero, leaving every prefetched chunk intact.
            int bank = 1 - prefetch.ready[0].bank;
            prefetch.scatter(table, rows, bank);
            in.step[0].prepared = bank;
        } else if (pass == Pass::decode)
            table.fetch_many(nullptr, 0, n, in.embedding, planned.data());
        else if (!draft)
            table.fetch_many(rows[0].ids, rows[0].pos, n, in.embedding);
        CUDA(cudaSetDevice(0));
        replay->run(mode);
        return in.logits;
    }
};
std::unique_ptr<Resident> resident(const Model &model, Engrams &table, int slots, bool host,
                                   bool extended, int hot_mib, bool shard_hot, bool tensor_core, ExecutionOptions options) {
    return std::make_unique<GraphRuntime>(model, table, slots, host, extended, hot_mib, shard_hot,
                                          tensor_core, options);
}
