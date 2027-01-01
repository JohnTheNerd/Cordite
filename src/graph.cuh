// Included in gpu.cu inside namespace cordite. A single launch replays both devices.
// Events create graph dependencies at capture time, avoiding a host rendezvous
// between layers. A fork and join bracket all work on the second stream.
struct Replay {
    struct Buffer {
        Step step[chunk_rows];
        Embedding embedding[chunk_rows];
        float logits[8 * vocab];
        PresenceMask masks[8];

        void penalty(int row, const PresenceMask &committed, const int *prefix, int count) {
            auto &mask = masks[row];
            mask = committed;
            for (int i = 0; i < count; ++i)
                mask.add(prefix[i]);
            step[row].seen = mask.bits;
            step[row].presence = mask.amount;
        }
    };
    Rank *ranks;
    Buffer *buffer = nullptr;
    // Only the final prompt token needs the LM head. Other positions
    // use the largest prefill graph that fits before that token.
    static constexpr int tail_graph = 2, chunk_graph = 3, draft_graph = 4;
    static constexpr int verification(int depth) { return draft_graph + depth; }
    static constexpr int multi = 9, fast = multi + 9;
    static constexpr int small_draft = 2 * fast, wide_draft = small_draft + 1;
    static int proposal(DraftVocab head, int full) {
        return head == DraftVocab::small ? small_draft : head == DraftVocab::wide ? wide_draft : full;
    }
    cudaGraphExec_t graphs[wide_draft + 1]{};
    cudaEvent_t events[2]{};
    cudaEvent_t begin{}, end{}, head_start{}, head_end{};
    explicit Replay(Rank *ranks) : ranks(ranks) {
        CUDA(cudaSetDevice(0));
        if (ranks[0].options.profile) {
            CUDA(cudaEventCreate(&begin));
            CUDA(cudaEventCreate(&end));
            CUDA(cudaEventCreate(&head_start));
            CUDA(cudaEventCreate(&head_end));
        }
        CUDA(cudaHostAlloc(&buffer, sizeof(Buffer), cudaHostAllocPortable | cudaHostAllocMapped));
        for (int i = 0; i < 2; i++) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming));
        }
    }
    ~Replay() {
        cudaSetDevice(0);
        for (auto g : graphs)
            if (g)
                cudaGraphExecDestroy(g);
        for (auto e : events)
            cudaEventDestroy(e);
        if (begin) {
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
            cudaEventDestroy(head_start);
            cudaEventDestroy(head_end);
        }
        cudaFreeHost(buffer);
    }
    void signal(int id) {
        CUDA(cudaSetDevice(id));
        CUDA(cudaEventRecord(events[id], ranks[id].stream));
    }
    void wait(int id) {
        CUDA(cudaSetDevice(id));
        CUDA(cudaStreamWaitEvent(ranks[id].stream, events[1 - id], 0));
    }
    void capture(const Model &model, int index) {
        int width = index == small_draft ? draft_small : index == wide_draft ? draft_wide : 0;
        int mode = width ? draft_graph : index % fast;
        bool independent = mode > multi, draft = mode == draft_graph,
             verify = mode > draft_graph && !independent,
             logits = mode == 1 || verify || draft || independent;
        for (int r = 0; r < 2; r++) {
            ranks[r].independent = independent;
            ranks[r].rows = independent           ? mode - multi
                            : mode == chunk_graph ? chunk_rows
                            : mode == tail_graph  ? tail_rows
                            : verify              ? mode - draft_graph + 1
                                                  : 1;
            ranks[r].verify = verify;
        }
        cudaGraph_t graph = nullptr;
        CUDA(cudaSetDevice(0));
        CUDA(cudaStreamBeginCapture(ranks[0].stream, cudaStreamCaptureModeThreadLocal));
        try {
            if (begin)
                CUDA(cudaEventRecordWithFlags(begin, ranks[0].stream, cudaEventRecordExternal));
            signal(0);
            wait(1);
            for (int r = 0; r < 2; r++) {
                CUDA(cudaSetDevice(r));
                if (draft)
                    CUDA(cudaMemcpyAsync(&ranks[r].w->step, buffer->step, sizeof(Step),
                                         cudaMemcpyHostToDevice, ranks[r].stream));
                else
                    ranks[r].start(buffer->step, buffer->embedding);
            }
            for (int i = draft ? 40 : 0; i < (draft ? 41 : 40); i++) {
                for (int r = 0; r < 2; r++) {
                    CUDA(cudaSetDevice(r));
                    auto &rank = ranks[r];
                    if (draft) {
                        rank.draft_prepare(true);
                        if (rank.staging)
                            CUDA(cudaMemcpyAsync(rank.staging + 2 * partial_n * chunk_rows,
                                                 rank.w->y + r * 2048, 4096, cudaMemcpyDeviceToHost,
                                                 rank.stream));
                    } else
                        rank.attention(i);
                    signal(r);
                }
                for (int r = 0; r < 2; r++)
                    wait(r);
                for (int r = 0; r < 2; r++) {
                    CUDA(cudaSetDevice(r));
                    ranks[r].output_projection(i, ranks[1 - r]);
                    signal(r);
                }
                for (int r = 0; r < 2; r++)
                    wait(r);
                for (int r = 0; r < 2; r++) {
                    CUDA(cudaSetDevice(r));
                    ranks[r].feedforward(i, model, ranks[1 - r]);
                    signal(r);
                }
                for (int r = 0; r < 2; r++) {
                    wait(r);
                    ranks[r].receive(ranks[1 - r], i);
#ifdef CORDITE_LAYER_TEST
                    if (!r && mode == 1)
                        capture_layer(ranks[r], i);
#endif
                }
            }
            for (int r = 0; r < 2; r++) {
                CUDA(cudaSetDevice(r));
                auto &rank = ranks[r];
                if (logits) {
                    // Without a middle-row copy GPU 0 owns the entire prefix.
                    // Both ranks still project the tails of their original shards.
                    int prefix = vocab / 2;
                    if (width)
                        prefix = ranks[1].draft_middle ? width : (r ? 0 : 2 * width);
                    rank.finish(buffer->logits, draft, r ? nullptr : head_start,
                                r ? nullptr : head_end, prefix);
                }
                if (!draft && model.mtp && !independent) {
                    if (logits)
                        CUDA(cudaMemcpy2DAsync(rank.w->target, sizeof(Workspace), rank.w->residual,
                                               sizeof(Workspace), sizeof(rank.w->target), rank.rows,
                                               cudaMemcpyDeviceToDevice, rank.stream));
                    if (mode != 1)
                        rank.draft_prepare(false);
                }
            }
            signal(1);
            wait(0);
            if (end)
                CUDA(cudaEventRecordWithFlags(end, ranks[0].stream, cudaEventRecordExternal));
        } catch (...) {
            cudaSetDevice(0);
            cudaStreamEndCapture(ranks[0].stream, &graph);
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        CUDA(cudaStreamEndCapture(ranks[0].stream, &graph));
        auto status = cudaGraphInstantiate(&graphs[index], graph, 0);
        cudaGraphDestroy(graph);
        CUDA(status);
    }
    void run(int mode) {
        CUDA(cudaGraphLaunch(graphs[mode], ranks[0].stream));
        CUDA(cudaStreamSynchronize(ranks[0].stream));
    }
};
