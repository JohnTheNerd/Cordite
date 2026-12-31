// Public token histories, real hash domains, bounded surrogate row storage.
// Included only by warp_unpack.cu. Each GPU rank is simulated separately.
constexpr unsigned trace_tokens = 12288, tail = 192, documents = 9;

__global__ void check_trace(Work *w, Work *peer, const unsigned *ids, const uint32_t *rows,
                            unsigned *failed, int rank) {
    unsigned head = threadIdx.x / 32 + rank * 8;
    unsigned row = ids[blockIdx.x * 16 + head] % count;
    for (int i = threadIdx.x & 31; i < 64; i += 32) {
        uint32_t x = rows[row * 64 + i];
        if (w[blockIdx.x].ple[head][i] != x || peer[blockIdx.x].ple[head][i] != x)
            atomicAdd(failed, 1);
    }
}

int trace_test(const char *dir, const char *file, bool managed, bool compare_groups) {
    gate(managed);
    Catalog c(dir);
    auto rows = sample(c);
    FormatRows packed(rows);
    Hash hash{};
    auto load = [&](std::string k, auto &v) {
        auto &t = c.get("model.language_model.layers.1.ple.ple_embedding." + k, "I64", {v.size()});
        t.file->read(t.offset, v.data(), t.bytes);
    };
    load("layer_multipliers", hash.factors);
    load("ngram_heads_offsets", hash.offsets);
    load("ngram_heads_vocab_sizes", hash.sizes);
    Lookup d{};
    d.configure(hash);
    std::ifstream cases(file);
    std::vector<Step> steps(documents * trace_tokens);
    std::vector<std::array<uint32_t, 16>> addresses(steps.size());
    for (unsigned i = 0; i < steps.size(); ++i) {
        auto &s = steps[i];
        require(bool(cases >> s.token) && s.token >= 0 && s.token < vocab, "Invalid trace token");
        s.previous = i % trace_tokens ? steps[i - 1].token : eos;
        s.older = i % trace_tokens >= 2 ? steps[i - 2].token : eos;
        addresses[i] = hash(s.token, s.previous, s.older);
    }
    cases >> std::ws;
    require(cases.eof(), "Unexpected extra trace data");
    gate(managed);
    check(cudaSetDevice(0));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    require(free >= (1000u << 20), "Insufficient free GPU memory");
    std::cout << (compare_groups ? "source grouped rows " : "source trace rows ") << count
              << " free_MiB " << (free >> 20) << std::endl;
    d.mapped = reinterpret_cast<uint32_t *>(upload(packed.split, true));
    auto *extra = upload(packed.extra, true);
    if (!packed.raw.empty())
        d.raw = reinterpret_cast<uint32_t *>(upload(packed.raw));
    auto *plain = reinterpret_cast<uint32_t *>(upload(rows));
    auto *ids = reinterpret_cast<unsigned *>(upload(addresses));
    auto *inputs = upload(steps);
    Work *space, *peer;
    check(cudaMalloc(&space, trace_tokens * sizeof(Work)));
    check(cudaMalloc(&peer, trace_tokens * sizeof(Work)));
    constexpr unsigned budget = 411200 * (sizeof(Row) + 4);
    constexpr unsigned large = 160u << 20, bulk = trace_tokens - tail;
    unsigned *table = nullptr, *owner = nullptr;
    std::vector<unsigned> owners(bulk);
    if (compare_groups) {
        check(cudaMalloc(&table, buckets * sizeof(unsigned)));
        check(cudaMalloc(&owner, bulk * sizeof(unsigned)));
    }
    check(cudaMalloc(&d.tags, compare_groups ? large : budget));
    unsigned *stats, *failed;
    check(cudaMalloc(&stats, trace_tokens * 8 * sizeof(unsigned)));
    check(cudaMalloc(&failed, sizeof(unsigned)));
    std::vector<unsigned> hits(trace_tokens * 8);
    int least, greatest;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t stream;
    check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least));
    cudaEvent_t start, mid, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&mid));
    check(cudaEventCreate(&end));
    constexpr int variants = 6;
    for (int block = 0; block < 3 * variants * 2; ++block) {
        int trial = block / (variants * 2);
        int profile = (block / 2 + trial * 2) % variants;
        d.rank = block % 2;
        int mode = std::min(profile, 3);
        unsigned bytes = profile == 5 ? 64u << 20 : budget;
        bool grouped = compare_groups && profile != 0 && profile != 4;
        if (compare_groups) {
            mode = profile == 2 ? 0 : 3;
            bytes = profile == 3 ? 64u << 20 : profile >= 4 ? large : budget;
        }
        d.slots = mode ? bytes / (mode == 1 ? 260 : 180) / 64 * 64 : 0;
        auto *data = d.tags + d.slots;
        gate(managed);
        if (d.slots)
            check(cudaMemsetAsync(d.tags, 255, d.slots * sizeof(unsigned), stream));
        check(cudaMemsetAsync(stats, 0, hits.size() * sizeof(unsigned), stream));
        auto launch = [&](int which, unsigned j, unsigned n) {
            auto run = [&]<int variant>() {
                trace_rows<variant, 8, count><<<n, 256, 0, stream>>>(d, extra, space + j, peer + j, data, stats + j * 8,
                                                         grouped ? owner : nullptr);
            };
            switch (which) {
            case 0: run.operator()<0>(); break;
            case 1: run.operator()<1>(); break;
            case 2: run.operator()<2>(); break;
            case 3: run.operator()<3>(); break;
            }
        };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (unsigned j = trace_tokens - tail; j < trace_tokens; ++j) {
            // Give each independent row its own block for latency-sensitive reads.
            if (compare_groups || profile >= 4)
                trace_rows<0, 1, count><<<8, 32, 0, stream>>>(d, extra, space + j, peer + j, data, stats + j * 8);
            else
                launch(mode, j, 1);
        }
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphDestroy(graph));
        check(cudaGraphUpload(exec, stream));
        for (unsigned i = 0; i < 2 * documents; ++i) {
            gate(managed);
            auto offset = i % documents * trace_tokens;
            check(cudaMemcpy2DAsync(space, sizeof(Work), inputs + offset, sizeof(Step), sizeof(Step),
                                    trace_tokens, cudaMemcpyDeviceToDevice, stream));
            check(cudaMemsetAsync(failed, 0, sizeof(unsigned), stream));
            if (compare_groups) {
                check(cudaMemset2DAsync(space->ple, sizeof(Work), 0x5a, 4096, trace_tokens, stream));
                check(cudaMemsetAsync(stats, 0, hits.size() * sizeof(unsigned), stream));
            }
            check(cudaMemsetAsync(peer, 0xa5, trace_tokens * sizeof(Work), stream));
            check(cudaEventRecord(start, stream));
            if (grouped) {
                check(cudaMemsetAsync(table, 255, buckets * sizeof(unsigned), stream));
                elect<<<(bulk + 127) / 128, 128, 0, stream>>>(space, d.rank, table, owner, bulk);
            }
            launch(mode, 0, bulk);
            if (grouped)
                broadcast_rows<<<bulk, 256, 0, stream>>>(space, peer, owner, d.rank);
            check(cudaEventRecord(mid, stream));
            check(cudaGraphLaunch(exec, stream));
            check(cudaEventRecord(end, stream));
            check_trace<<<trace_tokens, 256, 0, stream>>>(space, peer, ids + offset * 16, plain, failed, d.rank);
            check(cudaStreamSynchronize(stream));
            unsigned bad = 0;
            check(cudaMemcpy(&bad, failed, sizeof(bad), cudaMemcpyDeviceToHost));
            require(!bad, "Incorrect cache row");
            float ms, step;
            check(cudaEventElapsedTime(&ms, start, mid));
            check(cudaEventElapsedTime(&step, mid, end));
            check(cudaMemcpy(hits.data(), stats, hits.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
            auto split = hits.end() - tail * 8;
            unsigned reused = 0;
            if (grouped) {
                check(cudaMemcpy(owners.data(), owner, bulk * sizeof(unsigned), cudaMemcpyDeviceToHost));
                for (unsigned j = 0; j < bulk; ++j) {
                    unsigned src = owners[j];
                    require(src < bulk && owners[src] == src, "Invalid representative");
                    if (src == j)
                        continue;
                    for (unsigned h = d.rank * 8; h < d.rank * 8 + 8; ++h)
                        require(addresses[offset + src][h] == addresses[offset + j][h], "Different lookup IDs");
                    reused += 8;
                }
            }
            std::cout << "sample " << profile << " " << trial << " " << d.rank << " " << i << " " << d.slots
                      << " " << std::accumulate(hits.begin(), split, 0u) << " " << ms * 1000 << " "
                      << std::accumulate(split, hits.end(), 0u) << " " << step * 1000 / tail;
            if (compare_groups)
                std::cout << " " << reused;
            std::cout << "\n";
        }
        check(cudaGraphExecDestroy(exec));
    }
    check(cudaMemGetInfo(&free, &total));
    std::cout << "complete free_MiB " << (free >> 20) << std::endl;
    return 0;
}
