// Offline additions to GraphRuntime. The caller drains the scheduler
// before each mode change. The next tier() rebuilds all captured graphs.
std::vector<Embedding> reference_rows;
unsigned reference_exceptions = 0;
void select_pack(int mode) {
    require(mode >= 0 && mode <= 6 && (!registration.extra || mode >= 4) && can_shard && allowed && table.options.stage &&
                table.compressed_store() && !hot_mib, "Invalid compressed GPU comparison");
    pack_mode = mode;
    tier(false);
}
void configure_pack(bool extended) {
    for (auto &r : ranks)
        r.pack = {};
    require(!extended || pack_mode < 4, "Parallel comparison requires the short context pool");
    if (!pack_mode || extended)
        return;
    const auto &store = *table.compressed_store();
    if (pack_mode >= 2 && !registration.base) {
        CUDA(cudaSetDevice(0));
        void *ptr = store.packed.get();
        CUDA(cudaHostRegister(ptr, store.count * packed_stride,
                              cudaHostRegisterPortable | cudaHostRegisterMapped));
        registration.base = ptr;
    }
    for (auto &r : ranks) {
        CUDA(cudaSetDevice(r.id));
        auto &d = r.pack;
        d.source = &store;
        d.rank = r.id;
        r.peer_work = ranks[1 - r.id].w;
        std::copy_n(table.hash.factors.begin(), 3, d.factor);
        std::copy_n(table.hash.sizes.begin(), 16, d.size);
        std::copy_n(table.hash.offsets.begin(), 16, d.offset);
        if (pack_mode >= 2) {
            void *ptr = nullptr;
            CUDA(cudaHostGetDevicePointer(&ptr, registration.base, 0));
            d.mapped = static_cast<const uint32_t *>(ptr);
        }
        // Borrow only the free interval between short KV and the plan.
        size_t begin = r.pool_bytes(), end = begin + (hot.capacity << 20);
        require(end <= r.pool_allocated, "Invalid packed cache budget");
        auto take = [&](size_t bytes) {
            size_t offset = begin;
            begin += (bytes + 255) & ~size_t(255);
            require(begin <= end, "Packed comparison exceeds free short-context space");
            return reinterpret_cast<char *>(r.pool) + offset;
        };
        auto copy = [&](const void *in, size_t bytes) {
            auto ptr = take(bytes);
            if (bytes)
                CUDA(cudaMemcpy(ptr, in, bytes, cudaMemcpyHostToDevice));
            return ptr;
        };
        d.lut = reinterpret_cast<const unsigned long long *>(copy(store.codec.table.data(),
                                                                  sizeof(store.codec.table)));
        d.raw = reinterpret_cast<const uint32_t *>(copy(store.raw.get(), store.overflow * sizeof(Row)));
        if (!d.mapped)
            d.transfer = reinterpret_cast<uint32_t *>(take(chunk_rows * 16 * packed_stride));
        if (pack_mode >= 4) {
            d.configure(table.hash);
            if (!registration.extra) {
                require(r.id == 0 && !reference_rows.empty() && store.count % 16 == 0 &&
                            store.bytes() + store.count <= (Cache::max_mib << 20), "Invalid split table");
                CUDA(cudaHostAlloc(&registration.extra, store.count, cudaHostAllocPortable | cudaHostAllocMapped));
                auto start = Clock::now();
                size_t save = begin;
                constexpr unsigned tile = 65536;
                auto *plain = reinterpret_cast<FlatRows *>(take(tile * sizeof(Row)));
                auto *split = reinterpret_cast<uint32_t *>(take(tile * packed_stride));
                auto *flags = reinterpret_cast<Bytes *>(take(tile));
                auto *scratch = reinterpret_cast<ushort4 *>(take(tile * sizeof(Row)));
                auto *stats = reinterpret_cast<unsigned *>(take(2 * sizeof(unsigned)));
                CUDA(cudaMemset(stats, 0, 2 * sizeof(unsigned)));
                for (size_t i = 0; i < store.count; i += tile) {
                    unsigned n = std::min<size_t>(store.count - i, tile);
                    auto *old = d.mapped + i * 44;
                    expand_pack<FlatRows, false, false><<<n / 8, 256>>>(d, old, plain, nullptr);
                    CUDA(cudaMemset(stats, 0, sizeof(unsigned)));
                    auto *ref = reinterpret_cast<const ushort4 *>(plain);
                    encode_rows<true><<<n / 8, 256>>>(ref, split, flags, scratch, stats);
                    check_conversion<<<n / 8, 256>>>(old, ref, split, flags,
                                                      reinterpret_cast<const ushort4 *>(d.raw), stats + 1);
                    CUDA(cudaGetLastError());
                    CUDA(cudaMemcpy(store.packed.get() + i, split, n * packed_stride, cudaMemcpyDeviceToHost));
                    CUDA(cudaMemcpy(registration.extra + i, flags, n, cudaMemcpyDeviceToHost));
                }
                unsigned errors = 0;
                CUDA(cudaMemcpy(&errors, stats + 1, sizeof(errors), cudaMemcpyDeviceToHost));
                require(!errors, "Parallel conversion changed BF16 values");
                std::cout << "converted " << store.count << " " << store.bytes() + store.count << " "
                          << elapsed(start) << std::endl;
                begin = save;
            }
            void *side = nullptr;
            CUDA(cudaHostGetDevicePointer(&side, registration.extra, 0));
            d.extra = static_cast<const Bytes *>(side);
            if (pack_mode >= 5) {
                // Reserve the same grouping scratch in both cache modes.
                auto *table_ptr = reinterpret_cast<unsigned *>(take(buckets * sizeof(unsigned)));
                auto *owner = reinterpret_cast<unsigned *>(take(8192 * sizeof(unsigned)));
                if (pack_mode == 6) {
                    d.table = table_ptr;
                    d.owner = owner;
                }
                d.counts = reinterpret_cast<unsigned long long *>(take(3 * sizeof(unsigned long long)));
                CUDA(cudaMemset(d.counts, 0, 3 * sizeof(unsigned long long)));
                d.slots = ((end - begin) / (packed_stride + 4)) & ~size_t(63);
                require(d.slots, "No packed cache space");
                d.tags = reinterpret_cast<unsigned *>(take(d.slots * 4));
                d.data = reinterpret_cast<unsigned *>(take(d.slots * packed_stride));
                CUDA(cudaMemset(d.tags, 0xff, d.slots * 4));
            }
        } else if (pack_mode == 3) {
            d.counts = reinterpret_cast<unsigned long long *>(take(2 * sizeof(unsigned long long)));
            CUDA(cudaMemset(d.counts, 0, 2 * sizeof(unsigned long long)));
            d.slots = ((end - begin) / (sizeof(Row) + 4)) & ~size_t(63);
            require(d.slots, "No hot row space");
            d.tags = reinterpret_cast<unsigned *>(take(d.slots * 4));
            d.expanded = reinterpret_cast<ushort4 *>(take(d.slots * sizeof(Row)));
            CUDA(cudaMemset(d.tags, 0xff, d.slots * 4));
        }
        CUDA(cudaStreamSynchronize(nullptr));
    }
    CUDA(cudaSetDevice(0));
}
void report_pack() {
    unsigned long long hits = 0, misses = 0, slots = 0, reused = 0;
    for (auto &r : ranks) {
        auto &d = r.pack;
        if (!d.slots)
            continue;
        unsigned long long counts[3]{};
        CUDA(cudaSetDevice(r.id));
        CUDA(cudaMemcpy(counts, d.counts, (d.extra ? 3 : 2) * sizeof(*counts), cudaMemcpyDeviceToHost));
        hits += counts[0];
        misses += counts[1];
        slots += d.slots;
        reused += counts[2];
    }
    CUDA(cudaSetDevice(0));
    if (pack_mode >= 4)
        std::cout << "reused " << pack_mode << " " << reused << std::endl;
    std::cout << "cache " << pack_mode << " " << slots << " " << hits << " " << misses << std::endl;
}
void check_pack() {
    // Check the exact bytes written into both GPU workspaces, including
    // literal exponents, raw exceptions, repeated IDs and conflicting tags.
    constexpr int n = chunk_rows;
    const auto &store = *table.compressed_store();
    std::mt19937 rng(8729);
    std::array<Step, n> steps{};
    std::vector<Embedding> expected(n), actual(n);
    std::vector<unsigned char> contiguous(n * 16 * packed_stride);
    unsigned exceptions = 0;
    if (!pack_mode)
        reference_rows.resize(64 * n);
    for (int batch = 0; batch < 64; ++batch) {
        for (int i = 0; i < n; ++i) {
            auto &s = steps[i];
            if (batch % 2 == 0) {
                s.token = i < 4 ? 510 : rng() % vocab;
                s.previous = i < 4 || !(batch % 6) ? eos : int(rng() % vocab);
                s.older = rng() % vocab;
            }
            if (pack_mode >= 4) {
                expected[i] = reference_rows.at(batch * n + i);
                exceptions = reference_exceptions;
                continue;
            }
            auto ids = table.hash(s.token, s.previous, s.older);
            for (int h = 0; h < 16; ++h) {
                auto &p = store.packed[ids[h]];
                exceptions += p[0] == 255 && p[1] == 255;
                store.get(ids[h], expected[i][h]);
                std::memcpy(contiguous.data() + (i * 16 + h) * packed_stride, p.data(), packed_stride);
            }
        }
        if (!pack_mode) {
            std::copy_n(expected.begin(), n, reference_rows.begin() + batch * n);
            reference_exceptions = exceptions;
        }
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            CUDA(cudaMemcpy2D(&r.w->step, sizeof(Workspace), steps.data(), sizeof(Step),
                              sizeof(Step), n, cudaMemcpyHostToDevice));
            CUDA(cudaMemset2D(r.w->ple, sizeof(Workspace), 0xa5, sizeof(Embedding), n));
            if (pack_mode == 1)
                CUDA(cudaMemcpy(r.pack.transfer, contiguous.data(), contiguous.size(), cudaMemcpyHostToDevice));
            CUDA(cudaStreamSynchronize(nullptr));
        }
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            if (pack_mode)
                launch_pack(r.pack, r.pack.transfer, r.w, ranks[1 - r.id].w, n, r.stream);
            else
                CUDA(cudaMemcpy2DAsync(r.w->ple, sizeof(Workspace), expected.data(), sizeof(Embedding),
                                       sizeof(Embedding), n, cudaMemcpyHostToDevice, r.stream));
        }
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            CUDA(cudaStreamSynchronize(r.stream));
        }
        for (auto &r : ranks) {
            CUDA(cudaSetDevice(r.id));
            CUDA(cudaMemcpy2D(actual.data(), sizeof(Embedding), r.w->ple, sizeof(Workspace),
                              sizeof(Embedding), n, cudaMemcpyDeviceToHost));
            require(actual == expected, "Expanded GPU rows differ");
        }
    }
    require(!store.overflow || exceptions, "Missing exception coverage");
    CUDA(cudaSetDevice(0));
    std::cout << "rows " << pack_mode << " " << 64 * n * 16 << " " << exceptions << std::endl;
}
