// Included by resident.cuh. All writes to the host row cache stay on the scheduler thread.
// A full chunk contains 512 independently addressed BF16 rows of 256 bytes each.
constexpr int parts = chunk_rows * 16;
struct alignas(16) Transfer {
    int refs[parts], dest[parts];
    Row data[parts];
};
// Verify the advertised maximum against the actual short/long KV strides.
// Prefetch::configure also checks the allocation on each device at runtime.
static_assert((11ull * (long_limit * (512 * sizeof(E5) + 32 * sizeof(B)) - limit * 544 * sizeof(B)) -
               8 * 2 * chunk_rows * sizeof(Embedding) - sizeof(Transfer)) /
                  (1u << 20) ==
              hot_limit_mib);
static_assert(sizeof(Row) == 16 * sizeof(uint4) && offsetof(Workspace, ple) % 16 == 0);
// The automatic NVLink path assembles both windows on one stream. Only
// the immutable windows are captured. Extra storage can move between calls.
struct RowStorage {
    uint4 *base, *peer, *extra, *peer_extra;
    int rows, extra_rows;
    __device__ uint4 &operator[](int offset) const {
        int n = rows * 16;
        if (offset < n)
            return base[offset];
        if (offset < 2 * n)
            return peer[offset - n];
        offset -= 2 * n;
        return offset < extra_rows * 16 ? extra[offset] : peer_extra[offset - extra_rows * 16];
    }
};
template <class Storage>
__global__ void promote_rows(const Transfer *plan, Storage hot, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = i / 16;
    if (k >= count)
        return;
    int d = plan->dest[k];
    if (d >= 0)
        hot[d * 16 + i % 16] = reinterpret_cast<const uint4 *>(plan->data)[i];
}
__global__ void prepare_window(const Transfer *plan, const uint4 *hot, uint4 *window, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = plan->refs[i / 16];
    window[blockIdx.x * stride + threadIdx.x] =
        k >= 0 ? hot[k * 16 + (i % 16)]
               : reinterpret_cast<const uint4 *>(plan->data)[(-1 - k) * 16 + i % 16];
}
// Each rank publishes a disjoint subset of rows to both immutable windows.
// A negative reference denotes a transient host row. INT_MIN belongs to
// the other rank. The two streams join before either graph consumes a window.
template <class Storage>
__global__ void scatter_window(const Transfer *plan, Storage hot, uint4 *local, uint4 *peer,
                               int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = plan->refs[i / 16];
    if (k == INT_MIN)
        return;
    uint4 v = k >= 0 ? hot[k * 16 + i % 16]
                     : reinterpret_cast<const uint4 *>(plan->data)[(-1 - k) * 16 + i % 16];
    int dst = blockIdx.x * stride + threadIdx.x;
    local[dst] = v;
    peer[dst] = v;
}

struct Prefetch {
    struct Tag {
        uint32_t id = UINT32_MAX, epoch = 0;
    };
    struct Location {
        int pos = -1, bank = 0;
    };
    struct Device {
        cudaStream_t stream{};
        Transfer *plan = nullptr;
        uint4 *hot = nullptr;
        uint4 *extra = nullptr;
        bool display = true;
        const uint32_t *mapped = nullptr;
        DeviceRows::Counts last{};
    } dev[2];
    Rank *ranks;
    HotStats &stats;
    std::vector<Tag> tags;
    bool shard = false;
    HotDirectory promoted;
    Clock::time_point next_growth{};
    static constexpr size_t rows_per_mib = (1u << 20) / sizeof(Row);
    // The sharded mode uses two 32-bit row IDs in place of one mirrored
    // tag and epoch. Slots are write-once until the KV layout changes.
    static constexpr unsigned ways = 8;
    std::vector<uint32_t> directory;
    uint32_t epoch = 0;
    Location ready[8];
    Transfer *host = nullptr;
    Engrams *mapped_table = nullptr;
    bool use_mapping = true;
    Prefetch(Rank *ranks, HotStats &stats) : ranks(ranks), stats(stats) {}
    ~Prefetch() {
        for (int i = 0; i < 2; i++)
            if (dev[i].stream || dev[i].extra) {
                cudaSetDevice(i);
                if (dev[i].stream) {
                    cudaStreamSynchronize(dev[i].stream);
                    cudaStreamDestroy(dev[i].stream);
                }
                if (dev[i].extra)
                    cudaFree(dev[i].extra);
            }
        if (host)
            cudaFreeHost(host);
        if (mapped_table) {
            cudaSetDevice(0);
            cudaHostUnregister(const_cast<PackedRow *>(mapped_table->dense_fp8()));
        }
    }
    void map(Engrams &table) {
        auto *ptr = const_cast<PackedRow *>(table.dense_fp8());
        if (!ptr)
            return;
        CUDA(cudaSetDevice(0));
        auto status = cudaHostRegister(ptr, Cache::domain * sizeof(PackedRow),
                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (status != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        for (int i = 0; i < 2; ++i) {
            CUDA(cudaSetDevice(i));
            void *base = nullptr;
            if (cudaHostGetDevicePointer(&base, ptr, 0) != cudaSuccess) {
                cudaGetLastError();
                CUDA(cudaSetDevice(0));
                CUDA(cudaHostUnregister(ptr));
                return;
            }
            dev[i].mapped = static_cast<const uint32_t *>(base);
        }
        mapped_table = &table;
    }
    // Called only at a quiescent point. Replays hold stable descriptor
    // addresses even when a rank releases its optional allocation.
    void publish() {
        auto &table = *mapped_table;
        unsigned base = packed_slots(stats.mib);
        unsigned split = base + packed_slots(stats.extra[0]);
        unsigned total = split + base + packed_slots(stats.extra[1]);
        for (int i = 0; i < 2; ++i) {
            CUDA(cudaSetDevice(i));
            auto &d = dev[i];
            DeviceRows v{};
            auto bank = [](uint4 *ptr, unsigned rows) -> DeviceRows::Bank {
                if (!rows)
                    return {};
                auto tags = reinterpret_cast<uint32_t *>(ptr);
                CUDA(cudaMemset(tags, 0xff, rows * sizeof(uint32_t)));
                return {tags, tags + rows, rows};
            };
            v.base = bank(d.hot, base);
            v.extra = bank(d.extra, packed_slots(stats.extra[i]));
            v.host = d.mapped;
            v.begin = i ? split : 0;
            v.end = i ? total : split;
            v.total = total;
            std::copy_n(table.hash.factors.begin(), 3, v.factor);
            std::copy_n(table.hash.sizes.begin(), 16, v.size);
            std::copy_n(table.hash.offsets.begin(), 16, v.offset);
            std::copy_n(table.fp8_decoder().values.begin(), 256, v.expand);
            static_assert(sizeof(v) <= sizeof(Transfer));
            auto &r = ranks[i];
            r.device_rows = reinterpret_cast<DeviceRows *>(d.plan);
            r.peer_work = ranks[1 - i].w;
            CUDA(cudaMemcpy(r.device_rows, &v, sizeof(v), cudaMemcpyHostToDevice));
            CUDA(cudaStreamSynchronize(nullptr));
            d.last = {};
        }
        stats.device_rows = total;
        stats.occupied = 0;
        CUDA(cudaSetDevice(0));
    }
    // Read counters at the existing memory polling interval, never as
    // a prerequisite for the next token.
    void collect() {
        if (!stats.device)
            return;
        size_t occupied = 0;
        for (int i = 0; i < 2; ++i) {
            CUDA(cudaSetDevice(i));
            DeviceRows::Counts now;
            CUDA(cudaMemcpy(&now, &ranks[i].device_rows->counts, sizeof(now), cudaMemcpyDeviceToHost));
            stats.hits += now.hits - dev[i].last.hits;
            stats.uploads += now.fills - dev[i].last.fills;
            mapped_table->cache.hits += now.fills - dev[i].last.fills;
            occupied += now.occupied;
            dev[i].last = now;
        }
        stats.occupied = occupied;
        CUDA(cudaSetDevice(0));
    }
    void release_extra(int i) {
        if (dev[i].extra) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaFree(dev[i].extra));
            dev[i].extra = nullptr;
            stats.extra[i] = 0;
        }
    }
    size_t total_rows() const {
        return (2 * stats.mib + stats.extra[0] + stats.extra[1]) * rows_per_mib;
    }
    // Run only between scheduler cycles, after vision allocation. Reclaim
    // on pressure even when busy. Grow only when idle, with a cooldown.
    void maintain(bool idle) {
        if (!stats.automatic || !stats.sharded)
            return;
        collect();
        if (stats.device && ranks[0].options.pool_only)
            return;
        bool grow = idle && Clock::now() >= next_growth;
        bool changed = false;
        if (grow)
            next_growth = Clock::now() + std::chrono::seconds(30);
        for (int i = 0; i < 2; ++i) {
            auto &d = dev[i];
            CUDA(cudaSetDevice(i));
            size_t free, total;
            CUDA(cudaMemGetInfo(&free, &total));
            if (d.extra) {
                if ((free >> 20) < hot_reserve(d.display)) {
                    release_extra(i);
                    changed = true;
                    next_growth = Clock::now() + std::chrono::seconds(30);
                }
                continue;
            }
            if (!grow)
                continue;
            size_t mib = hot_extra_budget(free >> 20, d.display);
            if (!mib)
                continue;
            auto result = cudaMalloc(&d.extra, mib << 20);
            if (result == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                d.extra = nullptr;
                continue;
            }
            CUDA(result);
            stats.extra[i] = mib;
            CUDA(cudaMemGetInfo(&free, &total));
            if ((free >> 20) < hot_reserve(d.display))
                release_extra(i);
            else
                changed = true;
        }
        if (changed && stats.device) {
            publish();
        } else if (changed) {
            try {
                promoted.reset(total_rows());
            } catch (const std::bad_alloc &) {
                for (int i = 0; i < 2; ++i)
                    release_extra(i);
                promoted.reset(total_rows());
            }
            stats.occupied = 0;
        }
        CUDA(cudaSetDevice(0));
    }
    void configure(int mib, int slots) {
        for (auto &x : ready)
            x = {};
        for (int i = 0; i < 2; i++) {
            release_extra(i);
            ranks[i].windows = nullptr;
            ranks[i].device_rows = nullptr;
        }
        promoted.reset(0);
        stats.mib = stats.occupied = 0;
        stats.sharded = false;
        stats.device = false;
        stats.device_rows = 0;
        directory.clear();
        tags.clear();
        if (!mib)
            return;
        size_t bytes = size_t(mib) << 20;
        size_t windows = slots * 2 * chunk_rows * sizeof(Embedding);
        for (int i = 0; i < 2; i++) {
            auto &r = ranks[i];
            if (r.pool_allocated < r.pool_bytes() + windows + sizeof(Transfer) + bytes)
                return;
        }
        if (mapped_table && use_mapping) {
            for (int i = 0; i < 2; ++i) {
                auto &r = ranks[i];
                auto tail = reinterpret_cast<char *>(r.pool) + r.pool_bytes();
                dev[i].plan = reinterpret_cast<Transfer *>(tail);
                dev[i].hot = reinterpret_cast<uint4 *>(tail + sizeof(Transfer));
            }
            stats.device = stats.sharded = true;
            stats.mib = mib;
            publish();
            return;
        }
        if (!host) {
            CUDA(cudaSetDevice(0));
            auto result =
                cudaHostAlloc(&host, (shard ? 2 : 1) * sizeof(Transfer), cudaHostAllocPortable);
            if (result == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                return;
            }
            CUDA(result);
        }
        try {
            if (shard && stats.automatic)
                promoted.reset(2 * bytes / sizeof(Row));
            else if (shard)
                directory.assign(2 * bytes / sizeof(Row), UINT32_MAX);
            else
                tags.resize(bytes / sizeof(Row));
        } catch (const std::bad_alloc &) {
            return;
        }
        for (int i = 0; i < 2; i++) {
            auto &r = ranks[i];
            auto &d = dev[i];
            CUDA(cudaSetDevice(i));
            if (!d.stream)
                CUDA(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
            char *tail = reinterpret_cast<char *>(r.pool) + r.pool_bytes();
            r.shard_windows = shard;
            r.windows = reinterpret_cast<uint4 *>(tail);
            d.plan = reinterpret_cast<Transfer *>(tail + windows);
            d.hot = reinterpret_cast<uint4 *>(tail + windows + sizeof(Transfer));
        }
        stats.sharded = shard;
        stats.mib = mib;
    }
    // The RAM cache indexes by row ID modulo its set count. Use the high
    // bits of a mixed ID so rows spilling from a full GPU set do not
    // all compete for the same RAM set. Try the opposite card once.
    // A secondary entry exists only if its primary set is still full.
    struct Bucket {
        unsigned rank;
        int slot;
        uint32_t *tag;
    };
    Bucket find_row(uint32_t id) {
        const unsigned sets = directory.size() / ways;
        unsigned set = (uint64_t(id * 0x9e3779b9u) * sets) >> 32;
        unsigned rank = set & 1;
        for (int probe = 0; probe < 2; ++probe) {
            auto first = directory.data() + set * ways;
            for (unsigned j = 0; j < ways; ++j)
                if (first[j] == id || first[j] == UINT32_MAX)
                    return {set & 1, int((set / 2) * ways + j), first + j};
            unsigned alt = (uint64_t(id * 0x85ebca6bu) * (sets / 2)) >> 32;
            set = 2 * alt + (1 - rank);
        }
        return {rank, -1, nullptr};
    }
    // Fixed sharding keeps exclusive entries. Automatic mode also promotes
    // RAM hits and replaces older rows, leaving the host LRU independent.
    void scatter(Engrams &table, std::span<const Input> rows, int window, uint4 **direct = nullptr) {
        const int n = int(rows.size());
        std::array<uint32_t, parts> ids;
        std::array<bool, parts> admit{};
        std::array<int, parts> order[2];
        int count[2]{};
        auto previous = stats.occupied;
        if (stats.automatic)
            promoted.begin();
        try {
            for (int i = 0; i < n; i++) {
                auto &x = rows[i];
                auto t = x.pos;
                auto group = table.hash(x.ids[t], t ? x.ids[t - 1] : eos, t > 1 ? x.ids[t - 2] : eos);
                for (int h = 0; h < 16; h++) {
                    int idx = i * 16 + h;
                    uint32_t id = group[h];
                    if (stats.automatic) {
                        auto [slot, hit] = promoted.lookup(id);
                        ids[idx] = hit ? UINT32_MAX : id;
                        host->refs[idx] = slot;
                        if (!hit) {
                            int k = count[0]++;
                            order[0][k] = idx;
                            host->dest[k] = slot;
                            if (slot < 0)
                                host->refs[idx] = -1 - k;
                        }
                        continue;
                    }
                    auto [rank, slot, tag] = find_row(id);
                    auto &plan = host[rank];
                    host[1 - rank].refs[idx] = INT_MIN;
                    if (tag && *tag == id) {
                        ids[idx] = UINT32_MAX;
                        plan.refs[idx] = slot;
                        continue;
                    }
                    ids[idx] = id;
                    int k = count[rank]++;
                    order[rank][k] = idx;
                    if (tag && !table.cache.contains(id)) {
                        *tag = id;
                        ++stats.occupied;
                        admit[idx] = true;
                        plan.dest[k] = plan.refs[idx] = slot;
                    } else {
                        plan.dest[k] = -1;
                        plan.refs[idx] = -1 - k;
                    }
                }
            }
            if (count[0] + count[1]) {
                std::array<Embedding, chunk_rows> data;
                table.fetch_many(nullptr, 0, n, data.data(), ids.data(), admit.data());
                for (int r = 0; r < 2; r++)
                    for (int k = 0; k < count[r]; k++) {
                        int idx = order[r][k];
                        host[r].data[k] = data[idx / 16][idx % 16];
                    }
            }
            int base = window * chunk_rows * 256;
            int streams = stats.automatic ? 1 : 2;
            for (int r = 0; r < streams; r++) {
                CUDA(cudaSetDevice(r));
                auto &d = dev[r];
                CUDA(cudaMemcpyAsync(d.plan, host + r,
                                     offsetof(Transfer, data) + count[r] * sizeof(Row),
                                     cudaMemcpyHostToDevice, d.stream));
                auto dest = [&](int i) { return direct ? direct[i] : ranks[i].windows + base; };
                auto launch = [&](auto storage) {
                    if (count[r])
                        promote_rows<<<(count[r] + 15) / 16, 256, 0, d.stream>>>(d.plan, storage, count[r]);
                    scatter_window<<<n, 256, 0, d.stream>>>(d.plan, storage, dest(r), dest(1 - r),
                                                            direct ? sizeof(tensor::Workspace) / 16 : 256);
                };
                if (stats.automatic)
                    launch(RowStorage{d.hot, dev[1].hot, d.extra, dev[1].extra,
                                      int(stats.mib * rows_per_mib), int(stats.extra[0] * rows_per_mib)});
                else
                    launch(d.hot);
                CUDA(cudaGetLastError());
            }
            for (int r = streams - 1; r >= 0; r--) {
                CUDA(cudaSetDevice(r));
                CUDA(cudaStreamSynchronize(dev[r].stream));
            }
        } catch (...) {
            // A failed read or transfer must never expose a tentative tag.
            for (int r = 1; r >= 0; r--) {
                cudaSetDevice(r);
                cudaStreamSynchronize(dev[r].stream);
            }
            if (stats.automatic) {
                promoted.reset(total_rows());
                stats.occupied = 0;
            } else if (stats.occupied != previous) {
                std::fill(directory.begin(), directory.end(), UINT32_MAX);
                stats.occupied = 0;
            }
            throw;
        }
        if (stats.automatic)
            stats.occupied = promoted.occupied;
        stats.hits += n * 16 - count[0] - count[1];
        stats.uploads += count[0] + count[1];
    }
    // Materialize the next window before publishing it. The graph only reads the
    // completed window, so other slots may freely evict its original hot rows.
    void fill(Engrams &table, const Input &input, int pos, bool ahead, uint4 **direct = nullptr) {
        auto &loc = ready[input.slot];
        int bank = 1 - loc.bank;
        if (stats.sharded) {
            std::array<Input, chunk_rows> rows;
            for (int i = 0; i < chunk_rows; i++) {
                rows[i] = input;
                rows[i].pos = pos + i;
            }
            scatter(table, rows, input.slot * 2 + bank, direct);
            if (!direct)
                loc = {pos, bank};
            stats.chunks++;
            stats.overlapped += ahead;
            return;
        }
        if (!++epoch) {
            std::fill(tags.begin(), tags.end(), Tag{});
            epoch = 1;
        }
        std::array<uint32_t, parts> missing;
        std::array<int, parts> order;
        int count = 0;
        auto ids = input.ids;
        for (int i = 0; i < chunk_rows; i++) {
            int t = pos + i;
            auto group = table.hash(ids[t], t ? ids[t - 1] : eos, t >= 2 ? ids[t - 2] : eos);
            for (int h = 0; h < 16; h++) {
                int idx = 16 * i + h;
                uint32_t id = group[h];
                int bucket = int(id % tags.size());
                auto &tag = tags[bucket];
                if (tag.id == id) {
                    tag.epoch = epoch;
                    missing[idx] = UINT32_MAX;
                    host->refs[idx] = bucket;
                    continue;
                }
                missing[idx] = id;
                order[count] = idx;
                // No alias may replace an earlier hit or fill in this transfer.
                if (tag.epoch != epoch) {
                    tag = {id, epoch};
                    host->refs[idx] = host->dest[count] = bucket;
                } else {
                    host->dest[count] = -1;
                    host->refs[idx] = -1 - count;
                }
                count++;
            }
        }
        if (count) {
            std::array<Embedding, chunk_rows> data;
            table.fetch_many(ids, pos, chunk_rows, data.data(), missing.data());
            for (int i = 0; i < count; i++)
                host->data[i] = data[order[i] / 16][order[i] % 16];
        }
        for (int i = 0; i < 2; i++) {
            auto &d = dev[i];
            CUDA(cudaSetDevice(i));
            CUDA(cudaMemcpyAsync(d.plan, host, offsetof(Transfer, data) + count * sizeof(Row),
                                 cudaMemcpyHostToDevice, d.stream));
            if (count)
                promote_rows<<<(count + 15) / 16, 256, 0, d.stream>>>(d.plan, d.hot, count);
            prepare_window<<<parts / 16, 256, 0, d.stream>>>(
                d.plan, d.hot,
                direct ? direct[i] : ranks[i].windows + (input.slot * 2 + bank) * chunk_rows * 256,
                direct ? sizeof(tensor::Workspace) / 16 : 256);
        }
        for (int i = 1; i >= 0; i--) {
            CUDA(cudaSetDevice(i));
            CUDA(cudaStreamSynchronize(dev[i].stream));
        }
        if (!direct)
            loc = {pos, bank};
        stats.chunks++;
        stats.overlapped += ahead;
        stats.hits += parts - count;
        stats.uploads += count;
    }
};
