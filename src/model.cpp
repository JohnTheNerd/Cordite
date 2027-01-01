#include "model.hpp"
#include "engram_io.hpp"
#include "engram_pack.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#ifdef _WIN32
#include "automatic.hpp"
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace cordite {
using json = nlohmann::json;
static_assert(std::endian::native == std::endian::little);
File::File(const std::string &path) {
#ifdef _WIN32
    auto handle = CreateFileW(std::filesystem::path(path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_OVERLAPPED,
                              nullptr);
    BY_HANDLE_FILE_INFORMATION info{};
    LARGE_INTEGER size{};
    if (handle == INVALID_HANDLE_VALUE || GetFileType(handle) != FILE_TYPE_DISK ||
        !GetFileInformationByHandle(handle, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
        !GetFileSizeEx(handle, &size) || size.QuadPart < 8) {
        if (handle != INVALID_HANDLE_VALUE)
            CloseHandle(handle);
        throw std::runtime_error("Missing or invalid checkpoint file");
    }
    fd = reinterpret_cast<uintptr_t>(handle);
    length = size.QuadPart;
#else
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    struct stat s{};
    if (fd < 0 || fstat(fd, &s) || !S_ISREG(s.st_mode) || s.st_size < 8) {
        if (fd >= 0)
            close(fd);
        throw std::runtime_error("Missing or invalid checkpoint file");
    }
    length = s.st_size;
#endif
}
File::~File() {
#ifdef _WIN32
    CloseHandle(reinterpret_cast<HANDLE>(fd));
#else
    close(fd);
#endif
}
void File::read(uint64_t offset, void *dst, size_t bytes) const {
    require(offset <= length && bytes <= length - offset, "Read past end of shard");
    while (bytes) {
#ifdef _WIN32
        struct Event {
            HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ~Event() { if (handle) CloseHandle(handle); }
        };
        thread_local Event event;
        require(event.handle != nullptr, "Cannot create read event");
        OVERLAPPED op{};
        op.Offset = DWORD(offset);
        op.OffsetHigh = DWORD(offset >> 32);
        op.hEvent = event.handle;
        auto handle = reinterpret_cast<HANDLE>(fd);
        DWORD n = 0;
        if (!ReadFile(handle, dst, DWORD(std::min<size_t>(bytes, 8 << 20)), &n, &op))
            require(GetLastError() == ERROR_IO_PENDING && GetOverlappedResult(handle, &op, &n, TRUE),
                    "Checkpoint read failed");
#else
        ssize_t n = pread(fd, dst, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
#endif
        require(n > 0, "Short checkpoint read");
        offset += n;
        dst = static_cast<char *>(dst) + n;
        bytes -= n;
    }
}
// Hub snapshots link each shard to a content-addressed blob. Keep the
// no-follow open and allow only a direct link into this repository's blobs.
static std::string shard_path(const std::string &dir, const std::string &name) {
    namespace fs = std::filesystem;
    auto path = fs::path(dir) / name;
    if (!fs::is_symlink(path))
        return path.string();
    auto snapshot = fs::canonical(dir);
    auto snapshots = snapshot.parent_path();
    auto blobs = snapshots.parent_path() / "blobs";
    auto target = (snapshot / fs::read_symlink(path)).lexically_normal();
    auto hash = target.filename().string();
    auto revision = snapshot.filename().string();
    require(snapshots.filename() == "snapshots" && revision.size() == 40 &&
                revision.find_first_not_of("0123456789abcdef") == std::string::npos &&
                hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") == std::string::npos &&
                target.parent_path() == blobs && fs::canonical(blobs) == blobs,
            "Invalid checkpoint shard link");
    return target.string();
}
Catalog::Catalog(const std::string &dir) {
    json cfg = json::parse(std::ifstream(dir + "/config.json")).at("text_config");
    require(cfg.at("output_gate_type") == "sigmoid" && cfg.at("hidden_act") == "silu" &&
                cfg.at("model_type") == "qwen4_moe_text" && cfg.at("num_hidden_layers") == 40 &&
                cfg.at("hidden_size") == 2048 && cfg.at("vocab_size") == vocab &&
                cfg.at("num_experts_per_tok") == 8 && cfg.at("num_experts") == 256 &&
                cfg.at("ple_layer_ids") == json::array({2}) && cfg.at("eos_token_id") == eos &&
                cfg.at("indexer_budget") == 2048 && cfg.at("indexer_compress_ratio") == 4 &&
                cfg.at("indexer_n_heads") == 4 && cfg.at("indexer_head_dim") == 128 &&
                cfg.at("indexer_kv_heads") == 1 && cfg.at("full_attention_interval") == 4 &&
                cfg.at("rms_norm_eps") == 1e-6 &&
                cfg.at("rope_parameters").at("rope_theta") == 10000000 &&
                cfg.at("partial_rotary_factor") == 0.25 && cfg.at("hc_count") == 4 &&
                cfg.at("linear_num_key_heads") == 16 && cfg.at("linear_num_value_heads") == 32 &&
                cfg.at("head_dim") == 256 && cfg.at("num_attention_heads") == 16 &&
                cfg.at("num_key_value_heads") == 2,
            "Unsupported model configuration");
    json index = json::parse(std::ifstream(dir + "/model.safetensors.index.json")).at("weight_map");
    std::set<std::string> files;
    for (auto &name : index)
        files.insert(name.get<std::string>());
    const std::map<std::string, int> widths{
        {"BF16", 2}, {"I32", 4}, {"I64", 8}, {"F8_E4M3", 1}, {"F32", 4}};
    for (const auto &name : files) {
        require(name.ends_with(".safetensors") && name.find_first_of("/\\:") == name.npos &&
                    name.find('\0') == name.npos,
                "Invalid shard name");
        auto file = std::make_shared<File>(shard_path(dir, name));
        uint64_t h;
        file->read(0, &h, 8);
        require(h && h <= 16 * 1024 * 1024 && h <= file->length - 8, "Invalid header size");
        std::string raw(h, ' ');
        file->read(8, raw.data(), h);
        json meta = json::parse(raw);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (const auto &[key, v] : meta.items()) {
            if (key == "__metadata__")
                continue;
            require(index.at(key) == name, "Shard index mismatch");
            auto offsets = v.at("data_offsets").get<Shape>();
            auto shape = v.at("shape").get<Shape>();
            auto dtype = v.at("dtype").get<std::string>();
            uint64_t n = widths.at(dtype);
            for (auto d : shape) {
                require(d && d <= file->length / n, "Invalid tensor dimensions");
                n *= d;
            }
            require(offsets.size() == 2 && offsets[1] <= file->length - h - 8 &&
                        offsets[0] <= offsets[1] && offsets[1] - offsets[0] == n,
                    "Invalid tensor extent");
            ranges.emplace_back(offsets[0], offsets[1]);
            require(tensors.emplace(key, Tensor{file, shape, dtype, 8 + h + offsets[0], n}).second,
                    "Duplicate tensor");
        }
        std::sort(ranges.begin(), ranges.end());
        uint64_t end = 0;
        for (auto [a, b] : ranges) {
            require(a == end, "Non-contiguous checkpoint payload");
            end = b;
        }
        require(end == file->length - h - 8, "Unexpected trailing data");
    }
    require(index.size() == tensors.size(), "Incomplete checkpoint");
}
const Tensor &Catalog::get(const std::string &key, const std::string &type, Shape shape) const {
    auto it = tensors.find(key);
    require(it != tensors.end() && it->second.dtype == type && it->second.shape == shape,
            "Missing or incompatible tensor " + key);
    return it->second;
}
static const std::string base = "model.language_model.";
Model::Model(const Catalog &c, bool draft) : mtp(draft) {
    auto add = [&](std::string key, Shape shape, size_t stripes = 0, std::string type = "BF16") {
        auto &t =
            c.get(key == "lm_head.weight" || key.starts_with("mtp.") ? key : base + key, type, shape);
        require(!stripes || t.bytes % (2 * stripes) == 0, "Misaligned TP split");
        weights.push_back({key, t, stripes ? t.bytes / stripes : 0});
        rank_bytes += weights.back().device_bytes();
    };
    add("embed_tokens.weight", {vocab, 2048});
    add("lm_head.weight", {vocab, 2048}, 1);
    auto hc = [&](std::string p, bool last = false) {
        add(p + "hc_norm.weight", {8192});
        add(p + "input_mix_weight_down.weight", {256, 8192});
        add(p + "input_mix_weight_up.weight", {8192, 256});
        if (!last)
            add(p + "block_inject_weight.weight", {4, 8192});
    };
    hc("hyper_connection_mixer.", true);
    for (int i = 0; i < 40; ++i) {
        auto p = "layers." + std::to_string(i) + ".";
        hc(p + "attn_hyper_connection.");
        hc(p + "mlp_hyper_connection.");
        if (i == 1) {
            add(p + "ple.key_proj.weight", {8192, 2048});
            add(p + "ple.value_proj.weight", {2048, 2048});
            for (auto n : {"norm_conv", "norm_key", "norm_query"})
                add(p + "ple." + n + ".weight", {8192});
            add(p + "ple.conv1d.weight", {8192, 1, 4});
        }
        if (i % 4 == 3) {
            auto a = p + "self_attn.";
            add(a + "q_proj.weight", {8192, 2048}, 1);
            add(a + "indexer.index_qk_proj.weight", {640, 2048});
            add(a + "indexer.q_layernorm.weight", {128});
            add(a + "indexer.k_layernorm.weight", {128});
            for (auto n : {"k", "v"})
                add(a + n + "_proj.weight", {512, 2048}, 1);
            for (auto n : {"q", "k"})
                add(a + n + "_norm.weight", {256});
            add(a + "o_proj.weight", {2048, 4096}, 1);
        } else {
            auto a = p + "linear_attn.";
            add(a + "in_proj_qkv.weight", {8192, 2048}, 2);
            add(a + "in_proj_z.weight", {4096, 2048}, 1);
            for (auto n : {"a", "b"})
                add(a + "in_proj_" + n + ".weight", {32, 2048}, 1);
            add(a + "A_log", {32}, 1);
            add(a + "dt_bias", {32}, 1);
            add(a + "conv1d.weight", {8192, 1, 4}, 2);
            add(a + "norm.weight", {128});
            add(a + "out_proj.weight", {2048, 4096}, 1);
        }
        auto m = p + "mlp.";
        add(m + "gate.weight", {256, 2048});
        add(m + "shared_expert_gate.weight", {1, 2048});
        for (auto n : {"up", "gate"})
            add(m + "shared_expert." + n + "_proj.weight", {512, 2048});
        add(m + "shared_expert.down_proj.weight", {2048, 512});
        for (bool down : {false, true}) {
            auto k = m + "experts." + (down ? "down" : "gate_up") + "_proj";
            uint64_t n = down ? 2048 : 1024, d = down ? 512 : 2048;
            auto w = c.tensors.at(base + k + "_packed").shape.at(2);
            auto groups = c.tensors.at(base + k + "_scale").shape.at(2);
            auto bits = w * 32 / d;
            require((bits == 4 || bits == 5) && (groups == d / 128 || (bits == 4 && groups == d / 64)),
                    "Unsupported packed weight format");
            Format fmt{int(bits), int(d / groups)};
            if (down)
                require(formats[i].bits == fmt.bits && formats[i].group == fmt.group,
                        "Mixed layer format");
            formats[i] = fmt;
            // Each rank owns matching gate and up rows and the corresponding down columns.
            add(k + "_packed", {256, n, d * bits / 32}, down ? 256 * n : 512, "I32");
            add(k + "_scale", {256, n, groups}, down ? 256 * n : 512);
            add(k + "_zero_point", {256, n * bits / 32, groups}, down ? 256 * n * bits / 32 : 512,
                "I32");
        }
    }
    if (mtp) {
        add("mtp.pre_fc_norm_embedding.weight", {2048});
        add("mtp.pre_fc_norm_hidden.weight", {8192});
        add("mtp.fc_hidden.weight", {2048, 2048});
        add("mtp.fc_embedding.weight", {2048, 2048});
        hc("mtp.hyper_connection_mixer.", true);
        const std::string p = "mtp.layers.0.";
        hc(p + "attn_hyper_connection.");
        hc(p + "mlp_hyper_connection.");
        add(p + "self_attn.q_proj.weight", {8192, 2048}, 1);
        add(p + "self_attn.indexer.index_qk_proj.weight", {640, 2048});
        add(p + "self_attn.indexer.q_layernorm.weight", {128});
        add(p + "self_attn.indexer.k_layernorm.weight", {128});
        add(p + "self_attn.o_proj.weight", {2048, 4096}, 1);
        for (auto n : {"k", "v"})
            add(p + "self_attn." + n + "_proj.weight", {512, 2048}, 1);
        for (auto n : {"q", "k"})
            add(p + "self_attn." + n + "_norm.weight", {256});
        add(p + "mlp.gate.weight", {256, 2048});
        add(p + "mlp.shared_expert_gate.weight", {1, 2048});
        for (auto n : {"up", "gate"})
            add(p + "mlp.shared_expert." + n + "_proj.weight", {512, 2048});
        add(p + "mlp.shared_expert.down_proj.weight", {2048, 512});
        add(p + "mlp.experts.gate_up_proj", {256, 1024, 2048}, 512);
        add(p + "mlp.experts.down_proj", {256, 2048, 512}, 256 * 2048);
    }
    std::sort(weights.begin(), weights.end(), [](auto &a, auto &b) {
        return std::pair(a.tensor.file->fd, a.tensor.offset) <
               std::pair(b.tensor.file->fd, b.tensor.offset);
    });
}
static Hash read_hash(const Catalog &c) {
    Hash h{};
    auto load = [&](std::string k, auto &v) {
        auto &t = c.get(base + "layers.1.ple.ple_embedding." + k, "I64", {v.size()});
        t.file->read(t.offset, v.data(), t.bytes);
    };
    load("layer_multipliers", h.factors);
    load("ngram_heads_offsets", h.offsets);
    load("ngram_heads_vocab_sizes", h.sizes);
    for (int i = 0; i < 16; i++)
        require(h.sizes[i] && h.sizes[i] <= 160003584 && h.offsets[i] <= 160003584 - h.sizes[i],
                "PLE hash outside table");
    return h;
}
std::array<uint32_t, 16> Hash::operator()(int x, int prev, int older) const {
    uint64_t pair = factors[0] * x ^ factors[1] * prev;
    uint64_t triple = pair ^ factors[2] * (prev == eos ? eos : older);
    std::array<uint32_t, 16> ids{};
    for (int i = 0; i < 16; i++) {
        int64_t m = sizes[i], r = std::bit_cast<int64_t>(i < 8 ? pair : triple) % m;
        ids[i] = offsets[i] + (r < 0 ? r + m : r);
    }
    return ids;
}
EngramDecoder::EngramDecoder(float scale) {
    require(std::isfinite(scale) && scale > 0, "Invalid FP8 engram scale");
    // E4M3FN has subnormals and a finite exponent-15 range up to 448.
    // The checkpoint scale is BF16, so the products fit exactly in FP32.
    for (unsigned i = 0; i < values.size(); ++i) {
        int e = (i >> 3) & 15, m = i & 7;
        if (e == 15 && m == 7) {
            values[i] = 0x7fc0;
            continue;
        }
        float magnitude = e ? std::ldexp(float(8 + m), e - 10) : std::ldexp(float(m), -9);
        float scaled = (i & 128 ? -magnitude : magnitude) * scale;
        uint32_t bits = std::bit_cast<uint32_t>(scaled);
        // Round once to BF16, nearest with ties to even.
        values[i] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
        require((values[i] & 0x7f80) != 0x7f80, "FP8 engram scale overflow");
    }
}
void EngramDecoder::expand(const PackedRow &src, Row &dst) const {
    bool invalid = false;
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = values[src[i]];
        invalid |= dst[i] == 0x7fc0;
    }
    if (invalid)
        throw std::runtime_error("Nonfinite FP8 engram");
}
size_t Cache::row_count(size_t mib, EngramFormat format) {
    require(mib > 0 && mib <= max_mib, "Invalid cache size in MiB");
    size_t stride = format == EngramFormat::fp8 ? sizeof(PackedRow) : sizeof(Row);
    static_assert(domain % 8 == 0);
    return std::min(domain, (mib << 20) / stride);
}
Cache::Cache(size_t mib, EngramFormat format, bool protect, bool compress) {
    require(!compress || (mib == max_mib && format == EngramFormat::bf16),
            "Lossless cache requires the full host budget and BF16");
    count = row_count(mib, format) / 8;
    bool compact = (domain - 1) / count < 31;
    size_t metadata = count * (compact ? sizeof(CacheSet<uint8_t>) : sizeof(CacheSet<uint32_t>));
    if (protect)
        metadata += count;
    if (mib > 1024) {
#ifdef _WIN32
        automatic::ensure_scope(0, nullptr);
        auto m = automatic::memory();
        size_t stride = format == EngramFormat::fp8 ? sizeof(PackedRow) : sizeof(Row);
        uint64_t charge = compress ? mib << 20 : capacity() * stride + metadata;
        require(m.guarded && m.maximum >= m.current + 2048 &&
                    charge <= uint64_t(m.maximum - m.current - 2048) << 20,
                "Cache exceeds guarded budget");
#else
        std::string line;
        std::getline(std::ifstream("/proc/self/cgroup"), line);
        auto path = "/sys/fs/cgroup" + line.substr(line.rfind(':') + 1);
        auto bound = [&](const char *k) {
            uint64_t n = 0;
            require(bool(std::ifstream(path + k) >> n), "Large caches require a bounded memory scope");
            return n;
        };
        constexpr uint64_t GiB = 1ull << 30;
        auto max = bound("/memory.max"), high = bound("/memory.high");
        // Reserve 2 GiB below the hard ceiling, 1 GiB before reclaim.
        size_t stride = format == EngramFormat::fp8 ? sizeof(PackedRow) : sizeof(Row);
        uint64_t total = bound("/memory.current") +
                         (compress ? mib << 20 : capacity() * stride + metadata);
        require(max <= 29 * GiB && high <= 28 * GiB && !bound("/memory.swap.max") &&
                    high <= max && total + 2 * GiB <= max && total + GiB <= high,
                "Cache exceeds guarded budget");
#endif
    }
    if (compress) {
        count = domain / 8;
        return;
    }
    if (protect)
        protected_ways.resize(count);
    if (compact)
        small.resize(count);
    else
        wide.resize(count);
    if (format == EngramFormat::fp8)
        packed.reset(new PackedRow[capacity()]);
    else
        rows.reset(new Row[capacity()]);
}
template <class T>
const T &Cache::access(T *data, uint32_t id, const std::function<void(T &)> &load) {
    if (!data)
        throw std::logic_error("Wrong engram cache format");
    if (id >= domain)
        throw std::out_of_range("Invalid engram row");
    auto index = id % count;
    uint32_t tag = id / count + 1;
    auto lookup = [&](auto &set) -> const T & {
        int slot = set.find(tag);
        if (slot < 0) {
            slot = set.victim(protected_ways.empty() ? 0 : protected_ways[index]);
            T tmp;
            load(tmp);
            data[slot * count + index] = tmp;
            ++misses;
        } else {
            ++hits;
            // A second reference promotes the row. Keep at most four
            // protected ways, so a scan cannot displace every frequent row.
            if (!protected_ways.empty()) {
                auto &mask = protected_ways[index];
                if (!(mask & (1u << slot))) {
                    if (std::popcount(unsigned(mask)) == 4)
                        mask &= ~(1u << set.victim(255u ^ mask));
                    mask |= 1u << slot;
                }
            }
        }
        set.touch(slot, tag);
        return data[slot * count + index];
    };
    return small.empty() ? lookup(wide[index]) : lookup(small[index]);
}
const Row &Cache::lookup(uint32_t id, const std::function<void(Row &)> &load) {
    return access(rows.get(), id, load);
}
const PackedRow &Cache::lookup(uint32_t id, const std::function<void(PackedRow &)> &load) {
    return access(packed.get(), id, load);
}
bool Cache::contains(uint32_t id) const {
    if (id >= domain)
        return false;
    if (!rows && !packed)
        return full;
    auto index = id % count;
    uint32_t tag = id / count + 1;
    return small.empty() ? wide[index].find(tag) >= 0 : small[index].find(tag) >= 0;
}

// Issue independent positional reads in parallel. Neither workers nor
// speculative lookups touch the cache. The caller commits in token order.
struct Engrams::Readers {
    struct Job {
        File *file;
        uint64_t offset;
        void *data;
        size_t bytes;
        std::exception_ptr error{};
    };
    std::array<Job, EngramReader::max_depth> jobs{};
    // Keep raw FP8 reads intact until every duplicate has committed.
    std::array<PackedRow, chunk_rows * 16> packed;
    std::atomic<int> next{0};
    int count = 0, active = 0;
    bool stopping = false;
    unsigned epoch = 0;
    std::mutex mutex;
    std::condition_variable ready, done;
    std::vector<std::thread> pool;

    void process() {
        for (int i = next.fetch_add(1); i < count; i = next.fetch_add(1)) {
            auto &j = jobs[i];
            try {
                j.file->read(j.offset, j.data, j.bytes);
            } catch (...) {
                j.error = std::current_exception();
            }
        }
    }
    void work() {
        unsigned seen = 0;
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || epoch != seen; });
            if (stopping)
                return;
            seen = epoch;
            lock.unlock();
            process();
            lock.lock();
            if (--active == 0)
                done.notify_one();
        }
    }
    void stop() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto &t : pool)
            t.join();
    }
    Readers() {
        try {
            int n = std::clamp(int(std::thread::hardware_concurrency()), 1, 12);
            pool.reserve(n - 1);
            for (int i = 1; i < n; i++)
                pool.emplace_back([this] { work(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Readers() { stop(); }
    void run(int n) {
        if (!n)
            return;
        {
            std::lock_guard lock(mutex);
            count = n;
            next = 0;
            active = pool.size();
            epoch++;
        }
        ready.notify_all();
        process();
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return active == 0; });
        for (int i = 0; i < count; i++)
            if (jobs[i].error)
                std::rethrow_exception(jobs[i].error);
    }
};
struct Engrams::Planner {
    struct Batch {
        EngramReader io;
        std::vector<uint64_t> missing;
        std::vector<uint32_t> source;
        uint64_t reads = 0, asynchronous = 0;
        bool stream;
        explicit Batch(const EngramOptions &opt)
            : io(opt.io == EngramIO::direct || opt.io == EngramIO::stream, opt.depth),
              stream(opt.io == EngramIO::stream) {}

        // Each read owns the corresponding destinations in the immutable
        // sorted plan. Completions can scatter in any order before LRU commit.
        bool load(const std::vector<Tensor> &shards, Embedding *out, std::unique_ptr<Readers> *pool) {
            reads = asynchronous = 0;
            if (missing.empty())
                return true;
            std::sort(missing.begin(), missing.end());
            struct Group {
                size_t first, end;
                uint64_t offset;
            };
            std::array<Group, EngramReader::max_depth> groups;
            size_t i = 0;
            auto fill = [&](int slot) {
                if (i == missing.size())
                    return false;
                uint32_t id = missing[i] >> 32;
                auto &s = shards[id / 1250028];
                uint64_t offset = s.offset + (id % 1250028) * sizeof(Row);
                size_t first = i++;
                uint64_t last = offset;
                while (i < missing.size()) {
                    uint32_t next = missing[i] >> 32;
                    uint64_t pos = offset + (next - id) * sizeof(Row);
                    if (next / 1250028 != id / 1250028 || pos / 4096 != offset / 4096)
                        break;
                    last = pos;
                    ++i;
                }
                auto &block = io.blocks[slot];
                block.file = s.file.get();
                block.offset = offset & ~uint64_t(511);
                block.bytes = (last + sizeof(Row) - block.offset + 511) & ~511u;
                groups[slot] = {first, i, offset};
                ++reads;
                return true;
            };
            auto consume = [&](int slot) {
                auto &b = io.blocks[slot];
                auto [first, last, offset] = groups[slot];
                uint32_t first_id = missing[first] >> 32;
                uint32_t src = 0;
                for (size_t k = first; k < last; ++k) {
                    uint32_t id = missing[k] >> 32, dst = uint32_t(missing[k]);
                    if (k == first || id != missing[k - 1] >> 32) {
                        src = dst;
                        auto at = offset + (id - first_id) * sizeof(Row) - b.offset;
                        std::memcpy(out[src / 16][src % 16].data(), b.data + at, sizeof(Row));
                    }
                    source[dst] = src;
                }
            };
            if (stream && io.asynchronous()) {
                if (io.stream(fill, consume)) {
                    asynchronous = reads;
                    return true;
                }
                // Drain before retrying. No partial result has reached the cache.
                i = reads = 0;
            }
            if (!pool)
                return false;
            while (i < missing.size()) {
                int n = 0;
                while (n < io.capacity && fill(n))
                    ++n;
                if (io.read(n)) {
                    asynchronous += n;
                } else {
                    if (!*pool)
                        *pool = std::make_unique<Readers>();
                    for (int j = 0; j < n; ++j) {
                        auto &b = io.blocks[j];
                        (*pool)->jobs[j] = {b.file, b.offset, b.data,
                                            std::min<uint64_t>(b.bytes, b.file->length - b.offset)};
                    }
                    (*pool)->run(n);
                }
                for (int j = 0; j < n; ++j)
                    consume(j);
            }
            return true;
        }
    } demand;
    struct Early {
        Batch batch;
        std::vector<int> tokens;
        std::vector<Embedding> rows;
        size_t start = 0;
        // Destroy first, joining any outstanding read before freeing buffers.
        std::future<bool> pending;
        explicit Early(const EngramOptions &opt) : batch(opt) {}
        bool finish(Cache &cache) {
            if (!pending.get())
                return false;
            cache.prefill_reads += batch.reads;
            cache.uring_reads += batch.asynchronous;
            return true;
        }
    };
    std::unique_ptr<Early> early;
    std::vector<int> history;
    std::vector<uint32_t> addresses;
    explicit Planner(const EngramOptions &opt) : demand(opt) {}

    // Assign the same scratch slot to repeated addresses, even across graph
    // boundaries. One head at a time bounds the temporary hash index. The
    // index stores token positions so every collision is checked exactly.
    static constexpr size_t retention = 65536;
    std::vector<uint32_t> aliases;
    std::vector<Row> retained;
    void deduplicate(size_t length) {
        aliases.assign(length * 16, UINT32_MAX);
        size_t slots = 0;
        std::vector<uint32_t> index(std::bit_ceil(length * 2));
        const auto shift = 32 - std::countr_zero(index.size());
        for (size_t head = 0; head < 16; ++head) {
            std::fill(index.begin(), index.end(), UINT32_MAX);
            for (size_t i = head; i < addresses.size(); i += 16) {
                uint32_t id = addresses[i];
                size_t j = (id * 2654435761u) >> shift;
                while (index[j] != UINT32_MAX && addresses[index[j]] != id)
                    j = (j + 1) & (index.size() - 1);
                if (index[j] == UINT32_MAX) {
                    index[j] = i;
                } else {
                    auto &slot = aliases[index[j]];
                    if (slot == UINT32_MAX)
                        slot = slots++;
                    aliases[i] = slot;
                }
            }
        }
        // Bound retained bytes even for a million-token prompt. A slot may
        // be recycled, so verify its owner on each reference.
        retained.resize(std::min(retention, slots));
        owners.assign(retained.size(), UINT32_MAX);
    }
    std::vector<uint32_t> owners;

};
Engrams::~Engrams() {
    // A cancelled request can still own a read against shards.
    planner.reset();
}

Engrams::Engrams(const Catalog &model, const Catalog &source, size_t mib, EngramFormat format,
                 EngramOptions opt)
    : hash(read_hash(model)), cache(mib, format, opt.protect, opt.compress), options(std::move(opt)) {
    const auto prefix = base + "layers.1.ple.ple_embedding.ngram_embedding.";
    const bool packed = model.tensors.contains(prefix + "weight_scale");
    if (cache.fp8()) {
        require(packed, "FP8 engrams require a packed table and weight_scale");
        const auto &scale = model.get(prefix + "weight_scale", "BF16", {1});
        uint16_t word;
        scale.file->read(scale.offset, &word, sizeof(word));
        decoder = std::make_unique<EngramDecoder>(std::bit_cast<float>(uint32_t(word) << 16));
    } else {
        require(!source.tensors.contains(prefix + "weight_scale"),
                "BF16 engrams require an engrams directory or a model with embedded BF16 engrams");
        require(hash == read_hash(source), "PLE hash metadata mismatch");
    }
    for (int i = 0; i < 128; i++) {
        auto k = prefix + "shard_" + std::to_string(i) + ".weight";
        auto &row = model.get(k, packed ? "F8_E4M3" : "BF16", {1250028, 128});
        shards.push_back(cache.fp8() ? row : source.get(k, "BF16", {1250028, 128}));
    }
}
size_t Engrams::compressed_bytes() const {
    return compressed ? compressed->bytes() : 0;
}
void Engrams::warm_compressed() {
    if (compressed)
        return;
    constexpr size_t payload = Cache::domain * sizeof(engram_pack::Packed);
    constexpr size_t spare = ((Cache::max_mib << 20) - payload) / sizeof(Row);
    auto dest = std::make_unique<engram_pack::Store>(Cache::domain, spare);
    std::vector<Row> batch(16384);
    size_t next = 0;
    for (const auto &s : shards) {
        size_t rows = s.bytes / sizeof(Row);
        for (size_t pos = 0; pos < rows; pos += batch.size()) {
            auto n = std::min(batch.size(), rows - pos);
            s.file->read(s.offset + pos * sizeof(Row), batch.data(), n * sizeof(Row));
            for (size_t i = 0; i < n; ++i)
                dest->insert(next++, batch[i]);
        }
    }
    require(next == Cache::domain, "Incomplete compressed table");
    compressed = std::move(dest);
    cache.full = true;
}
void Engrams::warm() {
    if (options.compress)
        warm_compressed();
    else if (cache.fp8())
        warm_rows<PackedRow>();
    else
        warm_rows<Row>();
}
template <class T> void Engrams::warm_rows() {
    bool direct = cache.fp8() && cache.capacity() == Cache::domain;
    const auto mib = cache.capacity() * sizeof(T) >> 20;
    int next = 10;
    std::vector<T> batch(16384);
    for (size_t i = 0; i < cache.capacity();) {
        auto &s = shards.at(i / 1250028);
        size_t start = i % 1250028;
        size_t n = std::min({batch.size(), 1250028 - start, cache.capacity() - i});
        s.file->read(s.offset + start * sizeof(T), batch.data(), n * sizeof(T));
        for (size_t j = 0; j < n; j++) {
            const auto &row = cache.lookup(i + j, [&](T &r) { r = batch[j]; });
            if constexpr (std::is_same_v<T, PackedRow>) {
                if (direct) {
                    direct = &row == cache.packed.get() + i + j;
                    // No exception path inside a graph. Leave invalid rows
                    // to the checked CPU decoder if the checkpoint is corrupt.
                    for (auto v : row)
                        direct &= (v & 127) != 127;
                }
            }
        }
        i += n;
        if (mib >= 1024 && i * 100 >= cache.capacity() * next) {
            std::cerr << "Engram warmup " << next << "% of " << mib << " MiB\n";
            next += 10;
        }
    }
    if (!options.profile.empty()) {
        std::ifstream in(options.profile);
        require(bool(in), "Cannot open engram_profile");
        size_t loaded = 0;
        // Only row IDs are hints. Always load the bytes from this checkpoint.
        for (uint64_t id; in >> std::ws && !in.eof();) {
            require(bool(in >> id) && id < Cache::domain && ++loaded <= 1048576,
                    "Invalid engram_profile row list");
            auto &s = shards.at(id / 1250028);
            auto load = [&](Row &row) {
                s.file->read(s.offset + id % 1250028 * sizeof(Row), row.data(), sizeof(Row));
            };
            cache.lookup(id, load);
            if (options.protect)
                cache.lookup(id, load);
        }
        require(in.eof() && loaded, "Empty or unreadable engram_profile");
    }
    cache.hits = cache.misses = 0;
    dense = direct;
}
void Engrams::fetch(int x, int prev, int older, Embedding &result) {
    int tokens[]{older, prev, x};
    fetch_many(tokens, 2, 1, &result);
}
// A complete immutable table needs neither tags nor LRU updates. Both
// prefill and decode expand into the original BF16 input layout.
void Engrams::unpack(const int *tokens, size_t start, size_t count, Embedding *out,
                     const uint32_t *planned) {
    require(compressed != nullptr, "Lossless engram storage requires --warm");
    size_t hits = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t t = start + i;
        auto group = planned ? std::array<uint32_t, 16>{}
                             : hash(tokens[t], t ? tokens[t - 1] : eos, t > 1 ? tokens[t - 2] : eos);
        for (size_t h = 0; h < 16; ++h) {
            uint32_t id = planned ? planned[i * 16 + h] : group[h];
            if (id != UINT32_MAX) {
                compressed->get(id, out[i][h]);
                ++hits;
            }
        }
    }
    cache.hits += hits;
}
void Engrams::fetch_many(const int *tokens, size_t start, size_t count, Embedding *out,
                         const uint32_t *planned, const bool *device_only) {
    if (options.compress) {
        require(count && count <= chunk_rows && !device_only, "Invalid compressed engram chunk");
        unpack(tokens, start, count, out, planned);
    } else if (cache.fp8())
        fetch_rows<PackedRow>(tokens, start, count, out, planned, device_only);
    else
        fetch_rows<Row>(tokens, start, count, out, planned, device_only);
}
template <class T>
void Engrams::fetch_rows(const int *tokens, size_t start, size_t count, Embedding *out,
                         const uint32_t *planned, const bool *device_only) {
    require(count >= 1 && count <= chunk_rows, "Invalid engram chunk");
    auto staged = [&](int i) -> T & {
        if constexpr (std::is_same_v<T, PackedRow>)
            return readers->packed[i];
        else
            return out[i / 16][i % 16];
    };
    std::array<uint32_t, chunk_rows * 16> ids;
    std::array<int, chunk_rows * 16> source;
    int n = 0;
    for (size_t row = 0; row < count; row++) {
        size_t t = start + row;
        auto group = planned ? std::array<uint32_t, 16>{}
                             : hash(tokens[t], t ? tokens[t - 1] : eos, t > 1 ? tokens[t - 2] : eos);
        for (int head = 0; head < 16; head++) {
            int i = row * 16 + head;
            auto id = planned ? planned[i] : group[head];
            ids[i] = id;
            source[i] = -1;
            if (id == UINT32_MAX || cache.contains(id))
                continue;
            // Only the same hash head can own this address.
            for (int j = head; j < i; j += 16)
                if (ids[j] == id) {
                    source[i] = j;
                    break;
                }
            if (source[i] >= 0)
                continue;
            if (!readers)
                readers = std::make_unique<Readers>();
            auto &s = shards.at(id / 1250028);
            readers->jobs[n++] = {s.file.get(), s.offset + (id % 1250028) * sizeof(T),
                                  &staged(i), sizeof(T)};
            source[i] = i;
        }
    }
    if (n)
        readers->run(n);
    for (size_t i = 0; i < count * 16; i++) {
        auto id = ids[i];
        if (id == UINT32_MAX)
            continue;
        // A new GPU-resident row was absent from RAM during planning.
        // Coalesced references are resolved by the device plan.
        if (device_only && device_only[i]) {
            require(source[i] == int(i), "Invalid exclusive row plan");
            if constexpr (std::is_same_v<T, PackedRow>)
                decoder->expand(staged(i), out[i / 16][i % 16]);
            ++cache.misses;
            continue;
        }
        const auto &row = cache.lookup(id, [&](T &r) {
            if (source[i] >= 0)
                r = staged(source[i]);
            else {
                // A hit during planning may have been evicted by an earlier row.
                auto &s = shards.at(id / 1250028);
                s.file->read(s.offset + (id % 1250028) * sizeof(T), r.data(), sizeof(T));
            }
        });
        if constexpr (std::is_same_v<T, PackedRow>)
            decoder->expand(row, out[i / 16][i % 16]);
        else
            out[i / 16][i % 16] = row;
    }
}
// Only the scheduler examines cache tags. The worker receives immutable
// addresses and writes to private scratch, never to a lane or to the LRU.
void Engrams::prefetch_prompt(const int *tokens, size_t start, size_t count) {
    if (options.compress || !options.prefetch || count < 256)
        return;
    require(tokens && options.io == EngramIO::stream && !cache.fp8() &&
                count <= 8192 && start <= long_limit - count, "Invalid early engram span");
    if (!planner)
        planner = std::make_unique<Planner>(options);
    if (!planner->early)
        planner->early = std::make_unique<Planner::Early>(options);
    auto &e = *planner->early;
    auto &b = e.batch;
    if (e.pending.valid()) {
        if (e.pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return;
        e.finish(cache); // Superseded or cancelled before use.
    }
    if (!b.io.asynchronous())
        return;
    count = std::min<size_t>(count, 2048);
    b.missing.clear();
    for (size_t i = 0; i < count; ++i) {
        size_t t = start + i;
        auto ids = hash(tokens[t], t ? tokens[t - 1] : eos, t > 1 ? tokens[t - 2] : eos);
        for (size_t h = 0; h < 16; ++h)
            if (!cache.contains(ids[h]))
                b.missing.push_back((uint64_t(ids[h]) << 32) | (i * 16 + h));
    }
    if (b.missing.empty())
        return;
    e.start = start;
    e.tokens.assign(tokens + (start > 1 ? start - 2 : 0), tokens + start + count);
    e.rows.resize(count);
    b.source.assign(count * 16, UINT32_MAX);
    try {
        e.pending = std::async(std::launch::async, [this, &e] {
            return e.batch.load(shards, e.rows.data(), nullptr);
        });
    } catch (const std::system_error &) {
        // Thread resources unavailable. The regular gather still owns the request.
    }
}
void Engrams::prefill(const int *tokens, size_t start, size_t count, size_t length, Embedding *out,
                      const Publish &publish) {
    require(tokens && out && length <= long_limit && start <= length && count <= length - start &&
                count && count <= 8192 && count % chunk_rows == 0,
            "Invalid engram prefill span");
    if (options.compress) {
        for (size_t i = 0; i < count; i += 2048) {
            size_t n = std::min<size_t>(2048, count - i);
            unpack(tokens, start + i, n, out + i, nullptr);
            if (publish) {
                publish(i, n);
                cache.staged_tokens += n;
            }
        }
        return;
    }
    if (options.io == EngramIO::legacy || cache.fp8()) {
        require(!publish, "Staged prefill requires the batched BF16 reader");
        for (size_t i = 0; i < count; i += chunk_rows)
            fetch_many(tokens, start + i, chunk_rows, out + i);
        return;
    }
    if (!planner)
        planner = std::make_unique<Planner>(options);
    auto &p = *planner;
    // The first graph plans the full prompt. A resumed or interleaved lane
    // may reuse only a matching span, including both hash predecessors.
    size_t begin = start > 1 ? start - 2 : 0;
    size_t end = start + count;
    if (!start || p.history.size() < end ||
        !std::equal(tokens + begin, tokens + end, p.history.begin() + begin)) {
        if (!start) {
            p.history.assign(tokens, tokens + length);
            end = length;
        } else {
            // Avoid replanning a million tokens on every lane switch.
            p.history.clear();
        }
        p.addresses.resize(end * 16);
        for (size_t t = start; t < end; ++t) {
            auto ids = hash(tokens[t], t ? tokens[t - 1] : eos, t > 1 ? tokens[t - 2] : eos);
            std::copy(ids.begin(), ids.end(), p.addresses.begin() + t * 16);
        }
        if (!start && publish)
            p.deduplicate(length);
        else
            p.aliases.clear();
    }
    auto gather = [&](size_t offset, size_t count) {
        auto *ids = p.addresses.data() + (start + offset) * 16;
        auto *aliases = p.aliases.empty() ? nullptr : p.aliases.data() + (start + offset) * 16;
        auto row = [&](size_t i) -> Row & { return out[offset + i / 16][i % 16]; };
        auto &batch = p.demand;
        auto *early = p.early.get();
        if (!early || !early->pending.valid() || early->start != start + offset ||
            early->rows.size() > count ||
            !std::equal(early->tokens.begin(), early->tokens.end(),
                        tokens + (early->start > 1 ? early->start - 2 : 0)) ||
            !early->finish(cache))
            early = nullptr;
        auto &missing = batch.missing;
        missing.clear();
        batch.source.assign(count * 16, UINT32_MAX);
        for (size_t i = 0; i < count * 16; ++i) {
            uint32_t alias = aliases ? aliases[i] : UINT32_MAX;
            if (alias != UINT32_MAX && p.owners[alias % Planner::retention] == alias) {
                // Materialize before any slot can be recycled during commit.
                row(i) = p.retained[alias % Planner::retention];
                batch.source[i] = i;
                ++cache.reused_rows;
            } else if (early && i < early->batch.source.size() && early->batch.source[i] != UINT32_MAX) {
                auto src = early->batch.source[i];
                row(i) = early->rows[src / 16][src % 16];
                batch.source[i] = i;
                ++cache.early_rows;
            } else if (!cache.contains(ids[i])) {
                missing.push_back((uint64_t(ids[i]) << 32) | i);
            }
        }
        batch.load(shards, out + offset, &readers);
        cache.prefill_reads += batch.reads;
        cache.uring_reads += batch.asynchronous;
        // The cache sees exactly the original token order. Even a planned hit
        // can be displaced by an earlier insertion into the same set.
        for (size_t i = 0; i < count * 16; ++i) {
            uint32_t id = ids[i];
            row(i) = cache.lookup(id, [&](Row &r) {
                if (batch.source[i] != UINT32_MAX)
                    r = row(batch.source[i]);
                else {
                    auto &s = shards[id / 1250028];
                    s.file->read(s.offset + (id % 1250028) * sizeof(Row), r.data(), sizeof(Row));
                }
            });
            if (aliases && aliases[i] != UINT32_MAX) {
                auto slot = aliases[i] % Planner::retention;
                if (p.owners[slot] != aliases[i]) {
                    p.retained[slot] = row(i);
                    p.owners[slot] = aliases[i];
                }
            }
        }
    };
    // Each published tile is final and remains immutable until the caller
    // finishes both uploads. Preserve one whole graph for normal prefill.
    const size_t tile = publish ? 2048 : count;
    for (size_t i = 0; i < count; i += tile) {
        size_t rows = std::min(tile, count - i);
        gather(i, rows);
        if (publish) {
            publish(i, rows);
            cache.staged_tokens += rows;
        }
    }
}
int Score::observe(const float *logits) {
    require(observed >= 0 && size_t(observed) < expected.size(), "No token left to score");
    const int label = expected[observed];
    require(label >= 0 && label < vocab, "Invalid score label");
    // max_element resolves ties to the lowest vocabulary ID.
    const int best = std::max_element(logits, logits + vocab) - logits;
    const double peak = logits[best];
    double sum = 0;
    for (int i = 0; i < vocab; ++i)
        sum += std::exp(double(logits[i]) - peak);
    double loss = (peak - logits[label]) + std::log(sum);
    require(std::isfinite(loss), "Non-finite model score");
    if (trace)
        trace(logits);
    nll += loss;
    correct += label == best;
    ++observed;
    return label;
}

unsigned PromptLookup::bucket(const int *suffix) {
    unsigned hash = 0;
    for (int j = 0; j < span; j++)
        hash = hash * 16777619u + unsigned(suffix[j]);
    return (hash ^ (hash >> 16)) & 65535u;
}
PromptLookup::PromptLookup(const std::vector<int> &prompt) {
    if (prompt.size() <= span)
        return;
    index.resize(65536, -1);
    for (int end = span; end < int(prompt.size()); end++) {
        int &prev = index[bucket(prompt.data() + end - span)];
        // Prefer the last occurrence with room for all three proposals.
        if (prev < 0 || end + 3 <= int(prompt.size()))
            prev = end;
    }
    size = int(prompt.size());
}
int PromptLookup::continuation(const std::vector<int> &ids, int needed) const {
    if (index.empty() || ids.size() < span)
        return -1;
    const int *suffix = ids.data() + ids.size() - span;
    int pos = index[bucket(suffix)];
    if (pos < 0 || pos + needed > size || pos + needed > int(ids.size()))
        return -1;
    return std::equal(suffix, suffix + span, ids.data() + pos - span) ? pos : -1;
}
const char *draft_vocab_name(DraftVocab mode) {
    switch (mode) {
    case DraftVocab::full: return "full";
    case DraftVocab::small: return "70k";
    case DraftVocab::wide: return "103k";
    case DraftVocab::prompt: return "prompt";
    case DraftVocab::adaptive: return "adaptive";
    }
    throw std::runtime_error("Invalid draft vocabulary");
}
DraftVocab parse_draft_vocab(const std::string &name) {
    if (name == "full")
        return DraftVocab::full;
    if (name == "70k")
        return DraftVocab::small;
    if (name == "103k")
        return DraftVocab::wide;
    if (name == "prompt")
        return DraftVocab::prompt;
    if (name == "adaptive")
        return DraftVocab::adaptive;
    throw std::runtime_error("Expected draft_vocab full, 70k, 103k, prompt or adaptive");
}
// Qwen/Qwen4-35B-A3B generation presets. Keep the internal probe and
// teacher-forcing defaults separate from user-facing generation.
Sampling Sampling::qwen(bool thinking) {
    Sampling s;
    s.temperature = thinking ? 1.f : .7f;
    s.top_p = thinking ? .95f : .8f;
    s.top_k = 20;
    s.presence = thinking ? 0.f : 1.5f;
    return s;
}

void Sampling::penalize(std::vector<float> &logits, std::map<int, int> &seen, const int *extra,
                        int count) const {
    if (!penalized())
        return;
    // Include earlier proposals for this distribution only. A rejected
    // suffix must never affect later draws.
    for (int i = 0; i < count; i++)
        seen[extra[i]]++;
    for (auto [id, n] : seen) {
        float &v = logits[id];
        v = v > 0 ? v / repetition : v * repetition;
        v -= presence + frequency * n;
    }
    for (int i = 0; i < count; i++)
        if (!--seen[extra[i]])
            seen.erase(extra[i]);
}

Distribution distribution(const std::vector<float> &logits, const Sampling &s) {
    require(!logits.empty() &&
                std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }),
            "Invalid logits");
    auto best = std::max_element(logits.begin(), logits.end());
    if (s.temperature == 0)
        return {{int(best - logits.begin())}, {1.0}};
    require(s.temperature > 0 && std::isfinite(s.temperature) && s.top_p > 0 && s.top_p <= 1 &&
                s.top_k > 0 && size_t(s.top_k) <= logits.size() && s.min_p >= 0 && s.min_p <= 1,
            "Invalid sampling parameters");
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + s.top_k, order.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    std::vector<double> cdf(s.top_k);
    double sum = 0;
    for (int i = 0; i < s.top_k; i++)
        cdf[i] = sum += std::exp((double(logits[order[i]]) - *best) / s.temperature);
    auto last = std::lower_bound(cdf.begin(), cdf.end(), sum * s.top_p);
    size_t size = last - cdf.begin() + 1;
    // Weights are relative to the most likely token. Apply min-p after
    // nucleus selection and always retain at least that token.
    if (s.min_p > 0)
        while (size > 1 && std::exp((double(logits[order[size - 1]]) - *best) / s.temperature) < s.min_p)
            --size;
    order.resize(size);
    cdf.resize(size);
    return {std::move(order), std::move(cdf)};
}
// Each CUDA tile already provides a descending run of 32 entries. Merge
// just enough heads to get the global top k. A tile containing any invalid
// logit publishes NaN in its first entry, even when the bad ID ranks last.
Distribution merge_tiles(const void *storage, const Sampling &s) {
    int k = s.temperature == 0 ? 1 : s.top_k;
    require(k > 0 && k <= keep, "Invalid shortlist width");
    struct Head {
        Candidate candidate;
        int slot;
    };
    auto read = [&](int slot) {
        Head h;
        std::memcpy(&h.candidate, static_cast<const char *>(storage) + slot * sizeof(Candidate),
                    sizeof(Candidate));
        if (!std::isfinite(h.candidate.value))
            throw std::runtime_error("Invalid logits");
        h.slot = slot;
        return h;
    };
    auto lower = [](Head a, Head b) {
        return a.candidate.value == b.candidate.value ? a.candidate.id > b.candidate.id
                                                      : a.candidate.value < b.candidate.value;
    };
    std::array<Head, 2 * tiles> heap;
    for (int i = 0; i < 2 * tiles; i++)
        heap[i] = read(i * keep);
    std::make_heap(heap.begin(), heap.end(), lower);
    std::vector<float> values(k);
    std::array<int, keep> ids;
    for (int i = 0; i < k; i++) {
        auto h = heap.front();
        values[i] = h.candidate.value;
        ids[i] = h.candidate.id;
        if (i + 1 == k)
            break;
        std::pop_heap(heap.begin(), heap.end(), lower);
        heap.back() = read(h.slot + 1);
        std::push_heap(heap.begin(), heap.end(), lower);
    }
    auto result = distribution(values, s);
    for (int &id : result.ids)
        id = ids[id];
    return result;
}
double Distribution::probability(int id) const {
    for (size_t i = 0; i < ids.size(); i++)
        if (ids[i] == id)
            return (cdf[i] - (i ? cdf[i - 1] : 0.0)) / cdf.back();
    return 0;
}
int Distribution::draw(double u) const {
    require(u >= 0 && u < 1 && !ids.empty() && cdf.back() > 0, "Invalid sample");
    return ids[std::upper_bound(cdf.begin(), cdf.end() - 1, cdf.back() * u) - cdf.begin()];
}
int sample(std::vector<float> &logits, const Sampling &s, double u) {
    return distribution(logits, s).draw(u);
}
// Accepted mass at x is min(p(x),q(x)). The residual branch draws
// from the remaining positive target mass after top-k and nucleus filtering.
int verify_sample(int token, const Distribution &proposal, const Distribution &target,
                  double accept_uniform, double residual_uniform) {
    double q = proposal.probability(token), p = target.probability(token);
    require(q > 0 && accept_uniform >= 0 && accept_uniform < 1, "Invalid proposal");
    if (p >= q || accept_uniform * q < p)
        return token;
    Distribution rest;
    double total = 0;
    for (int id : target.ids) {
        double mass = target.probability(id) - proposal.probability(id);
        if (mass <= 0)
            continue;
        rest.ids.push_back(id);
        rest.cdf.push_back(total += mass);
    }
    return rest.draw(residual_uniform);
}
} // namespace cordite
