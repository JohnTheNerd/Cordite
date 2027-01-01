#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cordite {
constexpr int chunk_rows = 32, tail_rows = 8;
constexpr int vocab = 248320, eos = 248044, im_end = 248046, limit = 262144, long_limit = 1048576;
inline void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
inline bool use_long_kv(size_t tokens, bool allowed) {
    require(tokens > 0 && tokens <= size_t(allowed ? long_limit : limit), "Request exceeds KV budget");
    return tokens > limit;
}
using Shape = std::vector<uint64_t>;
struct File {
#ifdef _WIN32
    uintptr_t fd;
#else
    int fd;
#endif
    uint64_t length;
    explicit File(const std::string &path);
    ~File();
    File(const File &) = delete;
    void read(uint64_t offset, void *dst, size_t bytes) const;
};
struct Tensor {
    std::shared_ptr<File> file;
    Shape shape;
    std::string dtype;
    uint64_t offset, bytes;
};
struct Catalog {
    std::map<std::string, Tensor> tensors;
    explicit Catalog(const std::string &dir);
    const Tensor &get(const std::string &key, const std::string &dtype, Shape shape) const;
};
struct Format {
    int bits, group;
};
struct Weight {
    std::string name;
    Tensor tensor;
    // Each stripe is divided into two contiguous, equally sized rank slices.
    // Zero replicates the entire tensor.
    size_t stripe;
    bool planes() const {
        return name == "lm_head.weight" || name.ends_with("attn.q_proj.weight") ||
               name.ends_with("attn.k_proj.weight") || name.ends_with("attn.v_proj.weight") ||
               name.find("linear_attn.in_proj_") != std::string::npos;
    }
    // Each packed zero point shares an arena entry with its BF16 scale.
    // The bit-plane layout stores one extra mask per 2,048 BF16 values.
    size_t device_bytes() const {
        if (planes())
            return rank_bytes() + rank_bytes() / 1024;
        if (name.ends_with("_zero_point"))
            return 0;
        return rank_bytes() * (name.ends_with("_scale") ? 2 : 1);
    }
    size_t rank_bytes() const { return tensor.bytes / (stripe ? 2 : 1); }
};
struct Model {
    std::vector<Weight> weights;
    std::array<Format, 40> formats{};
    uint64_t rank_bytes = 0;
    bool mtp;
    explicit Model(const Catalog &, bool draft = false);
};
using Row = std::array<uint16_t, 128>;
using PackedRow = std::array<uint8_t, 128>;
using Embedding = std::array<Row, 16>;
enum class EngramFormat { bf16, fp8 };
enum class EngramIO { legacy, batch, direct, stream };
struct EngramOptions {
    EngramIO io = EngramIO::legacy;
    bool stage = false, prefetch = false, compress = false;
    int depth = 256;
    bool protect = false;
    std::string profile;
    int first_rows = 0;
};
struct EngramDecoder {
    std::array<uint16_t, 256> values;
    explicit EngramDecoder(float scale);
    void expand(const PackedRow &src, Row &dst) const;
};
struct Hash {
    std::array<uint64_t, 3> factors;
    std::array<uint64_t, 16> sizes, offsets;
    std::array<uint32_t, 16> operator()(int x, int prev, int older) const;
    bool operator==(const Hash &) const = default;
};
// A row ID is uniquely determined by its remainder (set index) and
// quotient. Store quotient + 1 (zero means empty) above three LRU bits.
template <class Entry> struct CacheSet {
    Entry slots[8]{};
    int find(uint32_t tag) const {
        for (int i = 0; i < 8; ++i)
            if ((slots[i] >> 3) == tag)
                return i;
        return -1;
    }
    int victim(unsigned keep = 0) const {
        int oldest = -1;
        for (int i = 0; i < 8; ++i) {
            if (keep & (1u << i))
                continue;
            if (!slots[i])
                return i;
            if (oldest < 0 || (slots[i] & 7) > (slots[oldest] & 7))
                oldest = i;
        }
        return oldest;
    }
    void touch(int slot, uint32_t tag) {
        unsigned age = slots[slot] ? slots[slot] & 7 : 8;
        for (auto &item : slots)
            if (item && (item & 7) < age)
                ++item;
        slots[slot] = Entry(tag << 3);
    }
};
class Cache {
    friend class Engrams;
    std::unique_ptr<Row[]> rows;
    std::unique_ptr<PackedRow[]> packed;
    size_t count;
    bool full = false;
    std::vector<CacheSet<uint8_t>> small;
    std::vector<CacheSet<uint32_t>> wide;
    std::vector<uint8_t> protected_ways;
    template <class T>
    const T &access(T *data, uint32_t id, const std::function<void(T &)> &load);

  public:
    uint64_t hits = 0, misses = 0, prefill_reads = 0, uring_reads = 0;
    uint64_t staged_tokens = 0, reused_rows = 0, early_rows = 0;
    explicit Cache(size_t mib, EngramFormat format = EngramFormat::bf16, bool protect = false,
                   bool compress = false);
    static constexpr size_t domain = 160003584;
    static constexpr size_t max_mib = 27136;
    static size_t row_count(size_t mib, EngramFormat format);
    bool fp8() const { return bool(packed); }
    size_t capacity() const { return count * 8; }
    bool contains(uint32_t id) const;
    const Row &lookup(uint32_t id, const std::function<void(Row &)> &load);
    const PackedRow &lookup(uint32_t id, const std::function<void(PackedRow &)> &load);
};
namespace engram_pack { struct Store; }
class Engrams {
    struct Readers;
    struct Planner;
    std::unique_ptr<Planner> planner;
    std::unique_ptr<Readers> readers;
    std::vector<Tensor> shards;
    std::unique_ptr<EngramDecoder> decoder;
    std::unique_ptr<engram_pack::Store> compressed;
    bool dense = false;
    void warm_compressed();
    void unpack(const int *tokens, size_t start, size_t count, Embedding *out, const uint32_t *ids);
    template <class T> void warm_rows();
    template <class T>
    void fetch_rows(const int *, size_t, size_t, Embedding *, const uint32_t *, const bool *);

  public:
    Hash hash;
    Cache cache;
    const EngramOptions options;
    Engrams(const Catalog &model, const Catalog &source, size_t mib,
            EngramFormat format = EngramFormat::bf16, EngramOptions options = {});
    static bool use_compression(const auto &cfg, size_t mib, bool warm, int hot = 0) {
        bool bf16 = !cfg["engram_format"] || cfg["engram_format"].template value<std::string>() == "bf16";
        bool eligible = warm && mib == Cache::max_mib;
        if (cfg["engram_compress"]) {
            auto value = cfg["engram_compress"].template value_exact<bool>();
            require(value.has_value(), "engram_compress must be a boolean");
            require(!*value || bf16, "Lossless engram storage requires BF16");
            require(!*value || !eligible || !hot, "Lossless engram storage requires hot_mib = 0");
            return *value && eligible;
        }
        // Keep explicit placement and partial-cache policies intact.
        return eligible && bf16 && !hot && !cfg["engram_profile"] && !cfg["engram_protect"].value_or(false);
    }
    static Engrams from_config(const Catalog &model, const auto &cfg, size_t mib, bool warm = false,
                               int hot = 0) {
        auto field = cfg["engram_format"];
        auto format = field.template value<std::string>();
        require(!field || (format && (*format == "bf16" || *format == "fp8")),
                "engram_format must be bf16 or fp8");
        EngramOptions opt;
        if (cfg["engram_io"]) {
            auto mode = cfg["engram_io"].template value<std::string>();
            require(mode == "legacy" || mode == "batch" || mode == "direct" || mode == "stream",
                    "engram_io must be legacy, batch, direct or stream");
            opt.io = mode == "batch" ? EngramIO::batch
                     : mode == "direct" ? EngramIO::direct
                     : mode == "stream" ? EngramIO::stream : EngramIO::legacy;
        }
        opt.compress = use_compression(cfg, mib, warm, hot);
        if (cfg["engram_protect"]) {
            auto value = cfg["engram_protect"].template value_exact<bool>();
            require(value.has_value(), "engram_protect must be a boolean");
            opt.protect = *value;
        }
        if (cfg["engram_stage"]) {
            auto value = cfg["engram_stage"].template value_exact<bool>();
            require(value.has_value(), "engram_stage must be a boolean");
            opt.stage = *value;
        }
        if (cfg["engram_prefetch"]) {
            auto value = cfg["engram_prefetch"].template value_exact<bool>();
            require(value.has_value(), "engram_prefetch must be a boolean");
            opt.prefetch = *value;
        }
        require(!opt.prefetch || opt.io == EngramIO::stream, "Engram prefetch requires stream I/O");
        if (cfg["engram_read_depth"]) {
            auto depth = cfg["engram_read_depth"].template value_exact<int64_t>();
            require(depth && (*depth == 256 || *depth == 1024), "engram_read_depth must be 256 or 1024");
            opt.depth = int(*depth);
        }
        require(opt.io != EngramIO::legacy || (!opt.stage && opt.depth == 256),
                "Staging and deeper queues require batched BF16 reads");
        if (cfg["engram_profile"]) {
            auto path = cfg["engram_profile"].template value<std::string>();
            require(path && !path->empty(), "Invalid engram_profile path");
            opt.profile = *path;
        }
        if (cfg["engram_first_rows"]) {
            auto value = cfg["engram_first_rows"].template value<int64_t>();
            require(value && (*value == 0 || *value == 512 || *value == 1024 || *value == 2048),
                    "engram_first_rows must be 0, 512, 1024 or 2048");
            opt.first_rows = int(*value);
        }
        if (format == "fp8") {
            require(opt.io == EngramIO::legacy && !opt.protect && opt.profile.empty() && !opt.first_rows,
                    "Engram tuning options require BF16");
            return Engrams(model, model, mib, EngramFormat::fp8);
        }
        if (!cfg["engrams"])
            return Engrams(model, model, mib, EngramFormat::bf16, opt);
        auto path = cfg["engrams"].template value<std::string>();
        require(path && !path->empty(), "Invalid engrams directory");
        return Engrams(model, Catalog(*path), mib, EngramFormat::bf16, opt);
    }
    ~Engrams();
    void warm();
    size_t compressed_bytes() const;
    const engram_pack::Store *compressed_store() const { return compressed.get(); }
    void prefetch_prompt(const int *tokens, size_t start, size_t count);
    using Publish = std::function<void(size_t, size_t)>;
    void prefill(const int *tokens, size_t start, size_t count, size_t length, Embedding *out,
                 const Publish &publish = {});
    // Only a completely populated, identity-ordered table can bypass tags.
    // With exactly eight possible IDs per set, no row can be displaced.
    const PackedRow *dense_fp8() const { return dense ? cache.packed.get() : nullptr; }
    const EngramDecoder &fp8_decoder() const { return *decoder; }
    void fetch_many(const int *tokens, size_t start, size_t count, Embedding *out,
                    const uint32_t *planned = nullptr, const bool *device_only = nullptr);
    void fetch(int x, int prev, int older, Embedding &);
};
struct Tokenizer {
    struct Impl;
    std::shared_ptr<Impl> impl;
    explicit Tokenizer(const std::string &dir);
    std::vector<int> encode(const std::string &text, bool special = false) const;
    std::string decode(int id) const;
};
// Teacher forcing consumes a known suffix, never a sampled continuation.
struct Score {
    std::vector<int> expected;
    int observed = 0, correct = 0;
    double nll = 0;
    std::function<void(const float *)> trace; // Optional paired numerical test sink.
    int observe(const float *logits);
};

struct BatchItem {
    std::vector<int> prompt;
    std::string salt;
    std::vector<int> output;
    int cached = 0;
};

enum class DraftVocab { full, small, wide, prompt, adaptive };
const char *draft_vocab_name(DraftVocab mode);
DraftVocab parse_draft_vocab(const std::string &name);
struct Sampling {
    float temperature = 0, top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 0;
    bool rejection = false, benchmark = false, staged = false, lookup = false;
    DraftVocab draft_vocab = DraftVocab::adaptive;
    bool history_copy = false;
    int depth = 3; // Zero selects the request-local policy.
    bool tensor_core = false;
    bool long_kv = false;
    Score *score = nullptr;
    std::vector<BatchItem> *batch = nullptr;
    float min_p = 0, presence = 0, frequency = 0, repetition = 1;

    static Sampling qwen(bool thinking);
    bool penalized() const { return presence || frequency || repetition != 1; }
    void penalize(std::vector<float> &logits, std::map<int, int> &seen, const int *extra = nullptr,
                  int count = 0) const;
};
// Request-local index over the original prompt only. A collision can
// lose an opportunity, never substitute a different span.
class PromptLookup {
    static constexpr int span = 16;
    std::vector<int> index;
    int size = 0;
    static unsigned bucket(const int *suffix);

  public:
    explicit PromptLookup(const std::vector<int> &prompt);
    int continuation(const std::vector<int> &ids, int needed) const;
};
struct DraftWindow {
    int depth = 4, rounds = 0, accepted = 0, interval = 24;
    void observe(int drafts) {
        accepted += drafts;
        if (++rounds < interval)
            return;
        // Integer comparisons make both hysteresis boundaries exact.
        if (100 * accepted <= (100 * depth - 178) * rounds) {
            while (depth > 1 && 100 * accepted <= (100 * depth - 178) * rounds)
                --depth;
        } else {
            while (depth < 4 && 100 * accepted > (100 * depth - 75) * rounds)
                ++depth;
        }
        interval = 128;
        rounds = accepted = 0;
    }
};
constexpr int tile = 1024, keep = 32, tiles = (vocab / 2 + tile - 1) / tile, shortlist = tiles * keep;
struct Candidate {
    float value;
    int id;
};
struct Distribution {
    std::vector<int> ids;
    std::vector<double> cdf;
    double probability(int id) const;
    int draw(double u) const;
};
Distribution merge_tiles(const void *storage, const Sampling &);
Distribution distribution(const std::vector<float> &logits, const Sampling &);
int verify_sample(int token, const Distribution &proposal, const Distribution &target,
                  double accept_uniform, double residual_uniform);
int sample(std::vector<float> &logits, const Sampling &, double uniform);
// Fixed synthetic validation only. No prompt or model values are persisted.
struct Probe {
    std::array<float, 40> rms{};
    std::array<int, 320> routes{};
    std::vector<float> logits;
};
void hardware();
void generate(const Model &, Engrams &, const std::vector<int> &prompt, int count, const Sampling &,
              bool host, const std::function<void(int)> &output, Probe *probe = nullptr,
              bool graphs = false, int repeat = 1);
} // namespace cordite
