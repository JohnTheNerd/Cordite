#pragma once
#include "model.hpp"
#include <algorithm>
#include <span>
namespace cordite {
#ifdef CORDITE_LAYER_TEST
struct LayerSample {
    uint16_t hidden[8192];
    int routes[8];
};
const LayerSample *prepare_layer_samples();
void release_layer_samples();
#endif
struct Position {
    int t = -1, h = -1, w = -1;
};
// One bit per generated ID. A proposal suffix belongs to a single replay,
// never to the committed mask. Token IDs from the prompt are excluded.
struct PresenceMask {
    static_assert(vocab % 64 == 0);
    unsigned bits[vocab / 32];
    float amount;
    void add(int id) { bits[id / 32] |= 1u << (id % 32); }
};
struct Input {
    int slot, base, pos, state;
    const int *ids;
    int length;
    Position rope, group;
    const uint16_t *visual = nullptr;
    bool compact = false;
    const PresenceMask *presence = nullptr;
    int proposals = 0;
    DraftVocab draft_head = DraftVocab::full;
};
enum class Pass { prefill, decode, draft, verify };
// Whole MiB available inside the long-KV allocation with eight short slots.
// The CUDA implementation checks the exact layout including both staging banks.
// Long Tensor Core scratch originally left enough space for three full
// banks. At larger widths share rollback storage across serialized verifies.
constexpr int long_banks = 3;
constexpr int hot_limit_mib = 3341;
constexpr int auto_hot = -1;
constexpr int device_hot = -2;
constexpr size_t packed_slots(size_t mib) {
    // Keep the tag array and payload on separate 128-byte boundaries.
    return ((mib << 20) / (sizeof(PackedRow) + sizeof(uint32_t))) & ~size_t(31);
}
// Optional storage above the short-context pool. Never budget the last
// allocation quantum. A displayed or unidentified card needs more slack.
inline size_t hot_reserve(bool display) { return display ? 1024 : 384; }
inline size_t hot_extra_budget(size_t free_mib, bool display) {
    const size_t margin = hot_reserve(display) + 32;
    return free_mib <= margin ? 0 : std::min<size_t>(2048, (free_mib - margin) / 32 * 32);
}

// Each transfer pins every referenced slot until its window is assembled.
// Rows already backed by RAM can be replaced without a GPU readback.
struct HotDirectory {
    struct Tag {
        uint32_t id = UINT32_MAX, used = 0;
    };
    struct Entry {
        int slot;
        bool hit;
    };
    std::vector<Tag> tags;
    uint32_t epoch = 0;
    size_t occupied = 0;
    static constexpr int ways = 4;
    void reset(size_t rows) {
        require(rows % ways == 0 && rows <= Cache::domain, "Invalid GPU row count");
        if (!rows)
            std::vector<Tag>().swap(tags);
        else
            tags.assign(rows, Tag{});
        epoch = occupied = 0;
    }
    void begin() {
        if (!++epoch) {
            reset(tags.size());
            epoch = 1;
        }
    }
    Entry lookup(uint32_t id) {
        if (tags.empty())
            return {-1, false};
        int first = int((uint64_t(id * 0x9e3779b9u) * (tags.size() / ways)) >> 32) * ways;
        int victim = first;
        for (int k = first; k < first + ways; ++k) {
            auto &t = tags[k];
            if (t.id == id) {
                t.used = epoch;
                return {k, true};
            }
            if (t.used < tags[victim].used)
                victim = k;
        }
        if (tags[victim].used == epoch)
            return {-1, false};
        occupied += tags[victim].id == UINT32_MAX;
        tags[victim] = {id, epoch};
        return {victim, false};
    }
};
struct HotStats {
    uint64_t chunks = 0, overlapped = 0, hits = 0, uploads = 0;
    size_t mib = 0, occupied = 0, capacity = 0;
    bool sharded = false;
    bool automatic = false;
    bool device = false;
    size_t device_rows = 0;
    std::array<size_t, 2> extra{};
};
// Optional exact execution paths. Set before graph capture, never mid-request.
struct ExecutionOptions {
    bool group_verify = false;
    bool shard_draft = false;
    bool prepare_prefill = false;
    bool direct_top = false;
    bool pool_only = false;
    bool profile = false; // Offline only. Adds CUDA event nodes to the graph.
    bool share_mix = false;
    bool share_index = false;
    bool stripe_mix = false;
    bool scan_index = false;
    bool batch_select = false;
    bool presence_top = false;
    bool reduced_draft = false, group_decode = false, batch_pair = false;
    bool vision_on_second = false;
};
struct Resident {
    HotStats hot;
    int first_rows = 0;
    virtual ~Resident() = default;
    virtual bool supports_shortlists() const { return false; }
    virtual bool supports_reduced_draft() const { return false; }
    virtual bool batch_pair() const { return false; }
    virtual bool supports_presence() const { return false; }
    virtual int tensor_rows() const { return 0; }
    uint64_t tensor_tokens = 0;
    virtual void tier(bool extended) = 0;
    virtual void maintain_hot(bool) {}
    virtual void prefetch_prompt(const int *, int, int) {}
    // Startup-only control for comparing the same weights and histories.
    virtual void reset_lookup(bool) { throw std::runtime_error("No mapped table"); }
    // Last synchronous replay, rank zero, milliseconds (head and whole graph).
    virtual std::array<float, 2> replay_times() const { return {}; }
    // Offline comparisons only. Invalidates all histories and checkpoints.
    virtual void reset_execution(ExecutionOptions) {
        throw std::runtime_error("Execution comparison unavailable");
    }
    // Offline only. Recapture single-stream graphs without changing live
    // history, addresses, the prefill plan or the weight layout.
    virtual void verification_kernels(ExecutionOptions) {
        throw std::runtime_error("Verification comparison unavailable");
    }
    // Same tier, same lane. A backend may request a replay instead.
    virtual bool move_kv(int, int, int) { return false; }
    virtual void checkpoint(int slot, int snapshot, bool save) = 0;
    // A terminal tensor graph consumed the last prompt token. Reproject its
    // hidden state for an exact replay or rebuild the draft group on append.
    virtual const float *resume_terminal(std::span<const Input>, int) {
        throw std::runtime_error("No terminal checkpoint support");
    }
    virtual void stash(int slot, int row) = 0;
    virtual bool shared_rollback() const { return false; }
    virtual int commit_prefix(int, int state) { return state; }
    // Input rows are consecutive within a sequence, except for independent decode.
    // Returned host logits are valid until the next launch.
    virtual const float *run(Pass pass, std::span<const Input> rows, int source = -1) = 0;
};
std::unique_ptr<Resident> resident(const Model &, Engrams &, int slots, bool host, bool extended,
                                   int hot_mib = 0, bool shard_hot = false, bool tensor_core = true,
                                   ExecutionOptions options = {});
} // namespace cordite
