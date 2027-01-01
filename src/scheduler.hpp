#pragma once
#include "resident.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <random>
#include <thread>
namespace cordite {
using Time = std::chrono::steady_clock;
struct Media {
    std::vector<Position> positions;
    std::map<int, const uint16_t *> patches;
    std::vector<std::shared_ptr<void>> owners;
    int delta = 0;
};
struct Job {
    std::vector<int> prompt;
    std::string salt;
    bool shared_prefix = false;
    Sampling sampling;
    int count = 0;
    bool unbounded = false; // No client output limit.
    std::vector<int> stops;
    int stop_token = -1; // Consumed delimiter, available after completion.
    Media media;
    std::function<void(std::vector<float> &, int)> constrain;
    std::function<bool(int)> advance;
    // Advance only on committed tokens. An empty set leaves sampling unconstrained.
    std::function<std::vector<int>(int)> tool_step;
    std::vector<int> tool_tokens;
    std::atomic_bool cancel = false;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<int> tokens;
    bool ignore_eos = false;
    bool finished = false, failed = false;
    int cached = 0, cache_written = 0, generated = 0;
    std::string reason = "length";
    Time::time_point start = Time::now(), admitted, first, end;
    // Returns -1 on completion, -2 when the caller should poll for a disconnect.
    int read();
    void complete(bool error = false);
};
struct Stats {
    std::atomic<uint64_t> requests = 0, errors = 0, cancelled = 0, generated = 0, cached = 0;
    std::atomic<uint64_t> cache_hits = 0, cache_misses = 0, cache_bypasses = 0;
    std::atomic<uint64_t> limited = 0, rejected = 0, growths = 0, moves = 0;
    std::atomic<uint64_t> pauses = 0, rebuilds = 0, replayed = 0;
    std::atomic<int> active = 0, waiting = 0, paused = 0, largest = 0;
    std::atomic<uint64_t> prefill_tps = 0, decode_tps = 0;
    std::atomic<uint64_t> prompt = 0, prefilled = 0, decoded = 0, finished = 0;
    std::atomic<uint64_t> prefill_ns = 0, decode_ns = 0, first_tokens = 0, ttft_ns = 0;
    std::atomic<uint64_t> rounds = 0, proposed = 0, accepted = 0;
    std::atomic<uint64_t> draft_small_calls = 0, draft_wide_calls = 0, draft_full_calls = 0;
    std::atomic<uint64_t> copy_rounds = 0;
    std::atomic<uint64_t> host_hits = 0, host_misses = 0;
    std::atomic<uint64_t> prefill_reads = 0, uring_reads = 0;
    std::atomic<uint64_t> staged_tokens = 0, reused_rows = 0, early_rows = 0;
    std::atomic<int> tensor_rows = 0;
    std::atomic<uint64_t> tensor_tokens = 0;
    std::atomic<bool> hot_sharded = false;
    std::atomic<bool> hot_automatic = false;
    std::atomic<uint64_t> device_rows = 0;
    std::atomic<uint64_t> hot_extra[2]{};
    std::atomic<uint64_t> hot_occupied = 0, hot_capacity = 0;
    std::atomic<uint64_t> hot_mib = 0, hot_hits = 0, hot_uploads = 0, ahead = 0;
    std::atomic<bool> healthy = true, long_kv = false;
};
class Scheduler {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Stats stats;
    Scheduler(Resident &, int slots, bool extended, const Cache *host_cache = nullptr);
    ~Scheduler();
    bool submit(std::shared_ptr<Job> job);
    void stop();
};
} // namespace cordite
