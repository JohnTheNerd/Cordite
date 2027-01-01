#include "scheduler.hpp"
#include "draft_policy.hpp"
#include "prefix.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
namespace cordite {
int Job::read() {
    std::unique_lock lock(mutex);
    if (!ready.wait_for(lock, std::chrono::milliseconds(100),
                        [&] { return finished || !tokens.empty(); }))
        return -2;
    if (tokens.empty())
        return -1;
    int token = tokens.front();
    tokens.pop_front();
    return token;
}
void Job::complete(bool error) {
    {
        std::lock_guard lock(mutex);
        failed = error;
        finished = true;
        end = Time::now();
    }
    ready.notify_all();
}
namespace {
uint64_t nanoseconds(Time::duration elapsed) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}
struct Slot {
    int number = 0, base = 0, capacity = 0, pos = 0, state = 0;
    uint64_t age = 0;
    PrefixCheckpoints checkpoints;
    int terminal_width = 0;
    int replayed_prefix = 0;
    int replay_end = 0; // Rebuild through the last emitted token without emitting it again.
    int input_end() const { return replay_end ? replay_end : int(job->prompt.size()); }
    BatchItem previous;
    std::shared_ptr<Job> job;
    std::mt19937_64 rng;
    std::vector<int> ids;
    std::map<int, int> seen;
    std::unique_ptr<PresenceMask> presence;
    std::optional<PromptLookup> lookup;
    DraftWindow window;
    DraftPolicy draft;
    bool adaptive = false, copying = false, copy_hit = false;
    int cooldown = 0;

    // Only the current request can supply proposals. Bound the generated
    // history scan and use the existing index for distant prompt matches.
    int copy_source(int depth) {
        if (!copying)
            return -1;
        if (cooldown) {
            --cooldown;
            return -1;
        }
        int size = int(ids.size()), span = copy_hit ? 4 : 16;
        for (int end = size - depth; end >= std::max(span, size - 4096); --end)
            if (ids[end - 1] == ids.back() &&
                std::equal(ids.end() - span, ids.end(), ids.begin() + end - span))
                return end;
        return lookup->continuation(ids, depth);
    }
    int rounds = 0;
    bool mtp = false, compact = false;
    double uniform() { return std::generate_canonical<double, 53>(rng); }
    Input input(int p) const {
        Input x{number, base, p, state, ids.data(), int(ids.size()), {}, {}};
        x.compact = compact && job->tool_tokens.empty();
        x.presence = presence.get();
        const auto &media = job->media;
        if (!media.positions.empty()) {
            auto at = [&](int i) {
                int v = i + media.delta;
                return i < int(media.positions.size()) ? media.positions[i] : Position{v, v, v};
            };
            x.rope = at(p);
            x.group = at(p / 4 * 4);
            if (auto it = media.patches.find(p); it != media.patches.end())
                x.visual = it->second;
        }
        return x;
    }
    Distribution probs(const float *values, int extra = 0, bool full = false, bool draft = false) {
        auto &s = job->sampling;
        if (compact && !full)
            return merge_tiles(values, s);
        std::vector<float> logits(values, values + vocab);
        s.penalize(logits, seen, extra ? ids.data() + pos + 1 : nullptr, extra);
        if (job->constrain)
            job->constrain(logits, job->generated);
        const auto &allowed = job->tool_tokens;
        if (!draft && !allowed.empty()) {
            std::vector<float> scores;
            scores.reserve(allowed.size());
            for (int id : allowed)
                scores.push_back(logits.at(id));
            auto params = s;
            params.top_k = std::min(params.top_k, int(scores.size()));
            auto result = distribution(scores, params);
            for (auto &id : result.ids)
                id = allowed.at(id);
            return result;
        }
        return distribution(logits, s);
    }
    void emit(int token, Stats &stats) {
        auto &j = *job;
        seen[token]++;
        if (presence)
            presence->add(token);
        bool done = (!j.ignore_eos && (token == eos || token == im_end)) ||
                    std::find(j.stops.begin(), j.stops.end(), token) != j.stops.end();
        if (!j.generated++) {
            j.first = Time::now();
            stats.ttft_ns += nanoseconds(j.first - j.start);
            stats.first_tokens++;
        } else
            stats.decoded++;
        stats.generated++;
        if (done)
            j.stop_token = token;
        else {
            if (j.advance)
                done = j.advance(token);
            if (j.tool_step)
                j.tool_tokens = j.tool_step(token);
            std::lock_guard lock(j.mutex);
            j.tokens.push_back(token);
        }
        if (done)
            j.reason = "stop";
        j.ready.notify_one();
    }
    bool done() const { return job->reason == "stop" || job->generated >= job->count || job->cancel; }
};
} // namespace
struct Scheduler::Impl {
    Resident &gpu;
    Stats &stats;
    const Cache *host_cache;
    int slots;
    bool extended, large = false;
    uint64_t tick = 0;
    std::array<Slot, 8> lanes;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<Job>> waiting;
    // Scheduler-owned continuations get priority over new admissions.
    std::deque<Slot> paused;
    std::atomic_bool closing = false;
    std::thread worker;
    Impl(Resident &gpu, Stats &stats, int slots, bool extended, const Cache *host_cache)
        : gpu(gpu), stats(stats), host_cache(host_cache), slots(slots), extended(extended) {
        require(slots > 0 && slots <= 8, "Invalid slots");
        for (int i = 0; i < slots; i++)
            lanes[i].number = i;
        if (gpu.hot.automatic)
            gpu.maintain_hot(true);
        update_hot();
        worker = std::thread([this] { loop(); });
    }
    void forget(Slot &s) {
        s.previous = {};
        s.checkpoints = {};
        s.terminal_width = 0;
        s.capacity = 0;
        s.base = 0;
    }
    void finish(Slot &s, bool failed = false) {
        auto j = s.job;
        s.job.reset();
        stats.active--;
        stats.finished++;
        if (j->cancel)
            stats.cancelled++;
        if (failed)
            stats.errors++;
        if (!failed && !j->cancel && j->reason == "length")
            stats.limited++;
        if (!failed && !j->cancel && !s.replay_end && !j->salt.empty()) {
            s.previous.prompt = std::move(j->prompt);
            s.previous.salt = std::move(j->salt);
            s.age = ++tick;
        } else
            forget(s);
        s.ids.clear();
        s.lookup.reset();
        s.seen.clear();
        s.presence.reset();
        j->complete(failed);
    }
    int span_end(const Slot &s) const {
        int end = large ? long_limit : limit;
        for (auto &other : lanes)
            if (other.job && other.base > s.base)
                end = std::min(end, other.base);
        return end;
    }
    // Claim a span bounded by span_end(). Only reclaim overlapping idle KV.
    void resize_span(Slot &s, int need) {
        for (auto &other : lanes)
            if (!other.job && other.capacity && other.base > s.base && other.base < s.base + need)
                forget(other);
        s.capacity = need;
    }
    // Idle reservations own the KV for their saved branch until evicted.
    // A simple reservation never relocates an active span.
    Slot *reserve(const Job &job, int need) {
        const int available = slots;
        Slot *best = nullptr;
        int longest = 0;
        for (int i = 0; i < available; i++) {
            auto &s = lanes[i];
            if (s.job || !s.capacity || job.salt.empty() || s.previous.salt != job.salt)
                continue;
            // Matching prunes invalid snapshots. Probe a copy so a shared
            // chat header alone cannot destroy an unrelated idle branch.
            auto probe = s.checkpoints;
            int index = probe.match(s.previous, job, gpu.tensor_rows(), true,
                                        s.terminal_width != 0, gpu.first_rows);
            int cached = probe.length(index);
            if (cached > longest && s.base + need <= span_end(s)) {
                best = &s;
                longest = cached;
            }
        }
        if (best) {
            resize_span(*best, need);
            return best;
        }
        while (true) {
            Slot *free = nullptr, *oldest = nullptr;
            std::vector<std::pair<int, int>> spans;
            for (int i = 0; i < available; i++) {
                auto &s = lanes[i];
                if (!s.capacity) {
                    free = &s;
                    continue;
                }
                spans.emplace_back(s.base, s.capacity);
                if (!s.job && (!oldest || s.age < oldest->age))
                    oldest = &s;
            }
            spans.emplace_back(large ? long_limit : limit, 0);
            std::sort(spans.begin(), spans.end());
            int start = 0;
            for (auto [base, len] : spans) {
                if (free && start + need <= base) {
                    free->base = start;
                    free->capacity = need;
                    return free;
                }
                start = base + len;
            }
            if (!oldest)
                return nullptr;
            forget(*oldest);
        }
    }
    // A client limit is a ceiling, never a demand for future KV. Keep a
    // small growth margin when space permits. Only the next position is
    // required for progress. Never straddle the BF16 boundary.
    static int reservation(const Job &j, int used) {
        int end = std::min(int(j.prompt.size()) + j.count, used < limit ? limit : long_limit);
        return (std::min(end, used + 1024) + 3) / 4 * 4;
    }
    void rebuild(Slot &s) {
        gpu.checkpoint(s.number, -1, false);
        s.replayed_prefix = std::max(s.replayed_prefix, s.pos);
        s.state = s.pos = s.terminal_width = 0;
        s.checkpoints = {};
        s.replay_end = s.job->generated ? int(s.ids.size()) : 0;
        s.job->sampling.long_kv = large;
        stats.rebuilds++;
    }
    // The worker owns the streams and only changes layout between graph
    // replays. Rebuild histories from committed IDs, never reinterpret KV.
    void layout(bool use_long) {
        require(use_long || !stats.active, "Cannot demote active requests");
        gpu.tier(use_long);
        large = use_long;
        update_hot();
        stats.long_kv = large;
        int base = 0;
        for (auto &s : lanes) {
            if (!s.job) {
                forget(s);
                continue;
            }
            s.base = base;
            base += s.capacity;
            rebuild(s);
        }
    }
    // Capacities have already been adjusted. Pack in physical order so
    // no destination overwrites another lane before its bytes are moved.
    void repack() {
        std::vector<Slot *> order;
        for (auto &s : lanes) {
            if (s.job)
                order.push_back(&s);
            else
                forget(s);
        }
        std::sort(order.begin(), order.end(), [](auto a, auto b) { return a->base < b->base; });
        int base = 0;
        std::array<int, 8> target{};
        for (auto s : order) {
            target[s->number] = base;
            base += s->capacity;
        }
        require(base <= (large ? long_limit : limit), "KV pool exhausted");
        auto move = [&](Slot &s) {
            int dest = target[s.number];
            int rows = (s.pos + 3) / 4 * 4;
            if (rows && !gpu.move_kv(s.base, dest, rows))
                rebuild(s);
            else if (rows)
                stats.moves++;
            s.base = dest;
        };
        for (auto s : order)
            if (target[s->number] < s->base)
                move(*s);
        for (auto it = order.rbegin(); it != order.rend(); ++it)
            if (target[(*it)->number] > (*it)->base)
                move(**it);
    }
    static int minimum(int used) { return (used + 4) / 4 * 4; }
    Slot *acquire(const Job &j, int used) {
        int need = reservation(j, used);
        int floor_needed = minimum(used);
        if (auto dest = reserve(j, need))
            return dest;
        // A blocked waiter must not take growth room away from every
        // decoder on each pass through the queue.
        auto live = [](const Slot &s) { return std::min(s.capacity, minimum(s.ids.size())); };
        int occupied = 0;
        for (auto &s : lanes)
            if (s.job)
                occupied += live(s);
        if (occupied + floor_needed > (extended ? long_limit : limit))
            return nullptr;
        bool promote = !large && occupied + floor_needed > limit;
        if (!promote && floor_needed < need)
            if (auto dest = reserve(j, floor_needed))
                return dest;
        // Preserve existing margins when moving to a roomier tier.
        // Trimming them all here would immediately displace the first
        // two 100K requests just four tokens into their completions.
        int spare = (promote || large ? long_limit : limit) - occupied - floor_needed;
        for (auto &s : lanes)
            if (s.job) {
                int floor = live(s);
                int margin = std::min(s.capacity - floor, spare);
                s.capacity = floor + margin;
                occupied += margin;
                spare -= margin;
            }
        if (promote)
            layout(true);
        else if (auto dest = reserve(j, floor_needed))
            return dest;
        else
            repack();
        return reserve(j, std::min(need, (large ? long_limit : limit) - occupied));
    }
    bool grow(Slot &s) {
        int used = int(s.ids.size());
        if (used + 5 <= s.capacity)
            return true;
        int need = reservation(*s.job, used);
        if (need <= s.capacity)
            return true;
        need = std::min(need, span_end(s) - s.base);
        if (need > s.capacity) {
            resize_span(s, need);
            stats.growths++;
            return true;
        }
        return used < s.capacity;
    }
    void park(Slot &s) {
        int number = s.number;
        paused.emplace_back(std::move(s));
        s = Slot{};
        s.number = number;
        stats.active--;
        stats.paused++;
        stats.pauses++;
        stats.waiting++;
    }
    // Several adjacent streams can exhaust their margins in one round.
    // Resolve this for the entire batch, before gathering any GPU pointers.
    void make_room() {
        int occupied = 0;
        for (auto &s : lanes)
            if (s.job)
                occupied += minimum(s.ids.size());
        bool promote = extended && !large && occupied > limit;
        int cap = (large || promote) ? long_limit : limit;
        while (occupied > cap) {
            // Release enough room in one pause when possible. Prefer
            // the highest address to minimize movement of other lanes.
            Slot *victim = nullptr;
            for (auto &s : lanes)
                if (s.job && minimum(s.ids.size()) >= occupied - cap &&
                    (!victim || s.base > victim->base))
                    victim = &s;
            if (!victim)
                victim = &*std::max_element(lanes.begin(), lanes.end(), [](auto &a, auto &b) {
                    return a.ids.size() < b.ids.size();
                });
            occupied -= minimum(victim->ids.size());
            park(*victim);
        }
        int spare = cap - occupied;
        for (auto &s : lanes)
            if (s.job) {
                int used = int(s.ids.size());
                int floor = minimum(used);
                int extra = std::min(spare, reservation(*s.job, used) - floor);
                s.capacity = floor + extra;
                spare -= extra;
            }
        if (promote)
            layout(true);
        else
            repack();
    }
    void resume() {
        for (auto it = paused.begin(); it != paused.end();) {
            if (!it->job->cancel) {
                ++it;
                continue;
            }
            stats.cancelled++;
            stats.finished++;
            stats.waiting--;
            stats.paused--;
            it->job->complete();
            it = paused.erase(it);
        }
        while (!paused.empty() && stats.active < slots) {
            auto &saved = paused.front();
            int used = int(saved.ids.size());
            auto dest = acquire(*saved.job, used);
            if (!dest)
                break;
            int number = dest->number, base = dest->base, capacity = dest->capacity;
            *dest = std::move(saved);
            paused.pop_front();
            dest->number = number;
            dest->base = base;
            dest->capacity = capacity;
            stats.active++;
            stats.waiting--;
            stats.paused--;
            rebuild(*dest);
        }
    }
    bool admit(std::shared_ptr<Job> j) {
        if (j->cancel) {
            stats.cancelled++;
            j->complete();
            return true;
        }
        auto *slot = acquire(*j, int(j->prompt.size()));
        if (!slot)
            return false;
        auto &s = *slot;
        s.job = j;
        s.replayed_prefix = s.replay_end = 0;
        j->sampling.long_kv = large;
        j->admitted = Time::now();
        stats.active++;
        stats.requests++;
        int idx = s.checkpoints.match(s.previous, *j, gpu.tensor_rows(), true,
                                        s.terminal_width != 0, gpu.first_rows);
        if (s.checkpoints.length(idx) != int(s.previous.prompt.size()))
            s.terminal_width = 0;
        s.previous = {};
        j->cached = s.pos = s.checkpoints.length(idx);
        stats.prompt += j->prompt.size();
        stats.cached += j->cached;
        if (j->salt.empty())
            stats.cache_bypasses++;
        else if (j->cached)
            stats.cache_hits++;
        else
            stats.cache_misses++;
        // Only start reads for a known uncached Tensor Core span. The
        // checkpoint copy, lane setup and other admissions can run meanwhile.
        int extent = tensor_extent(gpu.tensor_rows(), int(j->prompt.size()), s.pos, false, gpu.first_rows);
        if (extent)
            gpu.prefetch_prompt(j->prompt.data(), s.pos, extent);
        gpu.checkpoint(s.number, idx, false);
        s.ids = j->prompt;
        s.rng.seed(j->sampling.seed);
        s.state = 0;
        s.window = {};
        s.rounds = 0;
        const auto &sampling = j->sampling;
        bool small = gpu.supports_shortlists() && !j->constrain &&
                     (sampling.temperature == 0 || sampling.top_k <= keep);
        // A tool transition can end a compact round early and change RNG
        // consumption. Preserve the existing full-logit path for those jobs.
        if (small && gpu.supports_presence() && sampling.presence && !sampling.frequency &&
            sampling.repetition == 1 && !j->tool_step && j->tool_tokens.empty()) {
            s.presence = std::make_unique<PresenceMask>();
            s.presence->amount = sampling.presence;
        }
        s.compact = small && (!sampling.penalized() || s.presence);
        s.mtp = !j->constrain && j->media.patches.empty();
        s.draft = {};
        s.draft.head = DraftVocab::full;
        s.adaptive = s.copying = s.copy_hit = false;
        s.cooldown = 0;
        if (s.mtp && s.compact && !j->tool_step && j->tool_tokens.empty()) {
            if (gpu.supports_reduced_draft()) {
                s.draft.start(j->prompt, sampling.draft_vocab);
                s.adaptive = sampling.draft_vocab == DraftVocab::adaptive;
            }
            s.copying = sampling.history_copy;
        }
        if (sampling.lookup || s.copying)
            s.lookup.emplace(j->prompt);
        if (s.terminal_width) {
            std::array<Input, 4> group;
            for (int i = 0; i < 4; ++i)
                group[i] = s.input(s.pos - 4 + i);
            auto logits = gpu.resume_terminal(group, s.terminal_width);
            if (logits)
                first_token(s, logits);
            else
                s.terminal_width = 0; // Repaired interior checkpoint now requires its successor.
        }
        return true;
    }
    void update_hot() {
        stats.tensor_rows = gpu.tensor_rows();
        stats.hot_capacity = gpu.hot.capacity;
        stats.tensor_tokens = gpu.tensor_tokens;
        stats.hot_mib = gpu.hot.mib;
        stats.hot_sharded = gpu.hot.sharded;
        stats.hot_automatic = gpu.hot.automatic;
        stats.device_rows = gpu.hot.device_rows;
        if (host_cache)
            stats.host_hits = host_cache->hits;
        for (int i = 0; i < 2; ++i)
            stats.hot_extra[i] = gpu.hot.extra[i];
        stats.hot_occupied = gpu.hot.occupied;
        stats.hot_hits = gpu.hot.hits;
        stats.hot_uploads = gpu.hot.uploads;
        stats.ahead = gpu.hot.overlapped;
    }
    void first_token(Slot &s, const float *logits) {
        try {
            int id = s.probs(logits, 0, true).draw(s.uniform());
            s.ids.push_back(id);
            s.emit(id, stats);
        } catch (...) {
            finish(s, true);
            return;
        }
        if (s.done())
            finish(s);
        else if (s.mtp)
            gpu.stash(s.number, 0);
    }
    void prefill(Slot &s) {
        int tokens = s.input_end();
        int width = server_extent(gpu.tensor_rows(), tokens, s.pos, gpu.first_rows);
        std::vector<Input> rows(width);
        for (int i = 0; i < width; i++)
            rows[i] = s.input(s.pos + i);
        // Reuse causal verification graphs for the final 2–7 rows.
        // Commit all rows, discard their shortlists, and leave the actual
        // last token for decode. No draft proposals or RNG draws here.
        const bool grouped = width > 1 && width < tail_rows;
        if (grouped)
            rows.front().compact = true;
        auto logits = gpu.run(grouped ? Pass::verify : Pass::prefill, rows);
        s.pos += width;
        update_hot();
        if (!s.replay_end && !s.job->salt.empty()) {
            int idx = s.checkpoints.record_server(s.pos, tokens, width, gpu.tensor_rows());
            if (idx >= 0) {
                if (gpu.shared_rollback())
                    s.checkpoints.retain(idx);
                gpu.checkpoint(s.number, idx, true);
                // Overlapping snapshots cover the same prefix. Count only
                // new input beyond the checkpoint reused at admission.
                s.job->cache_written = s.pos - s.job->cached;
                if (s.pos == tokens)
                    s.terminal_width = width;
            }
        }
        // Scalar graphs leave the final token to the ordinary decode pass.
        if (s.pos == tokens)
            first_token(s, logits);
    }
    void speculate(Slot &s, int depth) {
        auto &j = *s.job;
        auto saved = s.rng;
        std::array<Distribution, 4> proposals;
        int from_copy = s.copy_source(depth);
        if (from_copy >= 0)
            stats.copy_rounds++;
        for (int i = 0; i < depth; i++) {
            if (from_copy >= 0) {
                int id = s.ids[from_copy + i];
                s.ids.push_back(id);
                proposals[i] = {{id}, {1.}};
                continue;
            }
            if (i == 1 && j.sampling.lookup && s.lookup) {
                int from = s.lookup->continuation(s.ids, depth - i);
                if (from >= 0) {
                    for (int k = i; k < depth; k++) {
                        int id = j.prompt[from + k - i];
                        s.ids.push_back(id);
                        proposals[k] = {{id}, {1.}};
                    }
                    break;
                }
            }
            auto x = s.input(s.pos + i - 1);
            // The draft distribution is only a proposal. Apply grammar state
            // to each target after the preceding tokens have been accepted.
            x.compact = s.compact;
            x.proposals = i;
            x.draft_head = s.draft.head;
            if (x.draft_head == DraftVocab::small)
                stats.draft_small_calls++;
            else if (x.draft_head == DraftVocab::wide)
                stats.draft_wide_calls++;
            else
                stats.draft_full_calls++;
            proposals[i] = s.probs(gpu.run(Pass::draft, {&x, 1}, i ? -1 : 8 + s.number), i,
                                     false, true);
            int id = proposals[i].draw(s.uniform());
            s.ids.push_back(id);
            if (j.sampling.staged && s.rounds >= 24 && proposals[i].probability(id) < .8) {
                depth = i + 1;
                break;
            }
        }
        if (!j.sampling.rejection)
            s.rng = saved;
        std::array<Input, 5> rows;
        for (int k = 0; k <= depth; k++) {
            rows[k] = s.input(s.pos + k);
            rows[k].proposals = k;
        }
        auto logits = gpu.run(Pass::verify, {rows.data(), size_t(depth + 1)});
        if (gpu.hot.sharded)
            update_hot();
        int used = 0;
        for (int k = 0; k <= depth; k++) {
            auto target = s.probs(logits + k * vocab, 0, !rows[0].compact);
            int token;
            if (j.sampling.rejection && k < depth) {
                double u = s.uniform();
                token = verify_sample(s.ids[s.pos + k + 1], proposals[k], target, u, s.uniform());
            } else
                token = target.draw(s.uniform());
            if (s.adaptive)
                s.draft.observe(target);
            s.emit(token, stats);
            used++;
            // A shortlist can omit every allowed token. End the round at
            // that boundary and request full logits for the next step.
            if (s.done() || k == depth || token != s.ids[s.pos + k + 1] ||
                (rows[0].compact && !j.tool_tokens.empty())) {
                s.ids.resize(s.pos + used);
                s.ids.push_back(token);
                break;
            }
        }
        s.copy_hit = from_copy >= 0 && used == depth + 1;
        if (from_copy >= 0 && used == 1)
            s.cooldown = 4;
        stats.rounds++;
        stats.proposed += depth;
        stats.accepted += used - 1;
        s.pos += used;
        s.state = used == depth + 1 ? 0 : used;
        if (depth == s.window.depth)
            s.window.observe(used - 1);
        s.rounds++;
        if (!s.done()) {
            s.state = gpu.commit_prefix(s.number, s.state);
            gpu.stash(s.number, used - 1);
        }
    }
    void cycle() {
        std::array<Slot *, 8> ready;
        int n = 0;
        bool blocked = false;
        for (auto &s : lanes)
            if (s.job) {
                if (closing || s.job->cancel) {
                    s.job->cancel = true;
                    finish(s);
                } else if (!grow(s))
                    blocked = true;
            }
        if (blocked)
            make_room();
        for (auto &s : lanes)
            if (s.job) {
                if (s.pos + 1 < s.input_end()) {
                    auto begin = Time::now();
                    int pos = s.pos;
                    prefill(s);
                    stats.prefill_ns += nanoseconds(Time::now() - begin);
                    int replay = s.replay_end ? s.pos - pos
                                              : std::clamp(s.replayed_prefix - pos, 0, s.pos - pos);
                    stats.replayed += replay;
                    stats.prefilled += s.pos - pos - replay;
                    continue;
                }
                ready[n++] = &s;
            }
        // Scalar tails can share a replay with steady-state decode.
        // Charge a mixed replay to decode and count only post-first outputs.
        auto begin = Time::now();
        int first = 0;
        for (int i = 0; i < n; ++i)
            first += !ready[i]->job->generated;
        for (int offset = 0; offset < n;) {
            int width = n - offset;
            if (n <= 2 && !gpu.batch_pair())
                width = 1;
            if (width == 1) {
                auto &s = *ready[offset];
                int depth = stats.active > 1 ? 2 : s.window.depth;
                if (s.mtp && s.job->generated && s.pos >= s.replay_end &&
                    int(s.ids.size()) + depth + 1 <= s.capacity &&
                    s.job->generated + depth + 1 <= s.job->count) {
                    speculate(s, depth);
                    if (s.done())
                        finish(s);
                    offset++;
                    continue;
                }
            }
            stats.largest.store(std::max(stats.largest.load(), width));
            std::array<Input, 8> batch;
            for (int i = 0; i < width; i++) {
                auto &s = *ready[offset + i];
                batch[i] = s.input(s.pos);
                if (width > 1)
                    s.mtp = false;
            }
            // Mixed rows need full logits for every lane. Never apply penalties to truncated scores.
            bool full = false;
            for (int i = 0; i < width; i++)
                full |= !batch[i].compact;
            if (full)
                batch[0].compact = false;
            auto logits = gpu.run(Pass::decode, {batch.data(), size_t(width)});
            if (gpu.hot.sharded)
                update_hot();
            for (int i = 0; i < width; i++) {
                auto &s = *ready[offset + i];
                try {
                    int id = s.probs(logits + vocab * i, 0, full).draw(s.uniform());
                    s.ids.push_back(id);
                    s.emit(id, stats);
                    s.state = 0;
                    s.pos++;
                } catch (...) {
                    finish(s, true);
                    continue;
                }
                if (s.done())
                    finish(s);
                else if (s.mtp)
                    gpu.stash(s.number, 0);
            }
            offset += width;
        }
        if (n) {
            auto elapsed = nanoseconds(Time::now() - begin);
            if (n == first)
                stats.prefill_ns += elapsed;
            else
                stats.decode_ns += elapsed;
            stats.prefilled += first;
        }
        // Only the scheduler touches the cache. Publish snapshots after
        // the synchronous fetch and lookahead work has returned.
        if (host_cache) {
            stats.host_hits = host_cache->hits;
            stats.host_misses = host_cache->misses;
            stats.prefill_reads = host_cache->prefill_reads;
            stats.uring_reads = host_cache->uring_reads;
            stats.staged_tokens = host_cache->staged_tokens;
            stats.reused_rows = host_cache->reused_rows;
            stats.early_rows = host_cache->early_rows;
        }
    }
    void loop() noexcept {
        int bypasses = 0;
        auto next_poll = Time::now();
        try {
            while (!closing) {
                if (gpu.hot.automatic && gpu.hot.sharded && Time::now() >= next_poll) {
                    gpu.maintain_hot(!stats.active && !stats.waiting);
                    update_hot();
                    next_poll = Time::now() + std::chrono::milliseconds(500);
                }
                if (!paused.empty())
                    resume();
                std::unique_lock lock(mutex);
                if (large && !stats.active && waiting.empty()) {
                    lock.unlock();
                    layout(false);
                    lock.lock();
                }
                if (!stats.active) {
                    auto wake = [&] { return closing || !waiting.empty(); };
                    if (gpu.hot.automatic && gpu.hot.sharded) {
                        if (!changed.wait_until(lock, next_poll, wake))
                            continue;
                    } else
                        changed.wait(lock, wake);
                }
                // A cancelled waiter must release its connection even if
                // all running slots are occupied by open-ended requests.
                for (auto it = waiting.begin(); it != waiting.end();) {
                    if (!(*it)->cancel) {
                        ++it;
                        continue;
                    }
                    (*it)->complete();
                    it = waiting.erase(it);
                    stats.waiting--;
                    stats.cancelled++;
                    bypasses = 0;
                }
                // A blocked prompt should not prevent smaller jobs already
                // waiting behind it from running. Bound bypass to one queue
                // of admissions so an incompatible KV tier eventually drains.
                size_t i = 0, available = waiting.size();
                while (!closing && i < available && stats.active < slots) {
                    if ((i || !paused.empty()) && bypasses >= slots)
                        break;
                    auto j = waiting[i];
                    lock.unlock();
                    bool ok = admit(j);
                    lock.lock();
                    if (!ok) {
                        ++i;
                        continue;
                    }
                    bypasses = i || !paused.empty() ? bypasses + 1 : 0;
                    waiting.erase(waiting.begin() + i);
                    --available;
                    stats.waiting--;
                }
                lock.unlock();
                cycle();
            }
        } catch (...) {
            closing = true;
        }
        stats.healthy = false;
        for (auto &s : lanes)
            if (s.job)
                finish(s, true);
        std::lock_guard lock(mutex);
        for (auto &s : paused)
            s.job->complete(true);
        for (auto &j : waiting)
            j->complete(true);
        waiting.clear();
        stats.paused = 0;
        stats.waiting = 0;
    }
};
Scheduler::Scheduler(Resident &gpu, int slots, bool extended, const Cache *host_cache) {
    impl = std::make_unique<Impl>(gpu, stats, slots, extended, host_cache);
}
Scheduler::~Scheduler() {
    stop();
}
void Scheduler::stop() {
    {
        std::lock_guard lock(impl->mutex);
        impl->closing = true;
    }
    impl->changed.notify_all();
    if (impl->worker.joinable())
        impl->worker.join();
}
bool Scheduler::submit(std::shared_ptr<Job> j) {
    int cap = impl->extended ? long_limit : limit;
    require(!j->prompt.empty() && j->prompt.size() < size_t(cap), "No context space for output");
    int available = cap - int(j->prompt.size());
    if (j->unbounded)
        j->count = available;
    require(j->count > 0 && j->count <= long_limit, "Invalid output limit");
    j->count = std::min(j->count, available);
    // Image placeholders alone do not identify a visual prefix. Compare the
    // actual normalized BF16 patch data and spatial positions, with no digest
    // collisions. A separate tag keeps the implicit shared namespace
    // disjoint from every possible explicit caller salt.
    if (j->shared_prefix || !j->salt.empty()) {
        require(j->salt.size() <= 1024, "Cache salt too large");
        j->salt = j->shared_prefix ? "shared:" : std::to_string(j->salt.size()) + ":" + j->salt;
        for (auto &[index, data] : j->media.patches) {
            auto pos = j->media.positions.at(index);
            for (int v : {index, pos.t, pos.h, pos.w, j->media.delta})
                j->salt.append(reinterpret_cast<const char *>(&v), sizeof(v));
            j->salt.append(reinterpret_cast<const char *>(data), 4096);
        }
    }
    std::lock_guard lock(impl->mutex);
    if (impl->closing || stats.waiting >= impl->slots) {
        stats.rejected++;
        return false;
    }
    impl->waiting.push_back(j);
    stats.waiting++;
    impl->changed.notify_one();
    return true;
}
} // namespace cordite
