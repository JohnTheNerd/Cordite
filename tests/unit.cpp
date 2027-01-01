#include "scheduler.hpp"
#include "draft_policy.hpp"
#include "service.hpp"
#include "chat.hpp"
#include "tools.hpp"
#include "prefix.hpp"
#include "engram_io.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <unistd.h>
using namespace cordite;

static void check_engram_reader() {
    // Exercise both a row spanning two sectors and the last partial sector.
    // No weights or GPU needed. A restricted kernel may deny ring creation.
    char name[] = "reader-test-XXXXXX";
    int writer = mkstemp(name);
    require(writer >= 0, "Cannot create test shard");
    std::array<char, 4096 + 197> payload{};
    for (size_t i = 0; i < payload.size(); ++i)
        payload[i] = char((i * 17 + i / 251) & 255);
    require(write(writer, payload.data(), payload.size()) == ssize_t(payload.size()), "Write test shard");
    File file(name);
    require(!unlink(name), "Unlink test shard");
    for (bool direct : {false, true}) {
        EngramReader reader(direct);
        if (!reader.asynchronous()) {
            require(!reader.read(1), "Expected synchronous fallback");
            continue;
        }
        for (int i = 0; i < EngramReader::depth; ++i) {
            auto &b = reader.blocks[i];
            b.file = &file;
            b.offset = (i % 8) * 512;
            b.bytes = 1024;
        }
        if (!reader.read(EngramReader::depth)) {
            require(!reader.asynchronous(), "Failed ring still active");
            continue;
        }
        for (int i = 0; i < EngramReader::depth; ++i) {
            auto &b = reader.blocks[i];
            size_t n = std::min<size_t>(b.bytes, payload.size() - b.offset);
            require(!std::memcmp(b.data, payload.data() + b.offset, n), "Wrong sector data");
        }
        // Distinct contents per sector catch stale slot reuse, including
        // after many wraps and in a final group smaller than the refill.
        for (int total : {0, 1, 31, 32, 33, 255, 256, 257, 8199}) {
            std::array<int, EngramReader::depth> active;
            active.fill(-1);
            int issued = 0, completed = 0;
            bool ok = reader.stream([&](int slot) {
                if (issued == total)
                    return false;
                require(active[slot] == -1, "Reused pending slot");
                active[slot] = issued++;
                auto &b = reader.blocks[slot];
                b.file = &file;
                b.offset = ((active[slot] * 7 + active[slot] / 9) % 8) * 512;
                b.bytes = 1024;
                return true;
            }, [&](int slot) {
                auto &b = reader.blocks[slot];
                size_t n = std::min<size_t>(b.bytes, payload.size() - b.offset);
                require(active[slot] != -1 && !std::memcmp(b.data, payload.data() + b.offset, n),
                        "Wrong streaming completion");
                active[slot] = -1;
                ++completed;
            });
            require(ok && issued == total && completed == total, "Lost streaming read");
        }
        // A changed file size must never turn a short read into a valid row.
        require(!ftruncate(writer, 4096), "Truncate test shard");
        reader.blocks[0].offset = 3584;
        int remaining = 2048;
        if (direct) {
            require(!reader.stream([&](int slot) {
                reader.blocks[slot].offset = 3584;
                return remaining-- > 0;
            }, [](int) { throw std::runtime_error("Published a short read"); }) &&
                        !reader.asynchronous(), "Failed stream still active");
        } else
            require(!reader.read(8) && !reader.asynchronous(), "Undetected short read");
        require(pwrite(writer, payload.data(), payload.size(), 0) == ssize_t(payload.size()),
                "Restore test shard");
    }
    close(writer);
}

static void check_chat_reuse() {
    struct Device : Resident {
        int pos = 0;
        std::vector<int> prefetched;
        void prefetch_prompt(const int *, int start, int width) override {
            require(width == 8192, "Unexpected initial graph shape");
            prefetched.push_back(start);
        }
        std::array<std::array<int, PrefixCheckpoints::slots>, 8> saved{};
        std::vector<float> logits = std::vector<float>(vocab);
        int tensor_rows() const override { return 8192; }
        void tier(bool) override {}
        void checkpoint(int lane, int index, bool save) override {
            if (save)
                saved.at(lane).at(index) = pos;
            else
                pos = index < 0 ? 0 : saved.at(lane).at(index);
        }
        void stash(int, int) override {}
        const float *run(Pass, std::span<const Input> rows, int) override {
            for (const auto &x : rows)
                require(x.pos == pos++, "Wrong recurrent snapshot restored");
            return logits.data();
        }
    } device;
    Scheduler scheduler(device, 8, true);
    auto request = [&](int length, int branch) {
        auto j = std::make_shared<Job>();
        j->prompt.assign(length, 10);
        j->prompt[30] = branch;
        j->shared_prefix = true;
        j->count = 1;
        require(scheduler.submit(j), "Chat admission");
        while (j->read() != -1) {}
        require(!j->failed && j->generated == 1, "Chat completion");
        return j->cached;
    };
    // A common header ends before the first snapshot. Keep both branches.
    require(request(8223, 1) == 0 && request(8223, 2) == 0 &&
                request(8223, 1) == 8222 && request(8223, 2) == 8222,
            "Interleaved chats displaced each other");
    // The new reservation grows across the second idle span.
    require(request(22223, 1) == 8192 && request(24601, 1) == 16384 &&
                request(24601, 1) == 24600 && request(8223, 2) == 0,
            "Lost wide checkpoint or reused displaced KV");
    require(scheduler.stats.cached == 2 * 8222 + 8192 + 16384 + 24600 &&
                scheduler.stats.cache_hits == 5 && scheduler.stats.cache_misses == 3,
            "Chat cache accounting");
    scheduler.stop();
    require(device.prefetched == std::vector<int>{0, 0, 8192, 16384, 0},
            "Prefetched cached prefix or skipped an uncached span");
}
// Force two histories across the aggregate limit with real scheduler logic
// and deterministic logits. Neither output budget fits alongside its peer.
static void check_pressure(bool cancel_paused, bool extended) {
    struct Device : Resident {
        std::atomic_bool start = false;
        std::vector<float> logits = std::vector<float>(8 * vocab);
        bool large = false;
        int tensor_rows() const override { return 8192; }
        void tier(bool enabled) override { large = enabled; }
        void checkpoint(int, int, bool) override {}
        void stash(int, int) override {}
        const float *run(Pass, std::span<const Input> rows, int) override {
            start.wait(false);
            for (auto &x : rows)
                require(x.base + x.pos < (large ? long_limit : limit), "Invalid long KV position");
            return logits.data();
        }
    } device;
    Scheduler scheduler(device, 2, extended);
    std::array<std::shared_ptr<Job>, 2> jobs;
    bool pressure = false;
    for (int i = 0; i < 2; ++i) {
        auto &j = jobs[i];
        j = std::make_shared<Job>();
        j->prompt.assign((extended ? long_limit : limit) / 2 - 4, 1000 + i);
        j->unbounded = j->ignore_eos = true;
        j->sampling.temperature = 0;
        j->constrain = [](auto &, int) {}; // Disable drafting.
        j->advance = [&, i](int) {
            if (jobs[i]->generated > 4 && scheduler.stats.paused == 1) {
                pressure = true;
                if (cancel_paused)
                    jobs[1 - i]->cancel = true;
            }
            return jobs[i]->generated == 12;
        };
        require(scheduler.submit(j), "Failed to admit pressure test");
    }
    device.start = true;
    device.start.notify_all();
    int cancelled = 0;
    for (auto &j : jobs) {
        int emitted = 0;
        auto deadline = Time::now() + std::chrono::seconds(10);
        while (true) {
            int token = j->read();
            if (token == -1)
                break;
            emitted += token >= 0;
            require(Time::now() < deadline, "Stalled under KV pressure");
        }
        cancelled += j->cancel.load();
        require(!j->failed && emitted == j->generated && (j->cancel || emitted == 12),
                "Lost or duplicated tokens on replay");
    }
    scheduler.stop();
    require(pressure && cancelled == int(cancel_paused) && !scheduler.stats.waiting &&
                !scheduler.stats.active && scheduler.stats.cancelled == cancelled &&
                scheduler.stats.requests == 2 && scheduler.stats.pauses == 1 &&
                (cancel_paused || scheduler.stats.rebuilds >= 1),
            "Pressure handling or cancellation failed");
}
// Compare against an independent full sort and explicit, normalized masses.
// Small tied vocabularies exercise cutoffs far more often than real logits.
static void check_sampler() {
    std::mt19937 rng(123456);
    for (int trial = 0; trial < 4096; ++trial) {
        int n = 1 + rng() % 63;
        std::vector<float> logits(n);
        for (auto &v : logits)
            v = (int(rng() % 31) - 15) * .25f;
        Sampling s;
        s.temperature = std::array{0.f, .15f, .7f, 1.f, 1.8f}[rng() % 5];
        s.top_k = 1 + rng() % n;
        s.top_p = std::array{.01f, .37f, .81f, .95f, 1.f}[rng() % 5];
        s.min_p = std::array{0.f, .04f, .45f, 1.f}[rng() % 4];
        auto d = distribution(logits, s);
        std::vector<int> rank(n);
        std::iota(rank.begin(), rank.end(), 0);
        std::stable_sort(rank.begin(), rank.end(), [&](int i, int j) { return logits[i] > logits[j]; });
        rank.resize(s.temperature ? s.top_k : 1);
        std::vector<double> weights;
        for (int i : rank)
            weights.push_back(s.temperature ? std::exp((double(logits[i]) - logits[rank[0]]) /
                                                        s.temperature) : 1.);
        auto total = std::accumulate(weights.begin(), weights.end(), 0.);
        size_t cutoff = 1;
        double sum = weights.front();
        while (cutoff < weights.size() && sum < total * s.top_p && weights[cutoff] >= s.min_p)
            sum += weights[cutoff++];
        rank.resize(cutoff);
        require(d.ids == rank && d.draw(0) == rank.front(), "Incorrect sampler support");
        double low = 0;
        for (size_t i = 0; i < cutoff; ++i) {
            double mass = weights[i] / sum;
            require(std::abs(d.probability(rank[i]) - mass) < 1e-12, "Wrong filtered probability");
            if (mass > 1e-12)
                require(d.draw(low + .5 * mass) == rank[i], "CDF interval selected the wrong token");
            low += mass;
        }
    }
    // Exhaustively integrate speculative rejection over all pairs of
    // four-token distributions with integer weights summing to four.
    std::vector<Distribution> distributions;
    for (int a = 0; a <= 4; ++a)
        for (int b = 0; b <= 4 - a; ++b)
            for (int c = 0; c <= 4 - a - b; ++c) {
                Distribution d;
                int total = 0, index = 0;
                for (int mass : {a, b, c, 4 - a - b - c}) {
                    if (mass) {
                        d.ids.push_back(index);
                        d.cdf.push_back(total += mass);
                    }
                    ++index;
                }
                distributions.push_back(d);
            }
    for (auto &q : distributions)
        for (auto &p : distributions) {
            int counts[4]{};
            // 12 subdivisions cover every denominator from 1 through 4.
            for (int i = 0; i < 4; ++i)
                for (int a = 0; a < 12; ++a)
                    for (int r = 0; r < 12; ++r)
                        ++counts[verify_sample(q.draw((i + .5) / 4), q, p, (a + .5) / 12, (r + .5) / 12)];
            for (int i = 0; i < 4; ++i)
                require(counts[i] == p.probability(i) * 576, "Draft rejection changed the target law");
        }
}

// Real scheduler with mock GPU shortlists. On constrained steps the best
// legal token is never on the shortlist. Some drafts deliberately disagree.
static void check_masked_decode() {
    struct Device : Resident {
        bool compact = false;
        int drafts = 0, full = 0, shortlists = 0;
        std::vector<float> logits = std::vector<float>(8 * vocab);
        bool supports_shortlists() const override { return compact; }
        void tier(bool) override {}
        void checkpoint(int, int, bool) override {}
        void stash(int, int) override {}
        const float *run(Pass pass, std::span<const Input> rows, int) override {
            if (pass == Pass::prefill)
                return nullptr;
            for (size_t i = 0; i < rows.size(); ++i) {
                int pos = rows[i].pos + (pass == Pass::draft);
                int id = 100 + pos;
                if (pass == Pass::draft && ++drafts % 3 == 0)
                    id = 999;
                auto *row = logits.data() + i * vocab;
                if (rows.front().compact) {
                    ++shortlists;
                    for (int tile = 0; tile < 2 * tiles; ++tile) {
                        Candidate c{tile ? -100.f : 100.f, tile ? 3000 + tile : id};
                        std::memcpy(row + tile * keep * 2, &c, sizeof(c));
                    }
                } else {
                    ++full;
                    std::fill_n(row, vocab, -100.f);
                    row[id] = 100.f;
                    row[1000 + pos] = 50.f;
                }
            }
            return logits.data();
        }
    };
    for (bool compact : {false, true}) {
        Device gpu;
        gpu.compact = compact;
        Scheduler scheduler(gpu, 1, false);
        for (bool rejection : {false, true})
            for (int phase = 0; phase < 6; ++phase) {
                auto j = std::make_shared<Job>();
                j->prompt = {1};
                j->count = 23;
                j->sampling.rejection = rejection;
                j->sampling.temperature = phase % 2 ? .7f : 0;
                j->sampling.top_k = 1;
                if (!compact) {
                    j->sampling.repetition = 1.1f;
                    j->sampling.frequency = .2f;
                }
                auto masked = [phase](int i) { return i && (phase + i) % 6 < 3; };
                int committed = 0;
                j->tool_step = [&](int) {
                    int i = ++committed;
                    return masked(i) ? std::vector<int>{500, 1000 + i} : std::vector<int>{};
                };
                require(scheduler.submit(j), "Mask test admission");
                int i = 0;
                for (;;) {
                    int token = j->read();
                    if (token == -1)
                        break;
                    if (token >= 0) {
                        require(token == (masked(i) ? 1000 : 100) + i, "Incorrect committed mask");
                        ++i;
                    }
                }
                require(i == j->count && committed == i && !j->failed, "Draft advanced mask state");
            }
        scheduler.stop();
        require(gpu.full && gpu.drafts && bool(gpu.shortlists) == compact &&
                    scheduler.stats.accepted && scheduler.stats.accepted < scheduler.stats.proposed,
                "Expected full logits and partial speculative acceptance");
    }
}
// Exercise slot reuse, proposal suffixes and fallback eligibility without a
// GPU. Repeated IDs straddle rank boundaries and include the last partial tile.
static void check_presence_dispatch() {
    struct Device : Resident {
        bool active = false;
        int drafts = 0, verified = 0;
        std::vector<float> scores = std::vector<float>(5 * vocab);
        bool supports_shortlists() const override { return true; }
        bool supports_presence() const override { return true; }
        bool supports_reduced_draft() const override { return true; }
        void tier(bool) override {}
        void checkpoint(int, int, bool) override {}
        void stash(int, int) override {}
        int token(int pos) const {
            constexpr int ids[] = {0, vocab / 2, vocab / 2 - 1, vocab - 1, vocab / 2, 0};
            return ids[pos % 6];
        }
        const float *run(Pass pass, std::span<const Input> rows, int) override {
            require(pass != Pass::prefill, "Unexpected one-token prefill");
            for (int i = 0; i < int(rows.size()); ++i) {
                const auto &x = rows[i];
                int pos = x.pos + int(pass == Pass::draft);
                require(x.compact == active && bool(x.presence) == active, "Wrong presence path");
                auto out = scores.data() + i * vocab;
                if (active) {
                    if (pass == Pass::draft)
                        ++drafts;
                    if (pass == Pass::verify) {
                        ++verified;
                        require(x.proposals == i, "Wrong target prefix");
                    }
                    PresenceMask expected{};
                    for (int j = 0; j < pos - x.proposals; ++j)
                        expected.add(token(j));
                    require(x.presence->amount == 1.5f &&
                                !std::memcmp(x.presence->bits, expected.bits, sizeof(expected.bits)),
                            "Prompt, speculative suffix or previous slot leaked into presence");
                    for (int j = 0; j < x.proposals; ++j)
                        require(x.ids[pos - j] == token(pos - j - 1), "Wrong draft suffix");
                    for (int t = 0; t < 2 * tiles; ++t) {
                        Candidate c{t ? -100.f : 100.f, t ? 5000 + t : token(pos)};
                        std::memcpy(out + t * keep * 2, &c, sizeof(c));
                    }
                } else {
                    std::fill_n(out, vocab, -100.f);
                    out[token(pos)] = 100.f;
                }
            }
            return scores.data();
        }
    } gpu;
    Scheduler server(gpu, 1, false);
    for (int mode : {0, 1, 2, 3, 4, 5, 6, 7, 0}) {
        auto j = std::make_shared<Job>();
        j->prompt = {111};
        j->ignore_eos = true;
        j->sampling = Sampling::qwen(false);
        j->sampling.top_k = 1;
        j->sampling.rejection = true;
        gpu.active = !mode || mode >= 6;
        auto copies = server.stats.copy_rounds.load();
        auto small = server.stats.draft_small_calls.load();
        if (!mode)
            j->sampling.draft_vocab = DraftVocab::full;
        j->sampling.history_copy = mode == 6;
        j->count = 48;
        if (mode == 1)
            j->sampling.frequency = .25f;
        if (mode == 2)
            j->sampling.repetition = 1.125f;
        if (mode == 3)
            j->sampling.top_k = 33;
        if (mode == 4)
            j->tool_step = [](int) { return std::vector<int>{}; };
        if (mode == 5)
            j->constrain = [](auto &, int) {};
        require(server.submit(j), "Presence test admission");
        int count = 0;
        for (;;) {
            int id = j->read();
            if (id == -1)
                break;
            if (id >= 0)
                require(id == gpu.token(count++), "Unexpected committed ID");
        }
        require(!j->failed && count == j->count, "Presence test failed");
        require((server.stats.copy_rounds > copies) == (mode == 6), "Wrong copy dispatch");
        require((server.stats.draft_small_calls > small) == (mode >= 6), "Wrong draft dispatch");
    }
    require(gpu.drafts && gpu.verified, "Missing speculative presence coverage");
}
static void check_draft_policy() {
    require(Sampling::qwen(false).draft_vocab == DraftVocab::adaptive &&
                Sampling::qwen(true).draft_vocab == DraftVocab::adaptive, "Default draft policy");
    for (auto mode : {DraftVocab::full, DraftVocab::small, DraftVocab::wide, DraftVocab::prompt,
                      DraftVocab::adaptive})
        require(parse_draft_vocab(draft_vocab_name(mode)) == mode, "Draft vocabulary round trip");
    DraftPolicy a, b;
    a.start({1, 2}, DraftVocab::full);
    require(a.head == DraftVocab::full, "Ignored full vocabulary override");
    a.start(std::vector<int>(64, 100000));
    b.start(std::vector<int>(64, 70000));
    require(a.head == DraftVocab::full && b.head == DraftVocab::wide, "Prompt coverage");
    a.start({1, 2, eos, vocab - 1, vocab / 2 - draft_tail});
    require(a.head == DraftVocab::small && !a.count, "Slot reuse or tail IDs");
    Distribution mixed{{2, 65536, 98304}, {.75, .99, 1.}};
    for (int i = 0; i < 7; ++i)
        a.observe(mixed);
    require(a.head == DraftVocab::small, "Changed within the update interval");
    a.observe(mixed);
    require(a.head == DraftVocab::wide, "Ignored mass in the middle band");
    for (int i = 0; i < 8; ++i)
        a.observe({{100001}, {1.}});
    require(a.head == DraftVocab::full && b.head == DraftVocab::wide, "Shared draft policy");
    for (int i = 0; i < 128; ++i)
        a.observe({{eos, 42}, {1., 2.}});
    require(a.head == DraftVocab::small && b.count == 0, "Failed to shrink or leaked history");
}
static void check_tool_schema() {
    auto schema = Json::parse(R"({
      "type":"object","additionalProperties":false,"required":["results","limit","unit"],
      "properties":{
        "results":{"type":"array","minItems":1,"maxItems":2,"items":{
          "type":"object","additionalProperties":false,"required":["label","id"],
          "properties":{"label":{"type":"string","minLength":1,"maxLength":3},
                        "id":{"type":"integer","const":7}}}},
        "limit":{"type":["number","null"],"minimum":0,"maximum":4},
        "unit":{"type":"string","enum":["ft","m"]}
      }})");
    auto validate = compile_tool_schema(schema, false);
    auto good = Json::parse(R"({"results":[{"id":7,"label":"猫"}],"limit":null,"unit":"m"})");
    validate(good);
    good["limit"] = 2.5;
    validate(good);
    auto reject = [](auto f, ToolError::Kind kind) {
        try {
            f();
        } catch (const ToolError &e) {
            require(e.kind == kind, "Wrong JSON Schema diagnostic");
            return;
        }
        throw std::runtime_error("Expected JSON Schema rejection");
    };
    for (auto patch : {R"({"unit":"ft2"})", R"({"limit":5})", R"({"limit":-1})",
                       R"({"limit":"2"})", R"({"extra":false})", R"({"results":[]})",
                       R"({"results":[{"label":"","id":7}]})", R"({"results":[{"label":"long","id":7}]})",
                       R"({"results":[{"label":"ok","id":6}]})", R"({"results":[{"label":"a","id":7,"x":0}]})"}) {
        auto bad = good;
        bad.update(Json::parse(patch));
        reject([&] { validate(bad); }, ToolError::type);
    }
    good["results"][0].erase("id");
    reject([&] { validate(good); }, ToolError::missing);
    schema["required"] = Json::array();
    reject([&] { compile_tool_schema(schema, false); }, ToolError::schema);
    compile_tool_schema(schema, true)(Json::object());
    schema["properties"]["limit"]["$ref"] = "unresolved";
    reject([&] { compile_tool_schema(schema, true); }, ToolError::schema);
}
static void check_engram_format() {
    auto reject = [](auto f) {
        try {
            f();
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("Expected invalid FP8 engram");
    };
    for (float bad : {0.f, -1.f, std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max()})
        reject([&] { EngramDecoder decoder(bad); });
    EngramDecoder decoder(1.f);
    Row expanded;
    PackedRow input;
    for (int sign : {0, 128}) {
        for (int i = 0; i < 127; ++i)
            input[i] = sign + i;
        input.back() = sign;
        decoder.expand(input, expanded);
        float value = 0;
        for (int i = 0; i < 127; ++i) {
            // Walk the representable values by their spacing, including subnormals.
            if (i)
                value += std::ldexp(1.f, std::max(1, (i - 1) / 8) - 10);
            require(std::bit_cast<float>(uint32_t(expanded[i]) << 16) == (sign ? -value : value),
                    "E4M3 decoding");
        }
        require(expanded.back() == sign * 256 && value == 448.f, "Signed zero or FP8 limit");
        input.back() = sign + 127;
        reject([&] { decoder.expand(input, expanded); });
    }
    // 1.5 times two adjacent BF16 scales, halfway between BF16 results.
    require(EngramDecoder(129.f / 128).values[0x3c] == 0x3fc2 &&
                EngramDecoder(131.f / 128).values[0x3c] == 0x3fc4,
            "FP8 scaling must round ties to even");
    constexpr auto fp8 = EngramFormat::fp8;
    require(Cache::row_count(19531, fp8) < Cache::domain &&
                Cache::row_count(19532, fp8) == Cache::domain &&
                Cache::row_count(Cache::max_mib, fp8) == Cache::domain &&
                Cache::row_count(1, EngramFormat::bf16) == 4096,
            "Engram capacity boundary");
    reject([&] { Cache::row_count(0, fp8); });
    reject([&] { Cache::row_count(Cache::max_mib + 1, fp8); });
    reject([&] { Cache invalid(1, EngramFormat::bf16, false, true); });
    reject([&] { Cache invalid(Cache::max_mib, fp8, false, true); });
    Cache packed(1, fp8);
    require(packed.capacity() == 8192 && packed.fp8(), "Packed cache size");
    for (unsigned i = 0; i < 8; ++i)
        packed.lookup(i * 1024, [&](PackedRow &row) { row.fill(i); });
    reject([&] {
        packed.lookup(8192, [](PackedRow &) { throw std::runtime_error("Read failed"); });
    });
    require(!packed.contains(8192) && packed.contains(0), "Failed read changed victim");
    packed.lookup(0, [](PackedRow &) { throw std::runtime_error("Missing packed row"); });
    packed.lookup(8192, [](PackedRow &row) { row.fill(42); });
    require(!packed.contains(1024) && packed.contains(8192) && packed.contains(0) &&
                packed.hits == 1 && packed.misses == 9,
            "Packed LRU");
}
static void check_hot_directory() {
    for (size_t mib : {0, 1, 32, 670, 928, 2048, 3341}) {
        auto rows = packed_slots(mib);
        auto used = rows * (sizeof(PackedRow) + sizeof(uint32_t));
        require(rows % 32 == 0 && used <= (mib << 20) &&
                    (mib << 20) - used < 32 * (sizeof(PackedRow) + sizeof(uint32_t)),
                "Packed GPU tags overlap rows or exceed budget");
    }
    require(!hot_extra_budget(0, false) && !hot_extra_budget(415, false) &&
                !hot_extra_budget(447, false) && hot_extra_budget(448, false) == 32 &&
                hot_extra_budget(465, false) == 32 && hot_extra_budget(1358, false) == 928 &&
                !hot_extra_budget(1024, true) && hot_extra_budget(1358, true) == 288 &&
                hot_extra_budget(16384, false) == 2048, "GPU headroom");
    HotDirectory dir;
    dir.reset(4);
    dir.begin();
    for (int k = 0; k < 4; ++k)
        require(dir.lookup(k).slot == k, "Unexpected empty way");
    require(dir.lookup(1).hit && dir.lookup(4).slot == -1, "Pinned way overwritten");
    dir.begin();
    require(dir.lookup(0).hit && dir.lookup(4).slot == 1 && dir.occupied == 4,
            "Wrong GPU replacement");
    dir.epoch = UINT32_MAX;
    dir.begin();
    require(!dir.lookup(4).hit && dir.occupied == 1, "Stale epoch");
    std::mt19937 rng(784);
    for (size_t n : {0, 4, 8, 256, 1024, 32768, 2048}) {
        dir.reset(n);
        std::vector<uint32_t> gpu(n, UINT32_MAX);
        for (int pass = 0; pass < 64; ++pass) {
            dir.begin();
            std::vector<std::pair<int, uint32_t>> window;
            for (int i = 0; i < chunk_rows * 16; ++i) {
                uint32_t id = rng() % (i % 3 ? 128 : Cache::domain);
                auto [slot, hit] = dir.lookup(id);
                if (slot < 0) {
                    require(!hit, "Invalid spill");
                    continue;
                }
                require(size_t(slot) < n && hit == (gpu[slot] == id), "Wrong hot tag");
                gpu[slot] = id;
                window.emplace_back(slot, id);
            }
            for (auto [slot, id] : window)
                require(gpu[slot] == id, "Aliased pending transfer");
            require(dir.occupied == n - std::count(gpu.begin(), gpu.end(), UINT32_MAX),
                    "Occupancy drift");
        }
    }
}
static void check_image_codecs() {
    // The standalone build selects each decoder individually. Check all
    // three with the same solid red 32x32 fixture, including RGB resize.
    for (auto url : {
             "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR42u3NQQ0"
             "AAAgEoNP+nTWFDzcoQE1udQQCgUAgEAgEAsGTYAGjxAE/G/Q2tQAAAABJRU5ErkJggg==",
             "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDB"
             "kSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjI"
             "yMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAgACADASIAAhEB"
             "AxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAb/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFgEBAQEAAAAAAAAAA"
             "AAAAAAAAAYH/8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAwDAQACEQMRAD8AiwEy3EAAAAAB/9k=",
             "data:image/webp;base64,UklGRkwAAABXRUJQVlA4IEAAAABwAwCdASogACAAPm00lkekIyIhKAgAgA2JZQ"
             "DKLoB+AABBlBAA/vCbQ//ILlhdcjX/8gP+QH/ID/+PfYwoMAAA",
         }) {
        auto rgb = decode_image(image_data(url, Settings{}));
        require(rgb.h == 256 && rgb.w == 256 && rgb.data[0] > 240 && rgb.data[1] < 16 &&
                    rgb.data[2] < 16, "Image decoder or resize unavailable");
    }
}

int main() {
    check_image_codecs();
    check_hot_directory();
    check_engram_reader();
    check_engram_format();
    check_tool_schema();
    check_sampler();
    check_masked_decode();
    check_presence_dispatch();
    check_draft_policy();
    check_chat_reuse();
    for (bool extended : {false, true}) {
        check_pressure(false, extended);
        check_pressure(true, extended);
    }
    {
        require(!use_long_kv(limit, false) && !use_long_kv(limit, true) &&
                    use_long_kv(limit + 1, true) && use_long_kv(long_limit, true),
                "Whole-request KV precision selection");
        for (auto [length, allowed] : {std::pair{limit + 1, false}, std::pair{long_limit + 1, true}}) {
            bool rejected = false;
            try {
                use_long_kv(length, allowed);
            } catch (const std::runtime_error &) {
                rejected = true;
            }
            require(rejected, "Context cap must fail closed");
        }
    }
    {
        Score score{{0, 1, eos}};
        std::vector<float> logits(vocab, 10000.f);
        require(score.observe(logits.data()) == 0 && score.observe(logits.data()) == 1,
                "Scoring must return teacher tokens");
        require(score.correct == 1 && std::abs(score.nll - 2 * std::log(double(vocab))) < 1e-9,
                "Stable uniform log probabilities and deterministic ties");
        logits[eos] += 100;
        require(score.observe(logits.data()) == eos && score.correct == 2 && score.observed == 3,
                "Special tokens count in teacher forcing");
        Score invalid{{0}};
        logits[15] = std::numeric_limits<float>::quiet_NaN();
        bool rejected = false;
        try {
            invalid.observe(logits.data());
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected && !invalid.observed, "Nonfinite logit must fail without advancing");
    }
    {
        for (int cap : {512, 1024, 2048}) {
            require(server_extent(8192, 20000, 0, cap) == cap &&
                        server_extent(8192, 20000, cap, cap) == cap &&
                        server_extent(8192, 20000, 2 * cap, cap) == 2 * cap &&
                        server_extent(8192, 20000, 8192, cap) == 8192 &&
                        server_extent(8192, 20000, 3104, cap) == 2048,
                    "Initial prefill graph ramp");
            PrefixCheckpoints limited;
            BatchItem short_job, long_job;
            short_job.salt = long_job.salt = "same";
            short_job.prompt.resize(cap + 1, 11);
            long_job.prompt.resize(8193, 11);
            limited.record_server(cap, cap + 1, cap, 8192);
            require(limited.length(limited.match(short_job, long_job, 8192, true, false, cap)) == cap,
                    "First graph compatible after ramp");
        }
        require(tensor_extent(8192, 8192, 0, false) == 8192, "Single graph");
        require(tensor_extent(8192, 8192, 0, true) == 4096, "Interior checkpoint");
        require(tensor_extent(8192, 8192, 4096, true) == 4096, "Final graph");
        require(!tensor_extent(8192, 95, 64, true) && tensor_extent(8192, 125, 64, true) == 32,
                "Small tail");
        require(server_extent(8192, 32, 0) == tail_rows && server_extent(8192, 96, 64) == 32 &&
                    server_extent(0, 96, 64) == tail_rows && server_extent(8192, 97, 65) == tail_rows,
                "Aligned Tensor Core tail and scalar fallback");
        PrefixCheckpoints cache;
        BatchItem a, b;
        a.salt = b.salt = "same";
        a.prompt.resize(1537, 3);
        b.prompt.resize(1601, 3);
        cache.record(1024, 1537, true);
        cache.record(1536, 1537, true);
        require(cache.length(cache.match(a, b, 8192)) == 1536, "Same graph partition");
        b.prompt.resize(2150, 3);
        require(cache.match(a, b, 8192) < 0, "Incompatible GEMM width");
    }
    {
        PrefixCheckpoints prefix;
        BatchItem a;
        a.prompt.resize(129, 7);
        a.salt = "one";
        for (int i = 1; i < 129; i++)
            require((prefix.record(i, 129) >= 0) == (i % 32 == 0), "Prefix boundary");
        require(prefix.length(prefix.match(a, a)) == 128, "Identical prompt");
        BatchItem b = a;
        b.prompt.back()++;
        require(prefix.length(prefix.match(a, b)) == 96, "Changed MTP successor");
        b.prompt.resize(96);
        require(prefix.length(prefix.match(a, b)) == 64, "Shorter prompt needs final token");
        require(prefix.length(prefix.match(a, a)) == 64, "Stale suffix must stay invalid");
        b.salt = "two";
        require(prefix.match(a, b) == -1, "Different salts");
        require(prefix.record(32, 33) >= 0 && prefix.record(32, 33) < 0, "Duplicate checkpoint");
        a.salt.clear();
        require(prefix.match(a, a) == -1, "Missing salt disables reuse");
        require(prefix.record(32, 32) < 0 && prefix.record(64, 63) < 0, "No saved output tokens");
        for (int n = 33; n < 1024; n += 3) {
            for (int i = 32; i < n; i += 32)
                prefix.record(i, n);
            a.prompt.resize(n, 7);
            a.salt = "set";
            require(prefix.length(prefix.match(a, a)) == (n - 1) / 32 * 32,
                    "Latest checkpoint retained");
        }
    }
    {
        require(server_extent(8192, 8, 0) == 4 && server_extent(8192, 8, 4) == 3 &&
                    server_extent(8192, 8, 7) == 0 && server_extent(0, 8, 0) == 1,
                "Grouped short tail");
        PrefixCheckpoints prefix;
        BatchItem a;
        a.salt = "shared";
        a.prompt.resize(16384, 4);
        prefix.record_server(8192, 16384, 8192, 8192);
        prefix.record_server(16384, 16384, 8192, 8192);
        auto restored = [&](const BatchItem &b) {
            return prefix.length(prefix.match(a, b, 8192, true, true));
        };
        require(restored(a) == 16384, "Terminal checkpoint");
        auto b = a;
        b.prompt.push_back(5);
        require(restored(b) == 16384, "Terminal append");
        b.prompt[16383]++;
        require(restored(b) == 8192, "Changed final group");
        require(restored(a) == 8192, "Stale terminal checkpoint");
        a.prompt.resize(73);
        b = a;
        b.prompt.resize(100, 4);
        prefix.record_server(64, 73, 64, 8192);
        prefix.record_server(72, 73, 8, 8192);
        require(prefix.length(prefix.match(a, a, 8192, true)) == 72, "Tail replay");
        require(prefix.length(prefix.match(a, b, 8192, true)) == 64, "Tail shape changed");
    }
    {
        // Keep full successor-inclusive prefixes as an independent oracle.
        // Only the lengths are available to the real device snapshot planner.
        PrefixCheckpoints checkpoints;
        std::array<std::vector<int>, PrefixCheckpoints::slots> saved;
        BatchItem previous;
        std::mt19937 rng(348);
        int hits = 0;
        for (int i = 0; i < 3000; ++i) {
            BatchItem current;
            current.salt = i % 11 == 0 ? "" : i % 7 == 0 ? "b" : "a";
            size_t same = previous.prompt.empty() ? 0 : rng() % (previous.prompt.size() + 1);
            current.prompt.assign(previous.prompt.begin(), previous.prompt.begin() + same);
            current.prompt.resize(1 + rng() % 600);
            for (size_t j = same; j < current.prompt.size(); ++j)
                current.prompt[j] = rng() % 15;
            int expected = 0;
            for (auto &prefix : saved) {
                if (current.salt.empty() || previous.salt != current.salt ||
                    prefix.size() > current.prompt.size() ||
                    !std::equal(prefix.begin(), prefix.end(), current.prompt.begin()))
                    prefix.clear();
                expected = std::max(expected, int(prefix.size()) - 1);
            }
            int match = checkpoints.match(previous, current);
            require(checkpoints.length(match) == expected, "Incorrect reused prefix after branch");
            if (match >= 0) {
                require(saved[match].size() == size_t(expected + 1), "Stale snapshot slot");
                ++hits;
            }
            if (!current.salt.empty())
                for (int pos = expected + chunk_rows; pos < int(current.prompt.size());
                     pos += chunk_rows) {
                    int slot = checkpoints.record(pos, current.prompt.size());
                    if (slot >= 0)
                        saved.at(slot).assign(current.prompt.begin(), current.prompt.begin() + pos + 1);
                }
            previous = std::move(current);
        }
        require(hits > 500, "Insufficient hits in branch test");
    }
    {
        using Channel = ChatOutput::Channel;
        for (bool enabled : {false, true}) {
            ChatOutput output(enabled);
            auto private_token = enabled ? Channel::reasoning : Channel::ignored;
            require(
                output.push(think_close) == Channel::ignored && output.push(7) == Channel::answer &&
                    output.push(think_open) == Channel::ignored && output.push(9) == private_token &&
                    output.push(think_close) == Channel::ignored &&
                    output.push(11) == Channel::answer && output.push(think_open) == Channel::ignored &&
                    output.push(im_end) == Channel::ignored && output.push(12) == Channel::ignored &&
                    output.thinking,
                "Unexpected reasoning or continuation after stop");
        }
    }
    std::vector<int> orig(55);
    std::iota(orig.begin(), orig.end(), 11);
    PromptLookup lookup(orig);
    auto ids = orig;
    ids.insert(ids.end(), orig.begin() + 3, orig.begin() + 19);
    require(lookup.continuation(ids, 3) == 19, "Prompt match");
    ids.back()++;
    require(lookup.continuation(ids, 3) == -1, "Spurious lookup");
    require(lookup.continuation(orig, 1) == -1, "Prompt boundary");
    ids.assign(orig.begin(), orig.end() - 1);
    require(lookup.continuation(ids, 2) == -1, "Insufficient prompt suffix");
    require(PromptLookup({}).continuation(orig, 2) == -1, "Short prompt");
    DraftWindow policy;
    for (int i = 0; i < 23; i++)
        policy.observe(0);
    require(policy.depth == 4, "Premature probe adjustment");
    policy.observe(0);
    require(policy.depth == 1, "Initial depth reduction");
    for (int i = 0; i < 127; i++)
        policy.observe(1);
    require(policy.depth == 1, "Premature depth increase");
    policy.observe(1);
    require(policy.depth == 2, "Depth increase");
    for (int i = 0; i < 128; i++)
        policy.observe(i < 30);
    require(policy.depth == 2, "Hysteresis");
    Hash h{{1, 2, 3}, {}, {}};
    h.sizes.fill(101);
    require(h(2, 3, 4)[0] == 4 && h(2, 3, 4)[8] == 8, "N-grams");
    require(h(3, eos, 7) == h(3, eos, 88), "EOS leak");
    // Compare each lookup and exact victim choice with a plain LRU list.
    {
        CacheSet<uint8_t> narrow;
        CacheSet<uint32_t> wide;
        std::vector<int> recent;
        std::mt19937 gen(42);
        for (int i = 0; i < 100000; ++i) {
            int tag = gen() % 31 + 1;
            auto it = std::find(recent.begin(), recent.end(), tag);
            int slot = narrow.find(tag);
            require((slot >= 0) == (it != recent.end()) && slot == wide.find(tag),
                    "Packed engram hit mismatch");
            if (slot < 0) {
                slot = narrow.victim();
                require(slot == wide.victim(), "Metadata size changed LRU order");
                if (recent.size() == 8) {
                    require(narrow.find(recent.back()) == slot, "Incorrect LRU eviction");
                    recent.pop_back();
                }
            } else
                recent.erase(it);
            narrow.touch(slot, tag);
            wide.touch(slot, tag);
            recent.insert(recent.begin(), tag);
        }
    }
    {
        Cache protected_cache(1, EngramFormat::bf16, true);
        auto load = [&](unsigned i) {
            return protected_cache.lookup(i * 512, [&](Row &r) { r.fill(i); })[0];
        };
        for (unsigned i = 0; i < 5; ++i)
            require(load(i) == i && load(i) == i, "Promote hot row");
        for (unsigned i = 5; i < 64; ++i)
            require(load(i) == i, "Cold scan");
        require(!protected_cache.contains(0), "Fifth promotion must demote the oldest");
        for (unsigned i = 1; i < 5; ++i)
            require(protected_cache.contains(i * 512), "Lost hot row during scan");
    }
    Cache cache(1);
    auto access = [&](int i) {
        auto &r = cache.lookup(i * 512, [&](Row &row) { row.fill(i); });
        require(r[0] == i && r.back() == i, "Row mismatch");
    };
    for (int i = 0; i < 8; i++)
        access(i);
    access(0);
    access(8);
    access(0);
    access(1);
    require(cache.hits == 2 && cache.misses == 10, "Set LRU");
    std::vector<float> logits{2, 3, 3};
    require(sample(logits, {}, 0) == 1, "Greedy tie");
    require(sample(logits, {1, 1, 2}, 0.8) == 2, "Top-k");
    require(sample(logits, {1, 0.4, 2}, 0.8) == 1, "Nucleus");
    auto filtered = Sampling::qwen(true);
    filtered.min_p = .5;
    filtered.top_k = 3;
    auto ties = distribution(logits, filtered);
    require(ties.ids == std::vector<int>({1, 2}), "Relative probability filter");
    auto penalized = Sampling::qwen(false);
    std::vector<float> values{2, 3, -1};
    std::map<int, int> committed{{0, 1}};
    int pending[] = {0, 2, 2};
    penalized.penalize(values, committed, pending, 3);
    require(values == std::vector<float>({.5, 3, -2.5}) && committed.size() == 1 &&
                committed.at(0) == 1, "Presence penalty or draft rollback");
    // A mix of ties, negative values, high IDs and winners from one tile.
    std::array<Candidate, 2 * shortlist> runs;
    std::vector<float> all(runs.size());
    for (int i = 0; i < int(runs.size()); i++) {
        all[i] = i / keep == 71 ? float(i % keep) : float((i * 37) % 41 - 20);
        runs[i] = {all[i], i};
    }
    for (auto it = runs.begin(); it != runs.end(); it += keep)
        std::stable_sort(it, it + keep, [](Candidate a, Candidate b) { return a.value > b.value; });
    for (Sampling cfg : {Sampling{}, Sampling{1, .95, 20}, Sampling{.7, 1, 32}, filtered}) {
        auto merged = merge_tiles(runs.data(), cfg), ref = distribution(all, cfg);
        require(merged.ids == ref.ids && merged.cdf == ref.cdf, "Shortlist merge");
    }
    runs[2 * shortlist - keep].value = std::numeric_limits<float>::quiet_NaN();
    bool failed = false;
    try {
        merge_tiles(runs.data(), {});
    } catch (const std::runtime_error &) {
        failed = true;
    }
    require(failed, "Invalid tile ignored");
    // Enumerate equally weighted draft, acceptance and correction draws.
    // q=(1/2,1/4,1/4,0), p=(1/4,1/4,0,1/2). Check every outcome.
    Distribution q{{0, 1, 2}, {2, 3, 4}}, p{{0, 1, 3}, {1, 2, 4}};
    int counts[4]{};
    for (int d = 0; d < 4; d++)
        for (int a = 0; a < 4; a++)
            for (int r = 0; r < 4; r++)
                ++counts[verify_sample(q.draw((d + .5) / 4), q, p, (a + .5) / 4, (r + .5) / 4)];
    require(counts[0] == 16 && counts[1] == 16 && counts[2] == 0 && counts[3] == 32, "Residual law");
    require(verify_sample(2, q, q, .99, .3) == 2, "Identical distributions");
    Distribution correction{{0, 1, 3}, {1, 4, 8}};
    require(verify_sample(2, q, correction, .8, 0) == 1 && verify_sample(2, q, correction, .8, .6) == 3,
            "Residual support");
    std::cout << "ok\n";
}
