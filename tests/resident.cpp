#include "scheduler.hpp"
#include "draft_policy.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <toml++/toml.hpp>
using namespace cordite;
static std::vector<int> collect(std::shared_ptr<Job> j) {
    std::vector<int> out;
    while (true) {
        int id = j->read();
        if (id == -1)
            break;
        if (id >= 0)
            out.push_back(id);
    }
    require(!j->failed, "Generation failure");
    return out;
}
// Compare every target logit before sampling. Repeated tokens exercise both
// shared engram rows and equal tokens with different predecessor histories.
static void check_widths(Resident &gpu) {
    std::array<std::array<int, 9>, 8> ids;
    std::array<Input, 8> rows;
    std::array<std::vector<float>, 8> control;
    for (int i = 0; i < 8; i++) {
        int slot = (5 * i + 3) % 8;
        ids[i] = {1000 + i % 6, 1234, 5678, 43, 55, 145, 258, 368, 79};
        rows[i] = {slot, slot * 128, 0, 0, ids[i].data(), 9, {}, {}};
        gpu.checkpoint(slot, -1, false);
        for (int pos = 0; pos < 9; pos++) {
            rows[i].pos = pos;
            auto scores = gpu.run(Pass::decode, {&rows[i], 1});
            control[i].insert(control[i].end(), scores, scores + vocab);
        }
        for (auto v : control[i])
            require(std::isfinite(v), "Nonfinite serial logit");
    }
    for (int width : {2, 3, 4, 5, 6, 7, 8}) {
        auto batch = std::span(rows).first(width);
        for (auto &x : batch)
            gpu.checkpoint(x.slot, -1, false);
        for (int pos = 0; pos < 9; pos++) {
            for (auto &x : batch) {
                x.pos = pos;
                if (pos == 4 || pos == 6 || pos == 7 || pos == 8) {
                    // First move to a disjoint span, then overlap in both directions.
                    int next = x.slot * 128 + (pos == 4 ? 32 : pos == 6 ? 36 : pos == 7 ? 32 : 0);
                    require(gpu.move_kv(x.base, next, (pos + 3) / 4 * 4), "KV move failed");
                    x.base = next;
                }
            }
            auto scores = gpu.run(Pass::decode, batch);
            for (int i = 0; i < width; i++)
                require(!std::memcmp(scores + i * vocab, control[i].data() + pos * vocab,
                                     vocab * sizeof(float)), "Batched target logit mismatch");
        }
    }
    std::cout << "Matched all 315 target vectors after KV moves at widths 2 through 8" << std::endl;
}
// Hold the target history fixed while replaying checkpoints on both sides of
// the sparse attention budget and the largest prefill graph. Then exercise
// drafting and full-vocabulary decoding with the same target random draws.
static void check_inference(Scheduler &server, const Tokenizer &tok) {
    constexpr int steps = 13;
    auto suffix = tok.encode("\nExplain why a queue might return the wrong item.\n");
    std::vector<float> control(size_t(steps) * vocab);
    for (int n : {2047, 2048, 2049, 2051, 2052, 2080, 8191, 8192, 8193, 8195, 8196, 8224, 16385}) {
        std::vector<int> prompt;
        for (int i = 0; int(prompt.size()) < n; ++i) {
            auto line = tok.encode("Job " + std::to_string(i) + " entered queue " +
                                   std::to_string(i * 17 % 13) + ".\n");
            prompt.insert(prompt.end(), line.begin(), line.end());
        }
        prompt.resize(n - suffix.size());
        prompt.insert(prompt.end(), suffix.begin(), suffix.end());
        auto request = [&] {
            auto job = std::make_shared<Job>();
            job->prompt = prompt;
            job->salt = "parity-" + std::to_string(n);
            job->ignore_eos = true;
            return job;
        };
        for (bool replay : {false, true}) {
            auto j = request();
            j->count = steps;
            int rows = 0;
            j->constrain = [&](std::vector<float> &scores, int step) {
                require(step == rows && step < steps && scores.size() == vocab, "Invalid score row");
                ++rows;
                auto ref = control.data() + size_t(step) * vocab;
                if (replay)
                    require(!std::memcmp(ref, scores.data(), vocab * sizeof(float)),
                            "Prefix reuse changed target logits");
                else {
                    require(std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); }),
                            "Nonfinite target logits");
                    std::copy(scores.begin(), scores.end(), ref);
                }
                std::fill(scores.begin(), scores.end(), -100.f);
                scores[prompt[step]] = 100.f;
            };
            require(server.submit(j), "Teacher admission");
            auto out = collect(j);
            require(rows == steps && out.size() == steps && std::equal(out.begin(), out.end(), prompt.begin()),
                    "Incomplete teacher replay");
            require((j->cached > 0) == replay, "Unexpected cache coverage");
        }
        auto sample = [&](bool draft) {
            auto j = request();
            j->count = 128;
            j->sampling = Sampling::qwen(true);
            j->sampling.seed = 113;
            j->sampling.depth = 0;
            j->sampling.staged = true;
            j->sampling.rejection = false;
            if (!draft)
                j->constrain = [](std::vector<float> &, int) {};
            auto rounds = server.stats.rounds.load();
            require(server.submit(j), "Sample admission");
            auto out = collect(j);
            require(j->cached > 0 && int(out.size()) == j->count &&
                        (server.stats.rounds.load() > rounds) == draft,
                    "Wrong decode path");
            return out;
        };
        auto direct = sample(false);
        require(sample(true) == direct, "Drafting changed direct target draws");
        std::cout << "prompt=" << n << " matched rows=" << steps << " draws=" << direct.size() << std::endl;
    }
}
// Compare the complete generated stream to CPU presence penalties with the
// same rejection sampler, RNG, causal history and prefix checkpoints.
static void check_presence(Scheduler &server, const Tokenizer &tok) {
    auto text = tok.encode("Write the same two sentences again in French and English.\n");
    std::vector<int> prompt;
    while (prompt.size() < 2049)
        prompt.insert(prompt.end(), text.begin(), text.end());
    prompt.resize(2049);
    for (int mode = 0; mode < 5; ++mode) {
        auto run = [&](bool control) {
            auto job = std::make_shared<Job>();
            job->prompt = prompt;
            job->salt = "presence";
            job->count = 192;
            job->ignore_eos = true;
            auto &s = job->sampling;
            s = Sampling::qwen(false);
            // Isolate the penalty implementation from proposal changes.
            s.draft_vocab = DraftVocab::full;
            s.seed = 97 + mode;
            s.depth = 0;
            s.staged = true;
            s.rejection = mode != 3;
            if (mode == 1)
                s.presence = -.75f;
            if (mode == 2)
                s.temperature = 0;
            if (mode == 4) {
                s.top_k = 32;
                s.min_p = .05f;
            }
            // An inert tool callback keeps the original full-logit route.
            if (control)
                job->tool_step = [](int) { return std::vector<int>{}; };
            auto rounds = server.stats.rounds.load();
            require(server.submit(job), "Presence admission");
            auto ids = collect(job);
            require(int(ids.size()) == job->count && server.stats.rounds > rounds,
                    "Incomplete speculative presence test");
            return ids;
        };
        auto cpu = run(true);
        require(cpu == run(false), "GPU presence changed seeded output");
    }
    std::cout << "Matched 960 seeded draws with GPU presence" << std::endl;
}
// Compare the filtered proposal law against full BF16 projection followed
// by CPU masking. Reuse the same target hidden state for every draft.
static void check_heads(Resident &gpu) {
    std::array<int, 2> ids{1234, 21};
    Input x{0, 0, 0, 0, ids.data(), 2, {}, {}};
    PresenceMask mask{};
    for (int id = 0; id < vocab; id += 3)
        mask.add(id);
    auto prefs = Sampling::qwen(true);
    prefs.top_k = keep;
    for (int token : {0, 65535, 98304, vocab / 2 - 1, vocab / 2, vocab - 1}) {
        ids[1] = token;
        x.compact = false;
        x.presence = nullptr;
        gpu.checkpoint(0, -1, false);
        gpu.run(Pass::decode, {&x, 1});
        gpu.stash(0, 0);
        auto raw = gpu.run(Pass::draft, {&x, 1}, 8);
        std::vector<float> all(raw, raw + vocab);
        for (int width : {draft_small, draft_wide}) {
            x.draft_head = width == draft_small ? DraftVocab::small : DraftVocab::wide;
            x.compact = true;
            for (float penalty : {0.f, 1.5f, -.7f}) {
                if (penalty && !gpu.supports_presence())
                    continue;
                mask.amount = penalty;
                x.presence = penalty ? &mask : nullptr;
                auto scores = all;
                for (int id = 0; id < vocab; ++id) {
                    if (id >= 2 * width && !DraftPolicy::tail(id))
                        scores[id] = -1.e30f;
                    else if (id % 3 == 0)
                        scores[id] -= penalty;
                }
                auto ref = distribution(scores, prefs);
                auto result = merge_tiles(gpu.run(Pass::draft, {&x, 1}, 8), prefs);
                require(result.ids == ref.ids && result.cdf == ref.cdf, "Draft head mismatch");
            }
        }
    }
    std::cout << "Matched compact proposal distributions" << std::endl;
}
int main(int argc, char **argv) {
    auto cfg = toml::parse_file(argc > 1 ? argv[1] : "local.toml");
    auto dir = cfg["model"].value<std::string>().value();
    Catalog primary(dir);
    Model m(primary, true);
    bool local_draft = argc == 3 && std::string(argv[2]) == "--local-draft";
    if (local_draft) {
        cfg.insert_or_assign("engram_stage", false);
        cfg.insert_or_assign("engram_prefetch", false);
    }
    auto table = Engrams::from_config(primary, cfg, 128);
    Tokenizer tok(dir);
    if (local_draft) {
        ExecutionOptions options;
        options.presence_top = options.reduced_draft = true;
        auto gpu = resident(m, table, 2, true, false, 0, false, false, options);
        check_heads(*gpu);
        return 0;
    }
    if (argc == 3 && std::string(argv[2]) == "--inference") {
        auto flag = [&](const char *key) { return cfg["server"][key].value_or(false); };
        ExecutionOptions options{flag("group_verify"), flag("shard_draft"), flag("prepare_prefill"),
                                 flag("direct_top"), flag("pool_only")};
        options.stripe_mix = flag("stripe_mix");
        options.scan_index = flag("scan_index");
        options.batch_select = flag("batch_select");
        options.presence_top = cfg["server"]["presence_top"].value_or(true);
        options.group_decode = cfg["server"]["group_decode"].value_or(true);
        options.reduced_draft = parse_draft_vocab(cfg["server"]["draft_vocab"].value_or("adaptive")) !=
                                DraftVocab::full;
        auto gpu = resident(m, table, 8, false, true, 0, false, true, options);
        require(gpu->tensor_rows() == 8192, "Expected full prefill graphs");
        if (options.reduced_draft) {
            check_heads(*gpu);
            check_widths(*gpu);
            gpu->tier(true);
            check_heads(*gpu);
            check_widths(*gpu);
            gpu->tier(false);
        }
        Scheduler server(*gpu, 8, true, &table.cache);
        check_inference(server, tok);
        if (options.presence_top)
            check_presence(server, tok);
        return 0;
    }
    bool sharded = argc > 2 && std::string(argv[2]) == "--shard-hot";
    auto gpu = resident(m, table, 8, false, true, 1024, sharded);
    require(gpu->hot.sharded == sharded, "Unexpected cache mode");
    check_widths(*gpu);
    gpu->tier(true);
    check_widths(*gpu);
    gpu->tier(false);
    Scheduler server(*gpu, 8, true);
    if (argc > 2 && std::string(argv[2]) == "--growth") {
        // Start in BF16 with only one position left. Crossing into the
        // long tier must preserve the stream and match fresh E5M2 replay.
        auto j = std::make_shared<Job>();
        j->prompt.assign(limit - 1, 1000);
        j->unbounded = j->ignore_eos = true;
        int emitted = 0;
        j->advance = [&](int) { return ++emitted == 12; };
        require(server.submit(j), "Boundary submission");
        auto crossing = collect(j);
        require(crossing.size() == 12 && j->sampling.long_kv && server.stats.rebuilds == 1 &&
                    server.stats.replayed == limit && server.stats.requests == 1,
                "Lost or duplicated tokens during tier switch");
        auto control = std::make_shared<Job>();
        control->prompt = j->prompt;
        control->prompt.push_back(crossing.front());
        control->count = 11;
        control->ignore_eos = true;
        require(server.submit(control), "Long control submission");
        auto fresh = collect(control);
        require(fresh.size() == 11 && std::equal(fresh.begin(), fresh.end(), crossing.begin() + 1),
                "Continuation drift after long-tier replay");
        std::cout << "BF16 to E5M2 crossing matched fresh long replay" << std::endl;
    }
    // Adjacent live allocations force at least one continuation to move.
    // Keep the same stream and verify the exact number of committed tokens.
    auto before = server.stats.rebuilds.load();
    auto moves = server.stats.moves.load();
    std::vector<std::shared_ptr<Job>> growing;
    for (int i = 0; i < 3; ++i) {
        auto j = std::make_shared<Job>();
        j->prompt = {1000 + i, 1234, 456};
        j->count = 1100;
        j->ignore_eos = true;
        require(server.submit(j), "Growing submission failed");
        growing.push_back(j);
    }
    for (auto &j : growing)
        require(collect(j).size() == 1100 && !j->sampling.long_kv, "Growth lost a token");
    require(server.stats.rebuilds == before && server.stats.moves > moves && !server.stats.waiting,
            "Expected same-tier relocation without replay");
    std::cout << "Three simultaneous growing streams passed" << std::endl;
    auto request = [&](int i) {
        auto j = std::make_shared<Job>();
        for (int k = 0; k < 384 + i; k++)
            j->prompt.push_back(1000 + (i * 57 + k * 109) % 30000);
        auto tail = tok.encode("\nWrite a story set in a mountain village. Chapter One");
        j->prompt.insert(j->prompt.end(), tail.begin(), tail.end());
        j->count = 64;
        j->sampling.temperature = 1;
        j->sampling.seed = 42 + i;
        if (i == 6)
            j->sampling.frequency = .75;
        if (i == 5)
            j->sampling.presence = 1.5;
        if (i == 7)
            j->sampling.top_k = 64;
        j->salt = "scope" + std::to_string(i);
        require(server.submit(j), "Queue failure");
        return j;
    };
    std::vector<std::vector<int>> expected;
    for (int i = 0; i < 8; i++)
        expected.push_back(collect(request(i)));
    int hits = 0;
    for (int n : {8, 2, 5, 3, 7, 6, 4, 1}) {
        std::vector<std::shared_ptr<Job>> batch;
        for (int i = 0; i < n; i++)
            batch.push_back(request(i));
        for (int i = 0; i < n; i++) {
            auto got = collect(batch[i]);
            std::cout << n << " lane " << i << " cached=" << batch[i]->cached
                      << " generated=" << got.size() << std::endl;
            require(got == expected[i], "Batched generation mismatch");
            hits += batch[i]->cached > 0;
        }
    }
    auto stopped = request(0);
    stopped->cancel = true;
    collect(stopped);
    require(collect(request(0)) == expected[0], "Cancellation state leak");
    auto long_job = std::make_shared<Job>();
    long_job->prompt = {1000, 1234, 456};
    long_job->count = long_limit - int(long_job->prompt.size());
    long_job->advance = [](int) { return true; };
    require(server.submit(long_job), "Long reservation failed");
    collect(long_job);
    require(long_job->generated == 1 && !long_job->sampling.long_kv, "Large limit changed tier");
    auto again = request(0);
    require(collect(again) == expected[0], "Large limit changed next request");
    std::cout << "max width=" << server.stats.largest << " hits=" << hits << "\n";
    require(hits > 0 && server.stats.largest == 8, "Insufficient cache or batch coverage");
}
