// Run only via scripts/guarded.sh.
#include "resident.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_profiler_api.h>
#include <iostream>
#include <numeric>
#include <nvtx3/nvToolsExt.h>
#include <toml++/toml.hpp>

using namespace cordite;
using Clock = std::chrono::steady_clock;

// Compare one shared history with the same weights and fixed successor IDs.
// A round always runs four proposals and verifies five positions. There
// is no sampler here, so this measures latency, not user-visible tokens/s.
static int solo(const Model &model, Engrams &table) {
    auto gpu = resident(model, table, 8, false, true);
    require(gpu->tensor_rows() == 8192, "NVLink tensor plan required");
    using Scores = std::vector<float>;
    std::vector<Scores> control;
    size_t cursor = 0;
    auto check = [&](const float *p, int count, bool compact, bool record) {
        int size = compact ? int(2 * shortlist * sizeof(Candidate) / sizeof(float)) : vocab;
        for (int i = 0; i < count; ++i, p += vocab) {
            if (record) {
                if (!compact)
                    require(std::all_of(p, p + size, [](float x) { return std::isfinite(x); }),
                            "Nonfinite reference");
                control.emplace_back(p, p + size);
            }
            auto &ref = control.at(cursor++);
            require(ref.size() == size && !std::memcmp(p, ref.data(), size * sizeof(float)),
                    "Solo projection mismatch at vector " + std::to_string(cursor));
        }
    };
    auto ms = [](auto begin) {
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };
    auto run = [&](std::string name, ExecutionOptions options, bool record = false) {
        cursor = 0;
        gpu->reset_execution(options);
        for (int length : {1024, 8192, 16384, -1024}) {
            bool extended = length < 0;
            if (extended)
                gpu->tier(true);
            int n = std::abs(length);
            std::vector<int> ids(n + 256);
            std::vector<Input> rows;
            for (int i = 0; i < int(ids.size()); i++) {
                ids[i] = (i * 7919 + 123) % vocab;
                rows.push_back({0, 0, i, 0, ids.data(), n, {}, {}});
            }
            ids[n] = vocab / 2 - 1;
            ids[n + 1] = vocab / 2;
            ids[n + 2] = vocab - 1;
            ids[n + 3] = 0;
            auto span = std::span<Input>(rows);
            gpu->checkpoint(0, -1, false);
            auto begin = Clock::now();
            for (int start = 0; start < n; start += gpu->tensor_rows()) {
                int width = std::min(n - start, gpu->tensor_rows());
                auto result = gpu->run(Pass::prefill, span.subspan(start, width));
                if (start + width == n)
                    check(result, 1, false, record);
            }
            double prefill = ms(begin);
            for (auto &x : rows)
                x.length = int(ids.size());
            int pos = n;
            gpu->stash(0, 0);
            double draft = 0, verify = 0, head = 0, graph = 0;
            constexpr int settle = 10, repeats = 32;
            for (int r = 0; r < (extended ? 8 : settle + repeats); r++) {
                bool compact = r >= 4;
                int depth = r < 8 ? 1 + r % 4 : 4;
                auto step = [&](bool proposal, int start, int count, int source) {
                    auto batch = span.subspan(start, count);
                    for (auto &x : batch)
                        x.compact = compact;
                    auto t = Clock::now();
                    auto data = gpu->run(proposal ? Pass::draft : Pass::verify, batch, source);
                    auto elapsed = ms(t);
                    if (r < 8)
                        check(data, count, compact, record);
                    if (r >= settle) {
                        (proposal ? draft : verify) += elapsed;
                        if (options.profile) {
                            auto times = gpu->replay_times();
                            head += times[0];
                            graph += times[1];
                        }
                    }
                };
                for (int j = 0; j < depth; j++)
                    step(true, pos + j - 1, 1, j ? -1 : 8);
                step(false, pos, depth + 1, -1);
                gpu->stash(0, depth);
                pos += depth + 1;
            }
            if (!extended) {
                std::cout << "variant=" << name << " length=" << n
                          << " first_prefill_ms=" << prefill << " draft_ms=" << draft / repeats
                          << " verify_ms=" << verify / repeats
                          << " round_ms=" << (draft + verify) / repeats;
                if (options.profile)
                    std::cout << " head_ms=" << head / repeats << " graph_ms=" << graph / repeats;
                std::cout << std::endl;
            }
        }
        require(cursor == control.size(), "Incomplete comparison");
        std::cout << "checked=" << cursor << " variant=" << name << std::endl;
    };
    run("cold", {}, true);
    run("control", {});
    run("events", {.profile = true});
    run("group", {.group_verify = true});
    run("shard", {.shard_draft = true});
    run("direct", {.direct_top = true});
    run("prepared", {.prepare_prefill = true});
    run("all", {true, true, true, true});
    run("restore", {});
    return 0;
}

// Fixed continuation. The first position after each saved prefix is
// decoded normally, then each round accepts all of its supplied IDs.
// Only synthetic input is used. Trace collection excludes model loading.
static int stages(const Model &model, Engrams &table, bool trace, bool tune) {
    ExecutionOptions settings{true, true, true, false, true};
    auto gpu = resident(model, table, 8, false, true, 0, false, true, settings);
    require(gpu->tensor_rows() == 8192, "Missing peer prefill plan");
    constexpr int lengths[] = {1024, 8192, 16384, 65536, 261120};
    std::vector<int> ids(limit);
    std::vector<Input> rows;
    for (int i = 0; i < limit; ++i) {
        // Reuse a bounded token history to fit the 512 MiB host row budget.
        ids[i] = ((i % 4096) * 7919 + 123) % vocab;
        rows.push_back({0, 0, i, 0, ids.data(), limit, {}, {}});
    }
    auto input = std::span<Input>(rows);
    auto advance = [&](int &pos, int n) {
        while (pos < n) {
            int width = gpu->tensor_rows();
            while (width > n - pos)
                width /= 2;
            require(width >= 64, "Unaligned stage history");
            gpu->run(Pass::prefill, input.subspan(pos, width));
            pos += width;
        }
    };
    auto launch = [&](int n, Pass pass, int pos, int count, int source, bool compact, bool mark) {
        auto batch = input.subspan(pos, count);
        for (auto &x : batch)
            x.compact = compact;
        if (mark) {
            auto label = "probe/" + std::to_string(n) + "/" +
                         (pass == Pass::draft ? "draft" : "verify") + "/" + std::to_string(count);
            nvtxRangePushA(label.c_str());
        }
        auto result = gpu->run(pass, batch, source);
        if (mark)
            nvtxRangePop();
        return result;
    };
    auto start = [&](int n) {
        launch(n, Pass::decode, n, 1, -1, true, false);
        gpu->stash(0, 0);
    };
    if (trace) {
        gpu->checkpoint(0, -1, false);
        int pos = 0;
        // Descending replay overwrites only suffixes no longer needed.
        for (int i = 0; i < 5; ++i) {
            advance(pos, lengths[i]);
            if (i < 4)
                gpu->checkpoint(0, i, true);
        }
        require(cudaProfilerStart() == cudaSuccess, "Profiler start failed");
        for (int i = 4; i >= 0; --i) {
            int n = lengths[i];
            if (i < 4)
                gpu->checkpoint(0, i, false);
            start(n);
            int at = n + 1;
            for (int r = 0; r < 3; ++r)
                for (int depth = 1; depth <= 4; ++depth) {
                    for (int j = 0; j < depth; ++j)
                        launch(n, Pass::draft, at + j - 1, 1, j ? -1 : 8, true, true);
                    launch(n, Pass::verify, at, depth + 1, -1, true, true);
                    gpu->stash(0, depth);
                    at += depth + 1;
                }
        }
        require(cudaProfilerStop() == cudaSuccess, "Profiler stop failed");
        std::cout << "trace_calls=210" << std::endl;
        return 0;
    }

    for (bool extended : {false, true}) {
        if (extended)
            gpu->tier(true);
        gpu->checkpoint(0, -1, false);
        int pos = 0;
        for (int n : lengths) {
            if (extended && n != 65536)
                continue;
            advance(pos, n);
            gpu->checkpoint(0, 0, true);
            std::vector<std::vector<float>> control;
            const auto variants = tune ? std::vector{0, 4, 8, 16, 24, 28, 12, 20, 0}
                                       : std::vector{0, 1, 2, 3, 0};
            for (int variant : variants) {
                auto test = settings;
                test.share_mix = variant & 1;
                test.share_index = variant & 2;
                test.stripe_mix = variant & 4;
                test.scan_index = variant & 8;
                test.batch_select = variant & 16;
                gpu->verification_kernels(test);
                bool record = control.empty();
                size_t cursor = 0;
                auto compare = [&](const float *out, int count, bool compact) {
                    size_t size = compact ? 2 * shortlist * sizeof(Candidate) / sizeof(float) : vocab;
                    for (int j = 0; j < count; j++, out += vocab) {
                        if (record) {
                            if (!compact)
                                require(std::all_of(out, out + size, [](float x) { return std::isfinite(x); }),
                                        "Invalid stage reference");
                            control.emplace_back(out, out + size);
                        }
                        auto &ref = control.at(cursor++);
                        require(ref.size() == size && !std::memcmp(out, ref.data(), size * sizeof(float)),
                                "Verification changed a draft or target score");
                    }
                };
                for (int depth = 1; depth <= 4; ++depth) {
                    gpu->checkpoint(0, 0, false);
                    start(n);
                    int at = n + 1;
                    double draft = 0, verify = 0;
                    constexpr int skip = 4, repeats = 16;
                    for (int r = 0; r < repeats + skip; ++r) {
                        bool compact = r != 0;
                        auto step = [&](Pass pass, int p, int count, int source) {
                            auto begin = Clock::now();
                            auto data = launch(n, pass, p, count, source, compact, false);
                            auto ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                            if (r < 2)
                                compare(data, count, compact);
                            if (r >= skip)
                                (pass == Pass::draft ? draft : verify) += ms;
                        };
                        for (int j = 0; j < depth; j++)
                            step(Pass::draft, at + j - 1, 1, j ? -1 : 8);
                        step(Pass::verify, at, depth + 1, -1);
                        gpu->stash(0, depth);
                        at += depth + 1;
                    }
                    std::cout << "length=" << n << " long=" << extended << " variant=" << variant
                              << " depth=" << depth << " draft_ms=" << draft / repeats
                              << " verify_ms=" << verify / repeats << std::endl;
                }
                require(cursor == 48 && cursor == control.size(), "Incomplete stage check");
            }
            gpu->checkpoint(0, 0, false);
            std::cout << "checked=" << n << " long=" << extended << std::endl;
        }
    }
    return 0;
}

// Force eight independent histories. This isolates the synchronous target
// call, including CPU row lookup, GPU replays and shortlist transfer. No HTTP,
// sampling or speculative draws. A second pass uses the same engram rows.
int main(int argc, char **argv) {
    bool profile = argc == 3 && std::string(argv[2]) == "--profile";
    bool single = argc == 3 && std::string(argv[2]) == "--solo";
    bool tune = argc == 3 && std::string(argv[2]) == "--tune";
    bool sweep = argc == 3 && std::string(argv[2]) == "--stages";
    bool trace = argc == 3 && std::string(argv[2]) == "--trace-stages";
    require(argc == 2 || profile || single || sweep || trace || tune,
            "Usage: decode_profile CONFIG [--profile|--solo|--stages|--trace-stages|--tune]");
    auto cfg = toml::parse_file(argv[1]);
    Catalog primary(cfg["model"].value<std::string>().value());
    Model model(primary, true);
    auto table = Engrams::from_config(primary, cfg, 512);
    if (sweep || trace || tune)
        return stages(model, table, trace, tune);
    if (single)
        return solo(model, table);
    auto gpu = resident(model, table, 8, false, true);
    require(gpu->supports_shortlists(), "Missing compact decode");
    constexpr int steps = 160, settle = 32;
    std::array<std::array<int, steps>, 8> ids;
    std::array<Input, 8> batch;
    for (int i = 0; i < 8; i++) {
        for (int k = 0; k < steps; k++)
            ids[i][k] = 1000 + (i * 2347 + k * 7919) % 30001;
        batch[i] = {i, i * 512, 0, 0, ids[i].data(), steps, {}, {}, nullptr, true};
    }
    for (int pass = 0; pass < (profile ? 2 : 4); pass++) {
        for (int slot = 0; slot < 8; slot++)
            gpu->checkpoint(slot, -1, false);
        auto misses = table.cache.misses;
        std::array<double, steps - settle> ms;
        for (int k = 0; k < steps; k++) {
            for (auto &row : batch)
                row.pos = k;
            if (profile && pass == 1 && k == 80)
                require(cudaProfilerStart() == cudaSuccess, "Profiler start failed");
            auto start = Clock::now();
            auto logits = gpu->run(Pass::decode, batch);
            auto end = Clock::now();
            if (profile && pass == 1 && k == 83) {
                require(cudaProfilerStop() == cudaSuccess, "Profiler stop failed");
                return 0;
            }
            require(logits && std::isfinite(*logits), "Invalid shortlist");
            if (k >= settle)
                ms[k - settle] = std::chrono::duration<double, std::milli>(end - start).count();
        }
        std::sort(ms.begin(), ms.end());
        double mean = std::accumulate(ms.begin(), ms.end(), 0.) / ms.size();
        std::cout << "pass=" << pass << " misses=" << table.cache.misses - misses
                  << " mean_ms=" << mean << " median_ms=" << (ms[63] + ms[64]) * .5
                  << " p95_ms=" << ms[121] << " target_tps=" << 8000 / mean << std::endl;
    }
}
