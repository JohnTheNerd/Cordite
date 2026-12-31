// No traces leave this process. Compare target and draft scores before sampling.
#include "resident.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <toml++/toml.hpp>
using namespace cordite;
using Scores = std::vector<float>;
int main(int argc, char **argv) {
    auto cfg = toml::parse_file(argc > 1 ? argv[1] : "local.toml");
    Catalog primary(cfg["model"].value<std::string>().value());
    Model model(primary, true);
    auto table = Engrams::from_config(primary, cfg, 512);
    auto gpu = resident(model, table, 8, false, true);
    require(gpu->tensor_rows() == 8192, "CUDA peers required");
    int checked = 0;
    auto copy = [](const float *p) {
        require(p != nullptr, "Missing logits");
        return Scores(p, p + vocab);
    };
    auto compare = [&](const Scores &a, const Scores &b, const char *label) {
        require(std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }),
                "Invalid control");
        require(std::memcmp(a.data(), b.data(), vocab * sizeof(float)) == 0, label);
        checked++;
    };
    for (bool extended : {false, true}) {
        if (extended)
            gpu->tier(true);
        int slot = extended ? 2 : 7;
        // Also exercise the smallest graph after sparse selection becomes active.
        for (int n : {64, 96, gpu->tensor_rows(), 2048 + 32}) {
            int width = n % 64 ? 32 : n;
            std::vector<int> ids(n + 64);
            std::vector<Input> rows;
            for (int i = 0; i < int(ids.size()); ++i) {
                ids[i] = 1000 + (i * 7919 + n) % 30001;
                rows.push_back({slot, 128, i, 0, ids.data(), n, {}, {}});
            }
            auto span = std::span<const Input>(rows);
            auto prefill = [&] {
                for (int i = 0; i < n - width; i += gpu->tensor_rows())
                    gpu->run(Pass::prefill, span.subspan(i, std::min(gpu->tensor_rows(), n - width - i)));
                return gpu->run(Pass::prefill, span.subspan(n - width, width));
            };
            auto length = [&](int m) {
                for (auto &r : rows)
                    r.length = m;
            };
            auto draft = [&](int pos) {
                gpu->stash(slot, 0);
                return copy(gpu->run(Pass::draft, span.subspan(pos, 1), 8 + slot));
            };
            auto suffix = [&](int count, bool grouped) {
                for (int i = n; i < n + count;) {
                    int batch = grouped ? std::min(4, n + count - i) : 1;
                    rows[i].compact = true;
                    gpu->run(batch == 1 ? Pass::prefill : Pass::verify, span.subspan(i, batch));
                    rows[i].compact = false;
                    i += batch;
                }
                auto target = copy(gpu->run(Pass::decode, span.subspan(n + count, 1)));
                return std::pair{target, draft(n + count)};
            };
            gpu->checkpoint(slot, -1, false);
            auto target = copy(prefill());
            gpu->checkpoint(slot, 0, true);
            length(n + 63);
            auto proposal = draft(n - 1);
            suffix(3, false);
            gpu->checkpoint(slot, 0, false);
            length(n);
            compare(target, copy(gpu->resume_terminal(span.subspan(n - 4, 4), width)),
                    "Terminal score change");
            length(n + 63);
            compare(proposal, draft(n - 1), "Terminal draft change");
            // Replace the successor to force a real draft repair. Compare
            // against a full interior graph built with that successor.
            ids[n] += 3;
            gpu->checkpoint(slot, 0, false);
            require(!gpu->resume_terminal(span.subspan(n - 4, 4), width), "Unexpected head");
            auto repaired = suffix(0, false);
            gpu->checkpoint(slot, -1, false);
            length(n + 63);
            prefill();
            gpu->checkpoint(slot, 0, true);
            auto fresh = suffix(0, false);
            compare(fresh.first, repaired.first, "Append score change");
            compare(fresh.second, repaired.second, "Append draft change");
            for (int count : {2, 3, 4, 5, 6, 7}) {
                gpu->checkpoint(slot, 0, false);
                auto single = suffix(count, false);
                gpu->checkpoint(slot, 0, false);
                auto batch = suffix(count, true);
                compare(single.first, batch.first, "Grouped tail changed target");
                compare(single.second, batch.second, "Grouped tail changed draft");
            }
            std::cout << "width=" << width << " length=" << n << " long=" << extended
                      << " cumulative_vectors=" << checked
                      << std::endl;
        }
    }
}
