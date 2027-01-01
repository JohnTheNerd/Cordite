#pragma once
#include "model.hpp"
#include <algorithm>
namespace cordite {
// Both reduced heads keep the last 2304 IDs of each original rank.
constexpr int draft_small = 32768, draft_wide = 49152, draft_tail = 2304;
constexpr int draft_extra = 2 * draft_wide - draft_small;
struct DraftPolicy {
    DraftVocab head = DraftVocab::small;
    double small_miss = 0, wide_miss = 0;
    int count = 0;
    static bool tail(int id) { return id % (vocab / 2) >= vocab / 2 - draft_tail; }

    void start(const std::vector<int> &prompt, DraftVocab mode = DraftVocab::adaptive) {
        *this = {};
        if (mode != DraftVocab::adaptive && mode != DraftVocab::prompt) {
            head = mode;
            return;
        }
        int n = std::min<int>(64, prompt.size());
        for (int i = int(prompt.size()) - n; i < int(prompt.size()); ++i) {
            int id = prompt[i];
            if (!tail(id)) {
                small_miss += id >= 2 * draft_small;
                wide_miss += id >= 2 * draft_wide;
            }
        }
        small_miss /= std::max(n, 16);
        wide_miss /= std::max(n, 16);
        select();
    }
    void select() {
        if (wide_miss > .12 || (head == DraftVocab::full && wide_miss > .05))
            head = DraftVocab::full;
        else if (small_miss > .04 || (head != DraftVocab::small && small_miss > .015))
            head = DraftVocab::wide;
        else
            head = DraftVocab::small;
    }
    // Observe only target distributions for committed positions. Rejected
    // proposals and their unverified suffixes must not influence the policy.
    void observe(const Distribution &target) {
        double small = 0, wide = 0;
        for (size_t i = 0; i < target.ids.size(); ++i) {
            int id = target.ids[i];
            if (id < 2 * draft_small || tail(id))
                continue;
            double mass = target.cdf[i] - (i ? target.cdf[i - 1] : 0);
            small += mass;
            if (id >= 2 * draft_wide)
                wide += mass;
        }
        small_miss += (small / target.cdf.back() - small_miss) / 24;
        wide_miss += (wide / target.cdf.back() - wide_miss) / 24;
        if (++count % 8 == 0)
            select();
    }
};
} // namespace cordite
