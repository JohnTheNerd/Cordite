#pragma once
#include "model.hpp"
#include <algorithm>

namespace cordite {
inline constexpr int min_tensor_rows = chunk_rows;
inline constexpr int first_tensor_rows = 64;
// Keep standalone short prompts on the scalar path. A smaller graph
// continues a wide prefill without switching reduction order mid-prompt.
inline bool tensor_tail(int pos) { return pos >= first_tensor_rows && pos % 4 == 0; }
// The CLI can split the first graph to get an interior checkpoint. The
// server preserves the same graph partition with or without caching.
inline int tensor_extent(int width, int tokens, int pos, bool salted, int first_rows = 0) {
    int available = tokens - pos - (salted && pos == 0);
    if (!width || pos % 4 || available < (tensor_tail(pos) ? min_tensor_rows : first_tensor_rows))
        return 0;
    // Ramp up to full width after the first small graphs. Width also determines
    // numerical compatibility of checkpoints, including when a prompt grows.
    if (first_rows && pos < width)
        available = std::min(available, std::max(first_rows, pos));
    while (width > available)
        width /= 2;
    return width;
}

// The scalar path reserves its last token for decode. Include scalar
// widths in prefix validation when caching partial tails.
inline int server_extent(int width, int tokens, int pos, int first_rows = 0) {
    if (int wide = tensor_extent(width, tokens, pos, false, first_rows))
        return wide;
    int left = tokens - pos - 1;
    if (left >= tail_rows)
        return left >= chunk_rows ? chunk_rows : tail_rows;
    // Existing two- through four-row verification graphs run a causal
    // batch. They retain the same projection reduction width as one row.
    return left <= 0 ? 0 : width ? std::min(left, 4) : 1;
}

// The KV pool belongs to just one sequence at a time. Only positions below
// the common prefix survive a branch. Recurrent snapshots can span many
// such branches, provided each transition retains all their dependencies.
class PrefixCheckpoints {
  public:
    static constexpr int slots = 4;

  private:
    std::array<int, slots> ends{};
    int next = 0;

  public:
    int length(int slot) const { return slot < 0 ? 0 : ends.at(slot); }

    int match(const BatchItem &previous, const auto &current, int width = 0,
              bool server = false, bool terminal = false, int first_rows = 0) {
        int common = 0;
        if (!previous.salt.empty() && previous.salt == current.salt) {
            auto a = previous.prompt.begin();
            auto b = current.prompt.begin();
            common = std::mismatch(a, previous.prompt.end(), b, current.prompt.end()).first - a;
        }
        // A different GEMM shape can round differently. Never resume
        // recurrent state across the first incompatible graph boundary.
        auto extent = [&](int tokens, int pos) {
            return server ? server_extent(width, tokens, pos, first_rows)
                          : tensor_extent(width, tokens, pos, true);
        };
        for (int pos = 0; (width || server) && pos < common;) {
            int prev = extent(previous.prompt.size(), pos);
            int next = extent(current.prompt.size(), pos);
            if (prev != next) {
                common = std::min(common, pos + 1);
                break;
            }
            if (!next)
                break;
            pos += next;
        }
        int best = -1;
        for (int i = 0; i < slots; i++) {
            // Interior snapshots need the matching draft successor. Only
            // a saved terminal group can reconstruct it on an append.
            bool repair = terminal && ends[i] == int(previous.prompt.size());
            if (ends[i] > common || (ends[i] == common && !repair))
                ends[i] = 0;
            if (ends[i] > length(best))
                best = i;
        }
        return best;
    }

    // Capture at most four complete chunks, spread across the prompt.
    // Partial verification states and generated suffixes are never saved.
    static bool keep_chunk(int end, int tokens, bool wide = false) {
        if (end <= 0 || end >= tokens || end % chunk_rows != 0)
            return false;
        const int blocks = (tokens - 1) / chunk_rows;
        bool keep = wide;
        for (int i = 1; i <= slots; ++i)
            keep |= end == blocks * i / slots * chunk_rows;
        return keep;
    }
    int record(int end, int tokens, bool wide = false) {
        return keep_chunk(end, tokens, wide) ? remember(end) : -1;
    }

    void retain(int index) {
        for (int i = 0; i < slots; ++i)
            if (i != index)
                ends[i] = 0;
    }
    int record_server(int end, int tokens, int width, int max_width) {
        if (width >= first_tensor_rows || end == tokens || end == tokens - 1 ||
            (width == chunk_rows && keep_chunk(end, tokens))) {
            // The last full graph survives any append that keeps the first
            // graph width. Reserve it while rotating through the narrow tail.
            int first = tensor_extent(max_width, tokens, 0, false);
            return remember(end, first ? tokens / first * first : 0);
        }
        return -1;
    }

  private:
    int remember(int end, int preserve = 0) {
        if (std::find(ends.begin(), ends.end(), end) != ends.end())
            return -1;
        for (int j = 0; j < slots; ++j) {
            int slot = (next + j) % slots;
            if (!ends[slot]) {
                next = slot;
                break;
            }
        }
        if (preserve && ends[next] == preserve)
            next = (next + 1) % slots;
        int slot = next;
        next = (next + 1) % slots;
        ends[slot] = end;
        return slot;
    }
};
} // namespace cordite
