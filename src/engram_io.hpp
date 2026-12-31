#pragma once
#include "model.hpp"
#include <span>

namespace cordite {
// Scratch storage remains owned by the reader until all completions arrive.
// The buffered fallback fills the same blocks using positional reads.
class EngramReader {
    struct Ring;
    std::unique_ptr<Ring> ring;

  public:
    static constexpr int depth = 256;
    static constexpr int max_depth = 1024;
    struct Block {
        File *file;
        uint64_t offset;
        unsigned bytes;
        alignas(4096) char data[8192];
    };
    std::unique_ptr<Block[]> blocks;
    const int capacity;
    explicit EngramReader(bool direct, int capacity = depth);
    ~EngramReader();
    bool read(int count);
    // Fill one free slot, then consume its bytes before recycling it.
    // Completion order may differ from issue order. On failure the caller
    // discards partial results and replays its immutable read plan.
    using Fill = std::function<bool(int)>;
    using Consume = std::function<void(int)>;
    bool stream(const Fill &fill, const Consume &consume);
    bool asynchronous() const { return bool(ring); }
};
} // namespace cordite
