#pragma once
#include "placement.hpp"
#include "resident.hpp"
#include <filesystem>
#include <toml++/toml.hpp>

namespace cordite::automatic {
struct Memory {
    int total, available; // MiB, including visible ancestor limits
    int high, maximum, current;
    bool guarded;
};
Memory memory(const std::filesystem::path &proc = "/proc",
              const std::filesystem::path &root = "/sys/fs/cgroup");
int scope_limit(const Memory &m);
void ensure_scope(int argc, char **argv);
int cache_budget(const Memory &m, EngramFormat format, bool compress, int requested = 0);
struct Layout { int slots, vision_device; };
Layout layout(const Placement &gpu, int requested = 0);
toml::table profile(const std::string &dir, const std::string &source, EngramFormat format,
                    const Placement &gpu, bool tensor, Layout layout, int mib, int hot);
} // namespace cordite::automatic
