#pragma once
#include "hub_manifest.hpp"
#include <filesystem>
#include <functional>
#include <span>

namespace cordite::hub {
namespace fs = std::filesystem;
using Fetch = std::function<void(const Asset &, const fs::path &, uint64_t)>;
fs::path cache_dir();
void download(const Asset &asset, const fs::path &partial, uint64_t offset);
fs::path resolve(const fs::path &cache, bool plan, bool offline, std::span<const Asset> files = assets,
                 const Fetch &fetch = download);
} // namespace cordite::hub
