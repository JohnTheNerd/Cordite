#include "automatic.hpp"
#include <algorithm>
#include <charconv>
#include <climits>
#include <fstream>
#include <cstdlib>
#include <sstream>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

namespace cordite::automatic {
namespace fs = std::filesystem;
constexpr uint64_t MiB = 1ull << 20;

#ifdef _WIN32
// Keep the job handle alive for the lifetime of this process. A Windows job
// limits committed memory, while the cache budget also accounts for free RAM.
static HANDLE memory_job = nullptr;
static int hard_limit = 0;

Memory memory(const fs::path &, const fs::path &) {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    PROCESS_MEMORY_COUNTERS_EX usage{};
    require(GlobalMemoryStatusEx(&status) &&
                GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&usage),
                                     sizeof(usage)), "Cannot determine available RAM");
    return {int(status.ullTotalPhys / MiB),
            int(std::min(status.ullAvailPhys, status.ullAvailPageFile) / MiB),
            hard_limit ? hard_limit - 1024 : INT_MAX, hard_limit ? hard_limit : INT_MAX,
            int((usage.PrivateUsage + MiB - 1) / MiB), memory_job != nullptr};
}
#else
static uint64_t read_limit(const fs::path &file) {
    std::string word;
    require(bool(std::ifstream(file) >> word), "Cannot read cgroup v2 memory controls");
    if (word == "max")
        return UINT64_MAX;
    uint64_t n{};
    auto end = word.data() + word.size();
    auto [p, e] = std::from_chars(word.data(), end, n);
    require(e == std::errc{} && p == end, "Invalid cgroup memory control");
    return n;
}
static uint64_t field(const fs::path &file, const char *key) {
    std::ifstream in(file);
    for (std::string line; std::getline(in, line);) {
        std::istringstream row(line);
        std::string name;
        uint64_t value;
        if (row >> name >> value && name == key)
            return value;
    }
    return 0;
}
static int mib(uint64_t n) { return int(std::min<uint64_t>(INT_MAX, n / MiB)); }

Memory memory(const fs::path &proc, const fs::path &root) {
    Memory m{};
    m.total = mib(field(proc / "meminfo", "MemTotal:") * 1024);
    m.available = mib(field(proc / "meminfo", "MemAvailable:") * 1024);
    require(m.total && m.available, "Cannot determine available RAM");
    std::ifstream groups(proc / "self/cgroup");
    std::string line;
    while (std::getline(groups, line) && !line.starts_with("0::/")) {}
    require(line.starts_with("0::/"), "Automatic serving requires cgroup v2");
    auto path = line == "0::/" ? root : root / fs::path(line.substr(3)).relative_path().lexically_normal();
    require(!path.lexically_relative(root).string().starts_with(".."), "Invalid cgroup path");
    for (bool leaf = true;; leaf = false, path = path.parent_path()) {
        if (path == root && !fs::exists(path / "memory.max"))
            break;
        auto high = read_limit(path / "memory.high"), maximum = read_limit(path / "memory.max");
        auto used = read_limit(path / "memory.current");
        if (leaf) {
            m.high = mib(high);
            m.maximum = mib(maximum);
            m.current = mib(used + MiB - 1);
            m.guarded = maximum <= 29 * 1024 * MiB && high <= 28 * 1024 * MiB && high <= maximum &&
                        read_limit(path / "memory.swap.max") == 0;
        }
        // A dedicated worker already has an OS allowance outside its own
        // scope. Count its full charge separately, just like Cache does.
        if (!leaf || !m.guarded) {
            auto inactive = field(path / "memory.stat", "inactive_file");
            auto charge = used - std::min(used, inactive);
            auto bound = std::min(high, maximum);
            m.total = std::min(m.total, mib(maximum));
            m.available = std::min(m.available, mib(bound - std::min(bound, charge)));
        }
        if (path == root)
            break;
    }
    return m;
}
#endif

int scope_limit(const Memory &m) {
    int limit = std::min({29 * 1024, m.total - 3072, m.available - 1024});
    require(limit >= 3072, "Insufficient RAM for automatic serving");
    return limit;
}

void ensure_scope(int argc, char **argv) {
    auto m = memory();
    if (m.guarded)
        return;
#ifdef _WIN32
    int hard = scope_limit(m);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limits.ProcessMemoryLimit = uint64_t(hard) * MiB;
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) ||
        !AssignProcessToJobObject(job, GetCurrentProcess())) {
        if (job)
            CloseHandle(job);
        throw std::runtime_error("Unable to establish Windows process memory limit");
    }
    memory_job = job;
    hard_limit = hard;
#else
    require(!std::getenv("CORDITE_AUTO_SCOPE"), "Automatic memory guard unavailable");
    int hard = scope_limit(m);
    std::vector<std::string> args{"systemd-run", "--user", "--quiet", "--scope", "--collect",
                                  "-p", "MemoryMax=" + std::to_string(hard) + "M",
                                  "-p", "MemoryHigh=" + std::to_string(hard - 1024) + "M",
                                  "-p", "MemorySwapMax=0", "--", fs::canonical("/proc/self/exe").string()};
    args.insert(args.end(), argv + 1, argv + argc);
    std::vector<char *> ptrs;
    for (auto &a : args)
        ptrs.push_back(a.data());
    ptrs.push_back(nullptr);
    require(setenv("CORDITE_AUTO_SCOPE", "1", 1) == 0, "Cannot prepare memory guard");
    execvp(ptrs.front(), ptrs.data());
    throw std::runtime_error("Start in a bounded no-swap cgroup or install systemd-run");
#endif
}

int cache_budget(const Memory &m, EngramFormat format, bool compress, int requested) {
    int hard = scope_limit(m);
    int budget = hard - 2048;
    if (m.guarded)
        budget = std::min({budget, m.maximum - 2048 - m.current, m.high - 1024 - m.current});
    // Leave space for startup charges between planning and Cache construction.
    budget -= 128;
    bool fp8 = format == EngramFormat::fp8;
    require(requested >= 0 && requested <= int(Cache::max_mib), "Invalid cache override");
    int max_mib = fp8 ? int((Cache::domain * sizeof(PackedRow) + MiB - 1) / MiB) : int(Cache::max_mib);
    // Tag width drops at a row-count boundary, so footprint is not monotonic.
    for (int n = requested ? requested : std::min(max_mib, budget); n > 0; --n) {
        auto rows = Cache::row_count(n, format);
        size_t tags = (Cache::domain - 1) / (rows / 8) < 31 ? 1 : 4;
        size_t bytes = rows * ((fp8 ? sizeof(PackedRow) : sizeof(Row)) + tags);
        if (compress && !fp8 && n == int(Cache::max_mib))
            bytes = n * MiB;
        if (budget > 0 && bytes <= budget * MiB)
            return n;
        if (requested)
            break;
    }
    throw std::runtime_error("Insufficient guarded RAM for requested cache");
}

Layout layout(const Placement &gpu, int requested) {
    require(requested >= 0 && requested <= 8, "Invalid slot override");
    // Try moving the independent vision encoder before reducing concurrency.
    // The allocator rechecks actual available bytes before allocating.
    auto fits = [&](int n, int vision) {
        for (int i = 0; i < 2; ++i) {
            int need = (i == vision ? 23664 : 22768) + int(hot_reserve(gpu.display[i])) - gpu.savings[n - 1];
            if (gpu.free_mib[i] < need)
                return false;
        }
        return true;
    };
    for (int n : {8, 2}) {
        for (int vision : {0, 1})
            if (fits(requested ? requested : n, vision))
                return {requested ? requested : n, vision};
        if (requested)
            break;
    }
    throw std::runtime_error("Insufficient free VRAM for full context and vision. Free VRAM or reduce --slots");
}

toml::table profile(const std::string &dir, const std::string &source, EngramFormat format,
                    const Placement &gpu, bool tensor, Layout layout, int mib, int hot) {
    bool wide = gpu.peer && tensor;
    toml::table server{{"name", "qwen4-35b-a3b"}, {"effort", "xhigh"}, {"vision", true},
                       {"long_kv", true}, {"slots", layout.slots}, {"vision_device", layout.vision_device}, {"hot_mib", hot}, {"tensor_core", wide},
                       {"draft_vocab", "adaptive"}, {"group_decode", true},
                       {"group_verify", true}, {"shard_draft", gpu.nvlink}, {"prepare_prefill", wide},
                       {"stripe_mix", true}, {"scan_index", true}, {"batch_select", true}};
    if (hot < 0)
        server.insert_or_assign("hot_mib", hot == device_hot ? "device" : "auto");
    toml::table cfg{{"model", dir}, {"server", std::move(server)}, {"cache_mib", mib},
                    {"engram_format", format == EngramFormat::bf16 ? "bf16" : "fp8"}};
    if (!source.empty())
        cfg.insert("engrams", source);
    if (format == EngramFormat::bf16) {
        cfg.insert("engram_io", "stream");
        cfg.insert("engram_read_depth", 1024);
        cfg.insert("engram_stage", wide && !hot);
        cfg.insert("engram_prefetch", wide && !hot);
    }
    return cfg;
}
} // namespace cordite::automatic
