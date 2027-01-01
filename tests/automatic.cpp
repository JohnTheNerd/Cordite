#include "automatic.hpp"
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace cordite;
using namespace cordite::automatic;
namespace fs = std::filesystem;
static void rejects(auto f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("Unsafe plan accepted");
}

int main() try {
    constexpr auto bf16 = EngramFormat::bf16, fp8 = EngramFormat::fp8;
    Memory idle{32768, 31000, 28672, 29696, 100, true};
    require(scope_limit(idle) == 29696 && cache_budget(idle, bf16, true) == 27136 &&
                cache_budget(idle, fp8, false) == 19532, "Full host budget");
    require(cache_budget(idle, bf16, true, 256) == 256, "Explicit cap lost");
    auto small = idle;
    small.total = 16384;
    small.available = 15000;
    int n = cache_budget(small, bf16, true);
    require(scope_limit(small) == 13312 && n >= 10752 && n < 11264, "Small host budget");
    rejects([&] { cache_budget(small, bf16, true, 27136); });
    small.available = 2500;
    rejects([&] { cache_budget(small, bf16, true); });
    auto busy = idle;
    busy.current = 25000;
    require(cache_budget(busy, bf16, true) < 2648, "Current charges ignored");
    busy.high = busy.current + 1024;
    rejects([&] { cache_budget(busy, bf16, true); });
    busy = idle;
    busy.available = 12000;
    require(cache_budget(busy, bf16, true) < 9000, "MemAvailable ignored");
    Placement gpu;
    gpu.peer = gpu.nvlink = true;
    gpu.display[0] = gpu.display[1] = false;
    gpu.free_mib = {24117, 24117};
    gpu.savings[1] = 450;
    require(layout(gpu).slots == 8 && layout(gpu, 2).slots == 2, "Slot selection");
    gpu.display[0] = true;
    gpu.free_mib[0] = 23900;
    require(layout(gpu).slots == 8 && layout(gpu).vision_device == 1, "Vision placement");
    gpu.display[0] = false;
    gpu.free_mib[0] = 24117;
    gpu.free_mib[1] = 23500;
    gpu.display[1] = true;
    require(layout(gpu).slots == 2, "Display reserve");
    rejects([&] { layout(gpu, 8); });
    gpu.free_mib[0] = 22500;
    rejects([&] { layout(gpu); });
    auto cfg = profile("combined", "", bf16, gpu, true, {8, 0}, 27136, 0);
    require(cfg["engram_stage"].value_or(false) && cfg["engram_prefetch"].value_or(false) &&
                cfg["server"]["shard_draft"].value_or(false) &&
                Engrams::use_compression(cfg, 27136, true) && !cfg["engrams"], "Combined BF16 profile");
    require(cfg["server"]["draft_vocab"].value<std::string>() == "adaptive" &&
                cfg["server"]["group_decode"].value_or(false), "Automatic MTP defaults");
    auto packed = profile("qat", "", fp8, gpu, true, {8, 0}, 19532, device_hot);
    require(!packed["engram_io"] && packed["server"]["hot_mib"].value<std::string>() == "device" &&
                !Engrams::use_compression(packed, 27136, true), "Packed profile");
    gpu.nvlink = false;
    cfg = profile("qat", "original", bf16, gpu, true, {2, 0}, n, 0);
    require(cfg["engrams"].value<std::string>() == "original" && cfg["engram_stage"].value_or(false) &&
                !cfg["server"]["shard_draft"].value_or(true), "PCIe profile");
    gpu.peer = false;
    cfg = profile("qat", "original", bf16, gpu, true, {2, 0}, n, 0);
    require(!cfg["engram_stage"].value_or(true) && !cfg["engram_prefetch"].value_or(true) &&
                !cfg["server"]["prepare_prefill"].value_or(true), "Host fallback");
    require(cfg["server"]["draft_vocab"].value<std::string>() == "adaptive",
            "Host transport lost adaptive drafting");
    char path[] = "/tmp/cordite-memory-XXXXXX";
    require(mkdtemp(path), "Temporary directory");
    struct Fixture {
        fs::path dir;
        ~Fixture() { fs::remove_all(dir); }
    } tmp{path};
    auto proc = tmp.dir / "proc", root = tmp.dir / "cgroup", parent = root / "container", leaf = parent / "worker";
    fs::create_directories(proc / "self");
    fs::create_directories(leaf);
    std::ofstream(proc / "meminfo") << "MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n";
    std::ofstream(proc / "self/cgroup") << "0::/container/worker\n";
    std::ofstream(parent / "memory.max") << (16ull << 30);
    std::ofstream(parent / "memory.high") << "max";
    std::ofstream(parent / "memory.current") << (5ull << 30);
    std::ofstream(parent / "memory.stat") << "inactive_file " << (2ull << 30);
    std::ofstream(leaf / "memory.max") << (13ull << 30);
    std::ofstream(leaf / "memory.high") << (12ull << 30);
    std::ofstream(leaf / "memory.current") << 123;
    std::ofstream(leaf / "memory.swap.max") << 0;
    auto m = memory(proc, root);
    require(m.guarded && m.maximum == 13312 && m.high == 12288 && m.current == 1 &&
                m.total == 16384 && m.available == 13312, "Nested limits ignored");
    std::ofstream(leaf / "memory.swap.max") << "max";
    require(!memory(proc, root).guarded, "Unbounded swap accepted");
    std::ofstream(leaf / "memory.high") << "broken";
    rejects([&] { memory(proc, root); });
    std::cout << "Automatic launch policy passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
