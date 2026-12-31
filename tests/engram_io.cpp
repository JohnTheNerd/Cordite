// Read-only Linux I/O experiment. Link this test only with --wrap=pread.
#include "model.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

using namespace cordite;
using Clock = std::chrono::steady_clock;
// Initialized before the first reader, unchanged until the pool has joined.
static int unit;
static std::map<int, int> handles;
extern "C" ssize_t __real_pread(int, void *, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void *out, size_t n, off_t pos) {
    if (!unit || n != sizeof(Row))
        return __real_pread(fd, out, n, pos);
    const auto &files = handles;
    auto entry = files.find(fd);
    if (entry == files.end())
        return __real_pread(fd, out, n, pos);
    alignas(4096) thread_local char buf[8192];
    const size_t skip = pos % unit;
    const size_t len = skip + n > size_t(unit) ? 2 * unit : unit;
    ssize_t got = __real_pread(entry->second, buf, len, pos - skip);
    if (got < 0)
        return got;
    if (size_t(got) < skip + n) {
        errno = EIO;
        return -1;
    }
    std::memcpy(out, buf + skip, n);
    return n;
}
static uint64_t physical() {
    std::ifstream file("/proc/self/io");
    std::string tag;
    uint64_t v;
    while (file >> tag >> v)
        if (tag == "read_bytes:")
            return v;
    throw std::runtime_error("Missing /proc/self/io");
}
int main(int argc, char **argv) try {
    require(argc == 3, "Expected model and BF16 source directories");
    Catalog model(argv[1]), source(argv[2]);
    int tables = 0;
    for (auto &[key, t] : source.tensors) {
        if (key.find(".ple_embedding.ngram_embedding.shard_") == std::string::npos)
            continue;
        ++tables;
        int fd = t.file->fd;
        if (handles.contains(fd))
            continue;
        int direct =
            open(("/proc/self/fd/" + std::to_string(fd)).c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        require(direct >= 0, "O_DIRECT unavailable");
        struct statx st{};
        if (!statx(direct, "", AT_EMPTY_PATH, STATX_DIOALIGN, &st) && (st.stx_mask & STATX_DIOALIGN)) {
            if (handles.empty())
                std::cout << "alignment memory=" << st.stx_dio_mem_align
                          << " offset=" << st.stx_dio_offset_align << "\n";
            require(st.stx_dio_mem_align <= 4096 && st.stx_dio_offset_align <= 512,
                    "Unsupported alignment");
        }
        handles.emplace(fd, direct);
    }
    require(tables == 128, "Missing engram shards");
    std::cout << "tables=" << tables << " files=" << handles.size()
              << " threads=" << std::clamp(int(std::thread::hardware_concurrency()), 1, 12) << "\n";
    for (int width : {1, 3, 32}) {
        int batches = width == 32 ? 96 : 384, n = width * batches;
        std::vector<Embedding> ref(n), out(n);
        for (int seed = 0; seed < 4; seed++) {
            std::mt19937 rng(34901 + width * 100 + seed);
            std::vector<int> ids(n);
            for (int &t : ids)
                t = 1000 + rng() % 200000;
            bool first = true;
            for (int mode : seed % 2 ? std::array{0, 4096, 512, 0} : std::array{512, 4096, 0, 0}) {
                unit = mode;
                Engrams e(model, source, 32);
                std::vector<double> times(batches);
                auto reads = physical();
                for (int i = 0; i < batches; i++) {
                    auto a = Clock::now();
                    e.fetch_many(ids.data(), width * i, width, out.data() + width * i);
                    times[i] = std::chrono::duration<double, std::micro>(Clock::now() - a).count();
                }
                reads = physical() - reads;
                if (first)
                    ref = out;
                require(out == ref, "Row bytes differ");
                first = false;
                std::sort(times.begin(), times.end());
                std::cout << width << " " << seed << " " << mode << " " << e.cache.misses << " "
                          << reads << " " << times[batches / 2] << " " << times[batches * 95 / 100]
                          << " " << std::accumulate(times.begin(), times.end(), 0.) / batches
                          << std::endl;
            }
        }
    }
    for (auto [fd, direct] : handles)
        close(direct);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
