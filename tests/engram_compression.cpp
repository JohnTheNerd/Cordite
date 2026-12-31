// Offline CPU experiment. No alternate checkpoint, cache files or GPU context.
#include "engram_pack.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>
#include <toml++/toml.hpp>

using namespace cordite;
namespace {
using Clock = std::chrono::steady_clock;
using namespace cordite::engram_pack;

void check_policy() {
    auto enabled = [](const char *text, size_t mib = Cache::max_mib, bool warm = true, int hot = 0) {
        return Engrams::use_compression(toml::parse(text), mib, warm, hot);
    };
    require(enabled("") && enabled("engram_format='bf16'") && enabled("engram_compress=true"),
            "Missing warm BF16 default");
    require(!enabled("engram_compress=false") && !enabled("engram_format='fp8'") &&
                !enabled("engram_protect=true") && !enabled("engram_profile='rows'"),
            "Cache policy override ignored");
    for (int hot : {1, -1, -2})
        require(!enabled("", Cache::max_mib, true, hot), "Hot mode lost its host cache");
    for (auto cfg : {"", "engram_compress=true"})
        require(!enabled(cfg, 1) && !enabled(cfg, 256) && !enabled(cfg, Cache::max_mib - 1) &&
                    !enabled(cfg, Cache::max_mib, false), "Ineligible cache compressed");
    for (auto cfg : {"engram_compress=1", "engram_compress='false'",
                     "engram_format='fp8'\nengram_compress=true", "engram_compress=true"}) {
        bool rejected = false;
        try {
            enabled(cfg, Cache::max_mib, true, std::string_view(cfg) == "engram_compress=true" ? 1 : 0);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "Invalid compression setting accepted");
    }
}

void check() {
    Store test(1, 1);
    Row original{}, out{};
    // Include every BF16 bit pattern, signed zeros, nonfinite values,
    // rare exponents in each position and raw fallback.
    for (unsigned i = 0; i < 65536; ++i) {
        original.fill(124 << 7);
        original[(i * 31) % words] = i;
        test.overflow = 0;
        test.insert(0, original);
        test.get(0, out);
        require(original == out, "Literal round trip failed");
    }
    original.fill(0xffff);
    test.overflow = 0;
    test.insert(0, original);
    test.get(0, out);
    require(test.overflow == 1 && original == out, "Raw fallback failed");
    bool rejected = false;
    try {
        test.insert(0, original);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "Ignored exception budget");
    std::mt19937 rng(42);
    for (int i = 0; i < 10000; ++i) {
        for (auto &x : original)
            x = (rng() % 9 ? (frequent[rng() % 4] << 7) | (rng() & 0x807f) : rng() & 65535);
        test.overflow = 0;
        test.insert(0, original);
        test.get(0, out);
        require(original == out, "Mixed row round trip failed");
    }
}

const Tensor &shard(const Catalog &model, int i) {
    auto key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
               std::to_string(i) + ".weight";
    return model.get(key, "BF16", {1250028, words});
}

// Read a bounded block, verify every reconstructed BF16 word and count
// exceptions. No full table allocation or derived checkpoint is required.
void scan(const Catalog &model) {
    constexpr size_t per_shard = 1250028, count = 32768;
    static_assert(128 * per_shard == Cache::domain);
    std::vector<Row> rows(count);
    Store store(count, count);
    size_t total = 0, overflow = 0;
    for (int i = 0; i < 128; ++i) {
        const auto &t = shard(model, i);
        size_t exceptions = 0;
        for (size_t pos = 0; pos < per_shard; pos += count) {
            size_t n = std::min(count, per_shard - pos);
            t.file->read(t.offset + pos * sizeof(Row), rows.data(), n * sizeof(Row));
            store.overflow = 0;
            for (size_t j = 0; j < n; ++j)
                store.insert(j, rows[j]);
            for (size_t j = 0; j < n; ++j) {
                Row out;
                store.get(j, out);
                if (out != rows[j])
                    throw std::runtime_error("Full scan row mismatch");
            }
            total += n;
            exceptions += store.overflow;
        }
        overflow += exceptions;
        std::cout << "shard=" << i << " overflow=" << exceptions << std::endl;
    }
    size_t bytes = total * sizeof(Packed) + overflow * sizeof(Row);
    std::cout << "verified_rows=" << total << " overflow=" << overflow << " payload_bytes=" << bytes
              << " payload_GiB=" << double(bytes) / (1ull << 30) << "\n";
}

std::vector<Row> sample(const Catalog &model) {
    constexpr size_t per_shard = 1250028, blocks = 4, count = 512;
    std::vector<Row> rows(128 * blocks * count);
    for (int i = 0; i < 128; ++i) {
        const auto &t = shard(model, i);
        for (size_t j = 0; j < blocks; ++j) {
            size_t start = (2 * j + 1) * (per_shard / (2 * blocks)) - count / 2;
            t.file->read(t.offset + start * sizeof(Row), rows.data() + (i * blocks + j) * count,
                         count * sizeof(Row));
        }
    }
    return rows;
}

double elapsed(Clock::time_point start, size_t count) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count() / count;
}
double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void benchmark(const std::vector<Row> &rows) {
    Store store(rows.size(), rows.size());
    auto start = Clock::now();
    for (size_t i = 0; i < rows.size(); ++i)
        store.insert(i, rows[i]);
    double encode = elapsed(start, rows.size());
    double bytes = sizeof(Packed) + double(store.overflow * sizeof(Row)) / rows.size();
    std::cout << "rows=" << rows.size() << " overflow=" << store.overflow
              << " bytes_per_row=" << bytes << " projected_GiB=" << bytes * Cache::domain / (1ull << 30)
              << " encode_ns=" << encode << "\n";
    std::vector<Row> out(rows.size());
    std::vector<unsigned> order(rows.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(42);
    std::vector<double> times[2];
    for (int round = 0; round < 12; ++round) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int pass = 0; pass < 2; ++pass) {
            int compressed = pass ^ (round & 1);
            auto begin = Clock::now();
            if (compressed) {
                for (size_t i = 0; i < rows.size(); ++i)
                    store.get(order[i], out[i]);
            } else {
                for (size_t i = 0; i < rows.size(); ++i)
                    out[i] = rows[order[i]];
            }
            double ns = elapsed(begin, rows.size());
            for (size_t i = 0; i < rows.size(); ++i)
                if (rows[order[i]] != out[i])
                    throw std::runtime_error("Sampled row mismatch");
            if (round)
                times[compressed].push_back(ns);
        }
    }
    double raw = median(times[0]), packed = median(times[1]);
    std::cout << "raw_ns=" << raw << " packed_ns=" << packed
              << " extra_ms_12K=" << (packed - raw) * (12288 * 16) / 1e6 << "\n";
}
} // namespace

int main(int argc, char **argv) try {
    check_policy();
    check();
    if (argc == 3 && std::string_view(argv[1]) == "--scan")
        scan(Catalog(argv[2]));
    else if (argc == 2)
        benchmark(sample(Catalog(argv[1])));
    else
        require(argc == 1, "Expected [--scan] BF16_DIRECTORY or no arguments");
    std::cout << "All row comparisons passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
