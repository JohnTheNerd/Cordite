// Emit synthetic final-position logits to a parent verifier, never to a log.
#include "service.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <toml++/toml.hpp>
using namespace cordite;
int main(int argc, char **argv) {
    require(argc >= 3 && argc <= 6, "Expected config and hot MiB");
    bool automatic = std::string(argv[2]) == "auto";
    bool tensor = argc >= 5 && std::string(argv[4]) == "tensor";
    bool sharded = automatic || (argc >= 5 && std::string(argv[4]) == "sharded");
    bool pressure = argc == 6 && std::string(argv[5]) == "pressure";
    int hot = automatic ? auto_hot : std::stoi(argv[2]);
    auto cfg = toml::parse_file(argv[1]);
    Catalog primary(cfg["model"].value<std::string>().value());
    Model m(primary, true);
    auto table = Engrams::from_config(primary, cfg, pressure ? 1 : 128);
    if (tensor)
        table.warm();
    auto gpu = resident(m, table, 8, false, true, hot, sharded, tensor);
    auto vision = tensor ? make_vision(primary) : nullptr;
    gpu->maintain_hot(true);
    size_t expected = automatic ? gpu->hot.capacity : size_t(hot);
    require(gpu->hot.sharded == sharded, "Unexpected cache mode");
    require(gpu->hot.mib == expected && gpu->hot.automatic == automatic, "Unexpected cache capacity");
    std::cerr << "base=" << gpu->hot.mib << " extra=" << gpu->hot.extra[0] << ","
              << gpu->hot.extra[1] << "\n";
    auto trial = [&](int rows, int lanes, int cycle, int repeats) {
        std::mt19937 rng(argc >= 4 ? std::stoi(argv[3]) : 617);
        std::vector<std::vector<int>> prompts(lanes);
        for (auto &ids : prompts)
            for (int i = 0; i <= rows; i++)
                ids.push_back(i < cycle ? int(rng() % 240000) : ids[i % cycle]);
        for (int repeat = 0; repeat < repeats; repeat++) {
            auto before = gpu->hot;
            auto misses = table.cache.misses;
            auto start = std::chrono::steady_clock::now();
            for (int slot = 0; slot < lanes; slot++)
                gpu->checkpoint(slot, -1, false);
            int width = tensor && rows == 2048 ? 1024 : chunk_rows;
            std::vector<Input> batch(width);
            for (int pos = 0; pos < rows; pos += width)
                for (int slot = 0; slot < lanes; slot++) {
                    for (int k = 0; k < width; k++)
                        batch[k] = {slot,     slot * 4096, pos + k, 0, prompts[slot].data(),
                                    rows + 1, {},          {}};
                    gpu->run(Pass::prefill, batch);
                }
            auto seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            auto after = gpu->hot;
            if (automatic && repeat)
                require(after.hits > before.hits, "No GPU reuse");
            std::cerr << "hot_mib=" << hot << " rows=" << rows << " lanes=" << lanes
                      << " sharded=" << sharded << " occupied=" << after.occupied << " cycle=" << cycle
                      << " repeat=" << repeat << " tps=" << (rows * lanes / seconds)
                      << " overlapped=" << after.overlapped - before.overlapped
                      << " hits=" << after.hits - before.hits
                      << " uploads=" << after.uploads - before.uploads
                      << " misses=" << table.cache.misses - misses << std::endl;
            for (int slot = 0; slot < lanes; slot++) {
                Input x{slot, slot * 4096, rows, 0, prompts[slot].data(), rows + 1, {}, {}};
                auto logits = gpu->run(Pass::decode, {&x, 1});
                std::cout.write(reinterpret_cast<const char *>(logits), sizeof(float) * vocab);
            }
        }
    };
    if (pressure) {
        // 9,216 references exceed one 4,096-row RAM tier plus one mirror.
        // The split mode can hold 12,288 unique rows before set conflicts.
        trial(576, 1, 577, 4);
        if (sharded)
            require(gpu->hot.occupied > 4096 && gpu->hot.occupied <= 8192, "Shard coverage");
    } else
        trial(2048, 1, 2049, 4);
    trial(256, 8, 37, 2);
    gpu->tier(true);
    require(!gpu->hot.mib && !gpu->hot.sharded && !gpu->hot.occupied &&
                !gpu->hot.extra[0] && !gpu->hot.extra[1], "KV pool alias");
    gpu->tier(false);
    gpu->maintain_hot(true);
    require(gpu->hot.mib == expected && gpu->hot.sharded == sharded && !gpu->hot.occupied,
            "Hot tier restore");
    trial(256, 1, 31, 1);
}
