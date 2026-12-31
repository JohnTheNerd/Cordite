#include "model.hpp"
#include <bit>
#include <random>
#include <iostream>
#include <type_traits>

using namespace cordite;
template <class T> void check_rows(const Catalog &model, const Catalog &source) {
    constexpr bool packed = std::is_same_v<T, PackedRow>;
    constexpr auto format = packed ? EngramFormat::fp8 : EngramFormat::bf16;
    const std::string prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    float scale = 1;
    if constexpr (packed) {
        auto &t = model.get(prefix + "weight_scale", "BF16", {1});
        uint16_t bits;
        t.file->read(t.offset, &bits, 2);
        scale = std::bit_cast<float>(uint32_t(bits) << 16);
    }
    EngramDecoder decoder(scale);
    auto read = [&](uint32_t id) {
        auto name = prefix + "shard_" + std::to_string(id / 1250028) + ".weight";
        auto &t = source.tensors.at(name);
        T raw;
        t.file->read(t.offset + (id % 1250028) * sizeof(T), raw.data(), sizeof(T));
        return raw;
    };
    auto expected = [&](uint32_t id) -> Row {
        if constexpr (packed) {
            Row r;
            decoder.expand(read(id), r);
            return r;
        } else
            return read(id);
    };
    Engrams table(model, source, 4, format);
    require(!table.dense_fp8(), "Exposed unwarmed row payload");
    table.warm();
    require(!table.dense_fp8(), "Exposed partial row payload");
    require(table.cache.hits == 0 && table.cache.misses == 0, "Warmup changed counters");
    for (size_t i = 0; i < table.cache.capacity(); i++) {
        auto &cached = table.cache.lookup(i, [](T &) { throw std::runtime_error("Warm miss"); });
        require(cached == read(i), "Warm cache mismatch");
    }
    for (int i = 0; i < 256; i++) {
        int x = 7919 * i % vocab, prev = i % 3 ? i : eos;
        Embedding rows, again;
        table.fetch(x, prev, i + 1, rows);
        table.fetch(x, prev, i + 1, again);
        require(rows == again, "Cache hit mismatch");
        auto ids = table.hash(x, prev, i + 1);
        for (int j = 0; j < 16; j++)
            require(rows[j] == expected(ids[j]), "Miss mismatch");
    }
    std::array<int, chunk_rows> tokens{21, 17, 21, 17, 21, 17, eos, 21};
    for (int i = 8; i < chunk_rows; ++i)
        tokens[i] = 100 * i + 13;
    std::array<Embedding, chunk_rows> chunk;
    table.fetch_many(tokens.data(), 0, tokens.size(), chunk.data());
    Engrams scalar(model, source, 1, format);
    for (int i = 0; i < chunk_rows; i++) {
        Embedding one;
        scalar.fetch(tokens[i], i ? tokens[i - 1] : eos, i > 1 ? tokens[i - 2] : eos, one);
        require(one == chunk[i], "Batched lookup mismatch");
    }
    // GPU admissions receive BF16 without retaining a second host copy.
    Engrams exclusive(model, source, 1, format);
    auto ids = exclusive.hash(tokens[0], eos, eos);
    std::array<bool, 16> device{};
    for (int j = 0; j < 16; ++j)
        device[j] = (j % 2 == 0);
    Embedding split{};
    for (int pass = 0; pass < 2; ++pass) {
        exclusive.fetch_many(nullptr, 0, 1, &split, ids.data(), device.data());
        require(split == chunk[0], "Exclusive staging changed row bytes");
        for (int j = 0; j < 16; ++j)
            require(exclusive.cache.contains(ids[j]) != device[j], "Overlapping row ownership");
    }
    require(exclusive.cache.hits == 8 && exclusive.cache.misses == 24, "Exclusive accounting");
    // Evict a prefetched row, reload its coalesced duplicate, then
    // evict a row that was a hit when the batch was planned.
    Engrams collisions(model, source, 1, format);
    std::array<uint32_t, chunk_rows * 16> plan;
    plan.fill(UINT32_MAX);
    unsigned stride = collisions.cache.capacity() / 8;
    for (int j = 0; j < 10; ++j)
        plan[16 * j] = j * stride;
    plan[160] = 0;
    plan[1] = 1250027;
    plan[2] = 1250028;
    plan[3] = Cache::domain - 1;
    for (int pass = 0; pass < 2; ++pass) {
        chunk[0][4].fill(42);
        collisions.fetch_many(nullptr, 0, 11, chunk.data(), plan.data());
        require(chunk[0][4].front() == 42, "Skipped row overwritten");
        for (int i = 0; i < 11 * 16; ++i)
            if (plan[i] != UINT32_MAX)
                require(chunk[i / 16][i % 16] == expected(plan[i]), "Planned row mismatch");
    }
    std::cout << "Matched " << table.cache.capacity() << " warmed and 4096 requested "
              << (packed ? "FP8" : "BF16") << " rows\n";
}
static void check_prefill(const Catalog &model, const Catalog &source, EngramIO mode) {
    EngramOptions options;
    options.io = mode;
    options.protect = true;
    Engrams candidate(model, source, 1, EngramFormat::bf16, options);
    options.io = EngramIO::legacy;
    Engrams original(model, source, 1, EngramFormat::bf16, options);
    std::mt19937 random(27);
    std::vector<int> ids(3072);
    for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = i % 97 == 0 ? eos : i % 7 == 0 ? 42 : random() % vocab;
    std::copy_n(ids.begin(), 512, ids.begin() + 512);
    std::vector<Embedding> ref(2048), actual(2048);
    auto compare = [&](int start, int n) {
        candidate.prefill(ids.data(), start, n, ids.size(), actual.data());
        original.prefill(ids.data(), start, n, ids.size(), ref.data());
        require(std::equal(actual.begin(), actual.begin() + n, ref.begin()), "Prefill row mismatch");
        require(candidate.cache.hits == original.cache.hits &&
                    candidate.cache.misses == original.cache.misses, "Cache order changed");
    };
    compare(0, 1024);
    compare(1024, 2048);
    ids[1022] = 3; // Change only a predecessor in an already planned span.
    compare(1024, 64);
    ids[1060] = 9;
    compare(1056, 32);
    compare(0, 2048);
    require(candidate.cache.prefill_reads && candidate.cache.uring_reads <= candidate.cache.prefill_reads,
            "Prefill reader counters");
    std::cout << "Matched BF16 prefill, asynchronous reads " << candidate.cache.uring_reads
              << "/" << candidate.cache.prefill_reads << "\n";
}
static void check_staging(const Catalog &model, const Catalog &source, int depth, bool stream = false) {
    EngramOptions options;
    options.io = stream ? EngramIO::stream : EngramIO::direct;
    options.prefetch = stream;
    options.stage = true;
    options.depth = depth;
    Engrams staged(model, source, 1, EngramFormat::bf16, options);
    Engrams control(model, source, 1);
    // Exceed the 1 MiB host cache, force reuse across both tile and graph
    // boundaries, then invalidate the plan by switching histories.
    std::mt19937 random(821);
    std::vector<int> ids(16384);
    for (int i = 0; i < 6144; ++i)
        ids[i] = random() % vocab;
    for (int i = 6144; i < int(ids.size()); ++i)
        ids[i] = ids[i % 6144];
    std::vector<Embedding> actual(4096), expected(4096), published(4096);
    auto compare = [&](int pos, int n) {
        int ready = 0;
        staged.prefill(ids.data(), pos, n, ids.size(), actual.data(), [&](size_t offset, size_t count) {
            require(offset == size_t(ready) && count && count <= 2048 && offset + count <= size_t(n),
                    "Invalid staged transfer");
            std::copy_n(actual.data() + offset, count, published.data() + offset);
            ready += count;
        });
        control.prefill(ids.data(), pos, n, ids.size(), expected.data());
        require(ready == n && std::equal(actual.begin(), actual.begin() + n, expected.begin()) &&
                    std::equal(published.begin(), published.begin() + n, expected.begin()),
                "Staging changed an embedding or published an unfinished row");
        require(staged.cache.hits == control.cache.hits && staged.cache.misses == control.cache.misses,
                "Staging changed eviction order");
    };
    for (int pos = 0; pos < int(ids.size()); pos += 4096) {
        staged.prefetch_prompt(ids.data(), pos, 4096);
        compare(pos, 4096);
    }
    if (stream && staged.cache.uring_reads)
        require(staged.cache.early_rows, "Early reads were never consumed");
    require(staged.cache.staged_tokens == ids.size() && staged.cache.reused_rows > 0,
            "Cross-graph staging inactive");
    staged.prefetch_prompt(ids.data(), 8192, 4096);
    // Stale lookahead must never alter the bytes, even if only the
    // predecessor differs and the uncached tokens themselves are equal.
    ids[8190] = eos;
    auto before = staged.cache.early_rows;
    compare(8192, 2048);
    require(staged.cache.early_rows == before, "Reused lookahead after predecessor change");
    ids[8204] = eos;
    compare(8192, 32);
    ids.resize(4096);
    std::fill(ids.begin(), ids.end(), 10);
    compare(0, 4096);
    if (depth == 1024) {
        // Plan the maximum prompt on CPU. Gather only its edges to exercise
        // large offsets and the predecessor check without a million reads.
        ids.resize(long_limit, 10);
        ids[long_limit - 34] = 11;
        compare(0, 64);
        compare(long_limit - 32, 32);
        ids[long_limit - 34] = 12;
        compare(long_limit - 32, 32);
    }
    if (stream) {
        // Leave a speculative read unclaimed at destruction.
        for (auto &id : ids)
            id = random() % vocab;
        staged.prefetch_prompt(ids.data(), 0, 4096);
    }
    std::cout << "Early rows " << staged.cache.early_rows << ". Matched staged BF16 rows at depth " << depth << ", reused " << staged.cache.reused_rows
              << ", asynchronous reads " << staged.cache.uring_reads << "/" << staged.cache.prefill_reads
              << "\n";
}
int main(int argc, char **argv) {
    require(argc == 3, "Expected QAT directory and a BF16 directory or --fp8");
    Catalog model(argv[1]);
    if (std::string(argv[2]) == "--fp8")
        check_rows<PackedRow>(model, model);
    else {
        Catalog source(argv[2]);
        check_rows<Row>(model, source);
        check_prefill(model, source, EngramIO::batch);
        check_prefill(model, source, EngramIO::direct);
        check_prefill(model, source, EngramIO::stream);
        check_staging(model, source, 256);
        check_staging(model, source, 1024);
        check_staging(model, source, 256, true);
        check_staging(model, source, 1024, true);
    }
}
