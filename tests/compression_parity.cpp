// Two separate, guarded runs of the serving backend with identical fixtures.
// The recording contains logits and normalized messages for public inputs only.
#include "service.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <toml++/toml.hpp>

using namespace cordite;
namespace {
struct Local : Sink {
    bool disconnected() override { return false; }
    void begin() override { throw std::runtime_error("Streaming fixture"); }
    void send(const std::string &, const std::string &) override { throw std::runtime_error("Streaming fixture"); }
};

// Index every logit vector by request and step. Concurrent lanes may finish
// in different orders. Keep just one reference vector resident at a time.
struct Reference {
    bool record;
    std::unique_ptr<FILE, int (*)(FILE *)> file;
    std::vector<float> expected = std::vector<float>(vocab);
    size_t vectors = 0;
    double loss = 0;
    int labels = 0;
    Reference(bool record, const char *path)
        : record(record), file(std::fopen(path, record ? "wbx" : "rb"), std::fclose) {
        require(bool(file), "Cannot open private comparison file");
    }
    void check(size_t index, const float *row) {
        constexpr size_t bytes = vocab * sizeof(float);
        require(row && !std::fseek(file.get(), long(index * bytes), SEEK_SET), "Missing score vector");
        require(std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); }), "Nonfinite logit");
        if (record) {
            require(std::fwrite(row, 1, bytes, file.get()) == bytes, "Cannot record logits");
        } else {
            require(std::fread(expected.data(), 1, bytes, file.get()) == bytes, "Truncated logits");
            require(!std::memcmp(expected.data(), row, bytes), "Logit mismatch at vector " + std::to_string(index));
        }
    }
    void message(const Json &result) {
        std::string value = result.dump() + "\n";
        if (record) {
            require(std::fwrite(value.data(), 1, value.size(), file.get()) == value.size(), "Cannot record answer");
        } else {
            std::string old(value.size(), ' ');
            require(std::fread(old.data(), 1, old.size(), file.get()) == old.size() && old == value,
                    "Answer, prefix usage or speculative counts changed");
        }
    }
    void finish() {
        if (record)
            require(!std::fflush(file.get()), "Cannot finish reference");
        else
            require(std::fgetc(file.get()) == EOF && std::feof(file.get()), "Extra reference data");
    }
};

void teacher(Scheduler &scheduler, Reference &ref, const std::vector<std::vector<int>> &inputs,
             int count, bool measure_loss = false) {
    std::vector<std::shared_ptr<Job>> jobs;
    for (const auto &tokens : inputs) {
        require(tokens.size() > size_t(count), "Short teacher fixture");
        auto job = std::make_shared<Job>();
        job->prompt.assign(tokens.begin(), tokens.end() - count);
        job->count = count;
        job->ignore_eos = true;
        require(!job->sampling.penalized(), "Unexpected teacher penalties");
        std::vector<int> next(tokens.end() - count, tokens.end());
        job->constrain = [&, next, base = ref.vectors, measure_loss](std::vector<float> &row, int step) {
            require(row.size() == vocab, "Truncated vocabulary");
            ref.check(base + step, row.data());
            if (measure_loss) {
                double peak = *std::max_element(row.begin(), row.end()), sum = 0;
                for (float score : row)
                    sum += std::exp(score - peak);
                ref.loss += peak + std::log(sum) - row[next.at(step)];
                ++ref.labels;
            }
            std::fill(row.begin(), row.end(), -1.f);
            row[next.at(step)] = 1.f;
        };
        ref.vectors += count;
        jobs.push_back(job);
    }
    for (auto &job : jobs)
        require(scheduler.submit(job), "Teacher submission failed");
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto &job = jobs[i];
        int seen = 0;
        for (int id; (id = job->read()) != -1;)
            if (id >= 0)
                require(id == inputs[i].at(job->prompt.size() + seen++), "Teacher history changed");
        require(!job->failed && seen == count && !job->cached, "Incomplete teacher sequence");
        require(job->sampling.long_kv == (job->prompt.size() + count > limit), "Unexpected context tier");
    }
}

void speculative(Resident &gpu, Reference &ref) {
    constexpr int width = 1024;
    std::vector<int> ids(width + 6);
    for (int i = 0; i < int(ids.size()); ++i)
        ids[i] = i % 47 == 7 ? eos : (i * 7919 + 123) % vocab;
    std::vector<Input> rows;
    for (int i = 0; i < int(ids.size()); ++i)
        rows.push_back({0, 0, i, 0, ids.data(), width, {}, {}});
    gpu.checkpoint(0, -1, false);
    ref.check(ref.vectors++, gpu.run(Pass::prefill, {rows.data(), width}));
    for (auto &r : rows)
        r.length = ids.size();
    gpu.stash(0, 0);
    ref.check(ref.vectors++, gpu.run(Pass::draft, {rows.data() + width - 1, 1}, 8));
    auto scores = gpu.run(Pass::verify, {rows.data() + width, 5});
    require(scores, "Missing verification scores");
    for (int i = 0; i < 5; ++i)
        ref.check(ref.vectors++, scores + i * vocab);
}

void requests(Api &api, Reference &ref, const char *path) {
    auto cases = nlohmann::ordered_json::parse(std::ifstream(path));
    require(cases.is_array() && !cases.empty(), "Expected public fixtures");
    Local sink;
    unsigned calls = 0, images = 0, prefixes = 0;
    for (const auto &fixture : cases) {
        Json body = fixture.at("body");
        bool image = fixture.at("task") == "vision";
        bool repeat = fixture.at("kind") == "prefix";
        auto tools = fixture.at("body").contains("tools") ? fixture.at("body").at("tools") :
                                                           nlohmann::ordered_json(nullptr);
        auto &stats = api.engine.stats;
        uint64_t rounds = stats.rounds, accepted = stats.accepted, proposed = stats.proposed;
        auto result = api.handle("POST /v1/chat/completions", body, sink, tools);
        auto &choice = result.at("choices").at(0);
        auto message = choice.at("message");
        if (message.contains("tool_calls") && message.at("tool_calls").is_array())
            for (auto &call : message["tool_calls"])
                call.erase("id");
        if (fixture.at("task") == "tools") {
            auto &list = message.at("tool_calls");
            auto &fn = list.at(0).at("function");
            require(list.size() == 1 && fn.at("name") == "lookup_bin" &&
                        Json::parse(fn.at("arguments").get<std::string>()) == Json{{"number", 42}},
                    "Incorrect tool call");
            ++calls;
        }
        auto &usage = result.at("usage");
        int cached = usage.at("prompt_tokens_details").at("cached_tokens");
        require((cached > 0) == repeat && usage.at("completion_tokens").get<int>() > 0, "Unexpected prefix result");
        if (image) {
            auto text = message.at("content").get<std::string>();
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
            auto left = text.find(fixture.at("colors")[0].get<std::string>());
            auto right = text.find(fixture.at("colors")[1].get<std::string>());
            require(left < right && right != std::string::npos, "Wrong image colors");
        } else {
            require(stats.rounds > rounds, "Missing MTP");
        }
        ref.message({{"message", message}, {"stop", choice.at("finish_reason")}, {"cached", cached},
                     {"prompt", usage.at("prompt_tokens")}, {"generated", usage.at("completion_tokens")},
                     {"rounds", stats.rounds - rounds}, {"accepted", stats.accepted - accepted},
                     {"proposed", stats.proposed - proposed}});
        images += image;
        prefixes += repeat;
    }
    std::cout << "requests " << cases.size() << " tools " << calls << " images " << images
              << " prefix_hits " << prefixes << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 6, "Expected CONFIG TRACE CASES --record|--compare REFERENCE");
    bool record = std::string_view(argv[4]) == "--record";
    require(record || std::string_view(argv[4]) == "--compare", "Invalid test mode");
    auto cfg = toml::parse_file(argv[1]);
    auto server = cfg["server"];
    require(!cfg["engram_compress"] && cfg["cache_mib"].value_or(0) == Cache::max_mib &&
                server["hot_mib"].value_or(-1) == 0, "Use implicit compression with full host budget and no GPU cache");
    if (record)
        cfg.insert("engram_compress", false);
    Reference ref(record, argv[5]);
    auto dir = cfg["model"].value<std::string>().value();
    Catalog primary(dir);
    Model model(primary, true);
    auto table = Engrams::from_config(primary, cfg, Cache::max_mib, true);
    require(table.options.compress != record && !table.cache.fp8(), "Unexpected cache policy");
    table.warm();
    std::cout << "warm " << table.cache.capacity() << " " << table.compressed_bytes() << std::endl;
    auto flag = [&](const char *k) { return server[k].value_or(false); };
    ExecutionOptions options{flag("group_verify"), flag("shard_draft"), flag("prepare_prefill"),
                             flag("direct_top"), flag("pool_only")};
    options.stripe_mix = flag("stripe_mix");
    options.scan_index = flag("scan_index");
    options.batch_select = flag("batch_select");
    auto gpu = resident(model, table, 8, false, true, 0, false, true, options);
    auto vision = make_vision(primary);
    Tokenizer tok(dir);
    require(gpu->tensor_rows() == 8192, "Expected wide prefill");
    speculative(*gpu, ref);
    std::cout << "speculative " << ref.vectors << std::endl;
    Scheduler scheduler(*gpu, 8, true, &table.cache);
    std::ifstream input(argv[2]);
    std::vector<int> tokens(12288);
    for (int i = 0; i < 9; ++i) {
        for (auto &v : tokens)
            require(bool(input >> v) && v >= 0 && v < vocab, "Invalid public history");
        teacher(scheduler, ref, {tokens}, 32, true);
    }
    input >> std::ws;
    require(input.eof(), "Unexpected extra history");
    std::cout.precision(12);
    std::cout << "teacher " << ref.labels << " ppl " << std::exp(ref.loss / ref.labels) << std::endl;
    std::vector<std::vector<int>> lanes(8);
    for (int i = 0; i < 8; ++i) {
        lanes[i].assign(tokens.begin() + 96 * i, tokens.begin() + 96 * i + 33);
        lanes[i][0] = 1500 + i;
    }
    teacher(scheduler, ref, lanes, 32);
    require(scheduler.stats.largest == 8, "Eight-way decode missing");
    std::cout << "concurrent " << scheduler.stats.largest << std::endl;
    std::vector<int> long_prompt(1000008, 1000);
    for (size_t i = 0; i < long_prompt.size(); i += 257)
        long_prompt[i] = tokens[i % tokens.size()];
    std::copy_n(tokens.begin(), 8, long_prompt.end() - 8);
    teacher(scheduler, ref, {long_prompt}, 8);
    std::cout << "million 8 vectors " << ref.vectors << std::endl;
    // The final concurrent callback may have written any of its assigned
    // positions. The long sequence above ends at the last recorded vector.
    Settings settings;
    settings.model = server["name"].value<std::string>().value();
    settings.extended = settings.prefix_cache = settings.vision = true;
    settings.host_rows = table.cache.capacity();
    settings.compressed_bytes = table.compressed_bytes();
    Api api{settings, tok, scheduler, vision.get()};
    api.search = [](const std::string &) -> Json { throw std::runtime_error("Unexpected search"); };
    requests(api, ref, argv[3]);
    scheduler.stop();
    require(!scheduler.stats.errors && !scheduler.stats.cancelled && table.cache.hits &&
                (record ? table.cache.misses > 0 : table.cache.misses == 0), "Unexpected lookup counters");
    ref.finish();
    std::cout << "complete " << table.cache.hits << " " << table.cache.misses << std::endl;
} catch (const std::exception &e) {
    std::cerr << "Comparison failed: " << e.what() << std::endl;
    return 1;
}
