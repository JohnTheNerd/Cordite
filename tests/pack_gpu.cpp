// Offline only. The fixture contains public benchmark requests. No listener,
// credentials, network tools or changes to the serving executable.
#include "service.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <toml++/toml.hpp>

namespace cordite {
void select_pack(Resident &, int);
void check_pack(Resident &);
void report_pack(Resident &);
}
using namespace cordite;
namespace {
struct Local : Sink {
    bool disconnected() override { return false; }
    void begin() override { throw std::runtime_error("Streaming fixture"); }
    void send(const std::string &, const std::string &) override { throw std::runtime_error("Streaming fixture"); }
};

void validate(Resident &gpu, int mode, std::vector<std::vector<float>> &ref) {
    select_pack(gpu, mode);
    check_pack(gpu);
    constexpr int width = 1024, steps = 32;
    std::vector<int> ids(width + steps + 5);
    for (int i = 0; i < int(ids.size()); ++i)
        ids[i] = i % 47 == 7 ? eos : (i * 7919 + 123) % vocab;
    auto input = [&](int pos) -> Input {
        return {0, 0, pos, 0, ids.data(), int(ids.size()), {}, {}};
    };
    std::vector<Input> prompt(width);
    for (int i = 0; i < width; ++i)
        prompt[i] = input(i);
    for (int pass = 0; pass < 2; ++pass) {
        size_t checked = 0;
        auto compare = [&](const float *p, int n) {
            require(p, "Missing logits");
            for (int i = 0; i < n; ++i, p += vocab) {
                if (!mode && !pass) {
                    ref.emplace_back(p, p + vocab);
                    for (float x : ref.back())
                        if (!std::isfinite(x))
                            throw std::runtime_error("Nonfinite reference logit");
                }
                require(!std::memcmp(p, ref.at(checked++).data(), vocab * sizeof(float)),
                        "Compressed lookup changed logits");
            }
        };
        gpu.checkpoint(0, -1, false);
        gpu.run(Pass::prefill, prompt);
        for (int i = 0; i < steps; ++i) {
            auto x = input(width + i);
            compare(gpu.run(Pass::decode, {&x, 1}), 1);
        }
        std::array<Input, 5> verify;
        for (int i = 0; i < 5; ++i)
            verify[i] = input(width + steps + i);
        compare(gpu.run(Pass::verify, verify), 5);
        std::array<Input, 8> lanes;
        for (int i = 0; i < 8; ++i) {
            gpu.checkpoint(i, -1, false);
            lanes[i] = {i, i * 128, 0, 0, ids.data() + i, 1, {}, {}};
        }
        compare(gpu.run(Pass::decode, lanes), 8);
        gpu.checkpoint(0, -1, false);
        for (auto &x : prompt)
            x.length = width;
        compare(gpu.run(Pass::prefill, prompt), 1);
        for (auto &x : prompt)
            x.length = ids.size();
        require(checked == 46, "Incomplete logit check");
        std::cout << "logits " << mode << " " << pass << " " << checked << " " << vocab << std::endl;
    }
    report_pack(gpu);
}

void measure(Resident &gpu, Engrams &table, Settings &s, Tokenizer &tok, Vision *vision,
             const nlohmann::ordered_json &fixtures, int pass, int mode, std::vector<Json> &answers) {
    select_pack(gpu, mode);
    Scheduler scheduler(gpu, 8, true, &table.cache);
    Api api{s, tok, scheduler, vision};
    api.search = [](const std::string &) -> Json { throw std::runtime_error("Unexpected search"); };
    Local sink;
    auto &stats = scheduler.stats;
    size_t i = 0;
    for (const auto &fixture : fixtures) {
        Json body = fixture.at("body");
        require(body.at("cache_salt") == "" && body.at("reasoning_effort") == "xhigh" &&
                    body.at("seed") == 42 && body.at("max_tokens") == 192 &&
                    !body.contains("stream"), "Invalid comparison case");
        uint64_t rounds = stats.rounds, accepted = stats.accepted, proposed = stats.proposed;
        auto result = api.handle("POST /v1/chat/completions", body, sink, fixture.at("tools"));
        auto &usage = result.at("usage");
        auto &choice = result.at("choices").at(0);
        auto message = choice.at("message");
        if (message.contains("tool_calls") && message["tool_calls"].is_array())
            for (auto &call : message["tool_calls"])
                call.erase("id");
        if (fixture.at("task") == "tools") {
            auto &calls = message.at("tool_calls");
            auto &fn = calls.at(0).at("function");
            require(calls.size() == 1 && fn.at("name") == "lookup_bin" &&
                        Json::parse(fn.at("arguments").get<std::string>()) == Json{{"number", 42}},
                    "Incorrect client tool call");
        }
        Json check = {{"message", message}, {"stop", choice.at("finish_reason")},
                      {"generated", usage.at("completion_tokens")}, {"prompt", usage.at("prompt_tokens")},
                      {"rounds", stats.rounds - rounds}, {"accepted", stats.accepted - accepted},
                      {"proposed", stats.proposed - proposed}};
        if (!pass && !mode)
            answers.push_back(check);
        require(answers.at(i) == check, "Output or speculative counts changed");
        require(usage.at("prompt_tokens_details").at("cached_tokens") == 0 && stats.rounds > rounds &&
                    !stats.errors && !table.cache.misses, "Unexpected inference path");
        check.erase("message");
        if (fixture.contains("reference"))
            check["reference_match"] = message == Json(fixture.at("reference"));
        check["mode"] = mode;
        check["pass"] = pass;
        check["case"] = i++;
        check["kind"] = fixture.at("kind");
        check["task"] = fixture.at("task");
        check["prefill"] = usage.at("prefill_tokens_per_second");
        check["decode"] = usage.at("decode_tokens_per_second");
        check["ttft"] = usage.at("time_to_first_token");
        std::cout << check.dump() << std::endl;
    }
    scheduler.stop();
    require(stats.requests == fixtures.size() && stats.finished == stats.requests && !stats.errors,
            "Incomplete inference block");
    report_pack(gpu);
}
} // namespace

int main(int argc, char **argv) try {
    bool parallel = argc == 4 && std::string_view(argv[3]) == "--parallel";
    require(argc == 3 || parallel, "Expected config and public fixture, optional --parallel");
    auto cfg = toml::parse_file(argv[1]);
    auto dir = cfg["model"].value<std::string>().value();
    auto server = cfg["server"];
    Settings s;
    s.model = server["name"].value<std::string>().value();
    s.effort = "xhigh";
    s.extended = s.prefix_cache = s.vision = true;
    s.host_rows = Cache::domain;
    auto fixtures = nlohmann::ordered_json::parse(std::ifstream(argv[2]));
    require(fixtures.is_array() && fixtures.size() == 27, "Expected 27 public requests");
    for (auto &f : fixtures)
        f["tools"] = f["body"].contains("tools") ? f["body"]["tools"] : nlohmann::ordered_json(nullptr);
    Catalog primary(dir);
    Model model(primary, true);
    auto table = Engrams::from_config(primary, cfg, cfg["cache_mib"].value<int>().value(), true);
    require(table.options.compress && table.options.stage, "Enable compressed BF16 and staging");
    Tokenizer tok(dir);
    table.warm();
    s.compressed_bytes = table.compressed_bytes();
    std::cout << "packed " << s.compressed_bytes << std::endl;
    auto flag = [&](const char *name) { return server[name].value_or(false); };
    ExecutionOptions options{flag("group_verify"), flag("shard_draft"), flag("prepare_prefill"),
                             flag("direct_top"), flag("pool_only")};
    options.stripe_mix = flag("stripe_mix");
    options.scan_index = flag("scan_index");
    options.batch_select = flag("batch_select");
    auto backend = resident(model, table, 8, false, true, 0, false, true, options);
    auto vision = make_vision(primary);
    require(backend->tensor_rows() == 8192, "Expected wide prefill");
    std::vector<std::vector<float>> ref;
    std::vector<Json> answers;
    if (parallel) {
        // Conversion reuses the original storage. Run all serial controls
        // first and never let a serial reader see a converted table.
        for (int mode : {0, 2})
            validate(*backend, mode, ref);
        for (int pass : {0, 1})
            for (int mode : {0, 2})
                measure(*backend, table, s, tok, vision.get(), fixtures, pass, pass ? 2 - mode : mode, answers);
        for (int mode : {4, 5, 6})
            validate(*backend, mode, ref);
        ref.clear();
        for (int pass : {0, 1})
            for (int mode : {4, 5, 6})
                measure(*backend, table, s, tok, vision.get(), fixtures, pass, pass ? 10 - mode : mode, answers);
        std::cout << "Complete" << std::endl;
        return 0;
    }
    std::array<bool, 4> valid{};
    for (int mode = 0; mode < 4; ++mode) {
        try {
            validate(*backend, mode, ref);
            valid[mode] = true;
        } catch (const std::exception &e) {
            std::cerr << "check failed " << mode << " " << e.what() << std::endl;
            if (!mode)
                throw;
        }
    }
    ref.clear();
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < 4; ++i) {
            int mode = pass ? 3 - i : i;
            if (valid[mode])
                measure(*backend, table, s, tok, vision.get(), fixtures, pass, mode, answers);
        }
    for (bool ok : valid)
        require(ok, "Incomplete GPU comparison");
    std::cout << "Complete" << std::endl;
} catch (const std::exception &e) {
    std::cerr << "Comparison failed: " << e.what() << std::endl;
    return 1;
}
